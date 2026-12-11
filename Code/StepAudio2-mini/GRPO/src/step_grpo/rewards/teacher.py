"""Frozen Qwen3-TTS CustomVoice conditional likelihood scorer.

The prompt layout mirrors upstream non_streaming_mode=True generation.
Scores include all sixteen codec codebooks; report both nats/frame and
nats/code-token so reward weights have explicit units.
Adapted from the user's earlier validated scorer; upstream models are unchanged.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.environ.get("GRPO_WORKSPACE", os.getcwd())


class Qwen3TTSTeacher:
    """冻结的 Qwen3-TTS（CustomVoice），只用于奖励评分。"""

    def __init__(
        self,
        model_path=None,
        speaker="Vivian",
        language="English",
        device="cuda",
        dtype=torch.bfloat16,
        source_root=None,
    ):
        self.device = device
        self.dtype = dtype
        self.speaker = speaker  # 同一批评分的说话人必须固定
        self.language = language
        self.model_path = model_path or os.path.join(
            ROOT, "models", "Qwen3-TTS-12Hz-1.7B-CustomVoice"
        )
        source_root = source_root or os.path.join(
            ROOT, "Code-RL", "Fun-Audio-Chat-SMCL-new-data", "third_party", "Qwen3-TTS"
        )
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from transformers import AutoTokenizer
        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(
            self.model_path, device_map=device, dtype=dtype, attn_implementation="sdpa"
        )
        self.model.model.eval()
        for p in self.model.model.parameters():
            p.requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.G = self.model.model.config.talker_config.num_code_groups

    # ---------------- 对外接口 ----------------
    @torch.no_grad()
    def encode(self, wav, sr=None):
        """音频（np.ndarray / wav 路径）→ 教师 token 序列 z [G, T]。

        numpy 输入先写临时 wav 再传路径：speech_tokenizer.encode 对裸 numpy
        要求显式给 sr（其内部 processor 限制），传路径则自解析——与可行性
        验证脚本 kimi-code/diag/grpo_teacher_qwen3tts.py 行为一致。
        """
        if not isinstance(wav, (str, os.PathLike)):
            import soundfile as sf
            import tempfile

            if sr is None:
                raise ValueError("Explicit sample rate is required")
            fd, tmp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            sf.write(tmp, wav, sr)
            try:
                enc = self.model.model.speech_tokenizer.encode(tmp)
            finally:
                os.remove(tmp)
        else:
            enc = self.model.model.speech_tokenizer.encode(wav)
        codes = enc.audio_codes[0].to(self.device).long()
        if codes.ndim != 2:
            raise ValueError(f"unexpected codes shape {codes.shape}")
        return codes.T.contiguous()  # [G, T]

    @torch.no_grad()
    def score(self, wav, text, c_x, z=None, sr=None):
        """带指令平均条件对数似然 S+。返回 (S, T, per_group)。"""
        if z is None:
            z = self.encode(wav, sr=sr)
        if z.shape[0] != self.G or z.shape[1] < 8:
            raise ValueError(f"bad codes shape {z.shape}")
        _, s_full, T, per_group = self._score_z(text, c_x or "", z)
        return s_full, T, per_group

    @torch.no_grad()
    def score_details(self, wav, text, c_x, z=None, sr=None, minimum_frames=8,
                      token_diagnostics=False):
        """Research-only per-codebook/frame logps; existing score() is unchanged."""
        if z is None:
            z = self.encode(wav, sr=sr)
        if minimum_frames < 1:
            raise ValueError("minimum_frames must be positive")
        if z.shape[0] != self.G or z.shape[1] < minimum_frames:
            raise ValueError(f"bad codes shape {z.shape}")
        result = self._score_z(text, c_x or "", z, return_details=True,
                               token_diagnostics=token_diagnostics)
        main, full, frames, groups, matrix = result[:5]
        details = {
            "main": main,
            "full": full,
            "frames": frames,
            "groups": groups,
            "token_logps": matrix,
        }
        if token_diagnostics:
            details.update(result[5])
        return details

    # ---------------- 内部：与教师生成同构的评分 ----------------
    def _build_prompt_embeds(self, text, instruct):
        from step_grpo.rewards.conditions import teacher_instruction
        instruct = teacher_instruction(instruct)
        talker = self.model.model.talker
        tc = self.model.model.config.talker_config
        dev = talker.device

        def T(ids):
            return torch.tensor(ids, device=dev)

        text_ids = self.tok(
            [f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"],
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(dev)
        input_id = text_ids
        parts = []
        if instruct:
            ins_ids = self.tok(
                [f"<|im_start|>user\n{instruct}<|im_end|>\n"],
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(dev)
            parts.append(talker.text_projection(talker.get_text_embeddings()(ins_ids)))
        parts.append(talker.text_projection(talker.get_text_embeddings()(input_id[:, :3])))
        tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.text_projection(
            talker.get_text_embeddings()(
                T(
                    [
                        [
                            self.model.model.config.tts_bos_token_id,
                            self.model.model.config.tts_eos_token_id,
                            self.model.model.config.tts_pad_token_id,
                        ]
                    ]
                )
            )
        ).chunk(3, dim=1)
        lang_id = tc.codec_language_id[self.language.lower()]
        spk_id = tc.spk_id[self.speaker.lower()]
        codec_in = torch.cat(
            [
                talker.get_input_embeddings()(
                    T([[tc.codec_think_id, tc.codec_think_bos_id, lang_id, tc.codec_think_eos_id]])
                ),
                talker.get_input_embeddings()(T([[spk_id]])),
                talker.get_input_embeddings()(T([[tc.codec_pad_id, tc.codec_bos_id]])),
            ],
            dim=1,
        )  # [1,7,D]
        P = codec_in.shape[1]
        parts.append(
            torch.cat((tts_pad_embed.expand(-1, P - 2, -1), tts_bos_embed), dim=1)
            + codec_in[:, :-1]
        )
        body = talker.text_projection(talker.get_text_embeddings()(input_id[:, 3:-5]))
        body = torch.cat((body, tts_eos_embed), dim=1)
        body = body + talker.get_input_embeddings()(T([[tc.codec_pad_id]]).expand(1, body.shape[1]))
        tail = tts_pad_embed + talker.get_input_embeddings()(T([[tc.codec_bos_id]]))
        parts.append(torch.cat([body, tail], dim=1))
        return torch.cat(parts, dim=1), tts_pad_embed

    def _score_z(self, text, instruct, codes, return_details=False,
                 token_diagnostics=False):
        """返回 (S_main, S_full, T, per_group)。codes [G, T]。"""
        talker = self.model.model.talker
        G = self.G
        prompt, tts_pad_embed = self._build_prompt_embeds(text, instruct)
        Lp = prompt.shape[1]
        T = codes.shape[1]
        dev = talker.device

        embs = talker.get_input_embeddings()(codes[0:1].T).squeeze(1).unsqueeze(0)  # [1,T,D]
        for g in range(1, G):
            e = talker.code_predictor.get_input_embeddings()[g - 1](codes[g : g + 1].T)
            embs = embs + e.squeeze(1).unsqueeze(0)
        embs = embs + tts_pad_embed

        seq = torch.cat([prompt, embs], dim=1)
        mask = torch.ones(1, seq.shape[1], dtype=torch.long, device=dev)
        position_ids, _ = talker.get_rope_index(mask)
        out = talker.model(
            inputs_embeds=seq,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
            output_hidden_states=False,
        )
        hidden = out.last_hidden_state  # [1, Lp+T, D]
        logits = talker.codec_head(hidden)  # [1, Lp+T, V]

        lp_main = torch.log_softmax(logits[0, Lp - 1 : Lp - 1 + T].float(), dim=-1)
        logp_g0 = lp_main.gather(1, codes[0].unsqueeze(1).long()).squeeze(1)  # [T]

        h_in = hidden[0, Lp - 1 : Lp - 1 + T]  # [T,D]
        sub_in = [h_in.unsqueeze(1)]
        for g in range(G - 1):
            emb = (
                talker.get_input_embeddings()
                if g == 0
                else talker.code_predictor.get_input_embeddings()[g - 1]
            )
            sub_in.append(emb(codes[g : g + 1].T))
        sub_in = torch.cat(sub_in, dim=1)  # [T, G, D]
        sub_out = talker.code_predictor.forward_finetune(
            inputs_embeds=sub_in, labels=codes[1:].T.long()
        )
        sub_logits = sub_out.logits.float()  # [T, G-1, V]
        targets = codes[1:].T.long()
        logp_sub = (
            torch.log_softmax(sub_logits, dim=-1)
            .gather(2, targets.unsqueeze(-1))
            .squeeze(-1)
            .sum(dim=1)
        )  # [T]

        logp_pos = logp_g0 + logp_sub
        # 各 codebook 组独立平均分（诊断用）：g0 + 每组 sub
        per_group = [logp_g0.mean().item()]
        sub_logps = (
            torch.log_softmax(sub_logits, dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1)
        )
        sub_per_group = sub_logps.mean(dim=0)  # [G-1]
        per_group += sub_per_group.tolist()
        result = (logp_g0.mean().item(), (logp_pos.sum() / T).item(), T, per_group)
        if return_details:
            result += (torch.cat([logp_g0[None], sub_logps.T], dim=0).cpu().numpy(),)
            if token_diagnostics:
                # Offline audit only. No change to the production scalar reward.
                lp_sub = torch.log_softmax(sub_logits, dim=-1)
                main_chosen = logp_g0[:, None]
                sub_chosen = sub_logps[:, :, None]
                stats = {
                    "entropy": (-(lp_main.exp() * lp_main).sum(-1),
                                -(lp_sub.exp() * lp_sub).sum(-1)),
                    "rank": ((lp_main > main_chosen).sum(-1) + 1,
                             (lp_sub > sub_chosen).sum(-1) + 1),
                    "top1_probability": (lp_main.max(-1).values.exp(),
                                         lp_sub.max(-1).values.exp()),
                }
                result += ({name: torch.cat([a[None], b.T], dim=0).cpu().numpy()
                            for name, (a, b) in stats.items()},)
        return result
