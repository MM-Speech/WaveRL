"""FAC policy with a frozen trunk and exact replay of speech-head decisions.

Generation records detached trunk features and ORIGINAL CRQ samples, before FAC
replaces a terminating five-token group with five EOS tokens. Replay reconstructs
all CRQ contexts; neither a training-layout approximation nor text logits enter
our policy loss. No upstream FAC source files are modified.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import types

import numpy as np
import soundfile as sf
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutput
from fac_grpo.rewards.conditions import student_prompt_name


class SpeechPolicy:
    def __init__(self, config: dict, output_dir: str, rank=0):
        from funaudiochat.register import register_funaudiochat
        from transformers import AutoModelForSeq2SeqLM, AutoProcessor

        register_funaudiochat()
        self.config = config
        self.output = Path(output_dir)
        self.processor = AutoProcessor.from_pretrained(config["student_model"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config["student_model"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        self.model.requires_grad_(False)
        self.head = self.model.audio_invert_tower
        # The upstream audio-output matrix is tied to the frozen INPUT encoder.
        # Clone BEFORE enabling gradients, otherwise training leaks into the trunk.
        shared = self.model.audio_tower.embed_tokens.weight
        was_tied = self.head.lm_head.weight.data_ptr() == shared.data_ptr()
        self.head.lm_head.weight = nn.Parameter(self.head.lm_head.weight.detach().clone())
        self.head.float().requires_grad_(True).eval()
        assert self.head.lm_head.weight.data_ptr() != shared.data_ptr()
        self.reference = copy.deepcopy(self.head).requires_grad_(False).eval()
        self.optimizer = torch.optim.AdamW(
            self.head.parameters(),
            lr=config["learning_rate"],
            weight_decay=0.0,
        )
        self.frozen = [
            (n, p)
            for n, p in self.model.named_parameters()
            if not n.startswith("audio_invert_tower.")
        ]
        assert all(not p.requires_grad for _, p in self.frozen)
        assert all(
            n.startswith("audio_invert_tower.")
            for n, p in self.model.named_parameters()
            if p.requires_grad
        )
        self.frozen_versions = {n: p._version for n, p in self.frozen}
        self.model.sp_gen_kwargs.update(
            text_greedy=True, only_crq_sampling=True, disable_speech=False, force_text_abos=True
        )
        self._original_generate = type(self.head).crq_generate_forward
        self._install_capture()
        self.candidates = []
        self.pending_rng = None
        self.rank = rank
        self.resume_step = None
        if config.get("resume_checkpoint"):
            self.resume_step = self.load_checkpoint(config["resume_checkpoint"])
        self.distributed = False
        self.world_size = 1
        self.detokenizer = None
        self.report = {
            "speech_sampling_version": "full_vocabulary_v2",
            "resume_step": self.resume_step,
            "optimizer_state_entries": len(self.optimizer.state),
            "trainable_prefix": "audio_invert_tower.",
            "output_weight_was_tied": was_tied,
            "output_weight_untied": True,
            "frozen_parameters": sum(p.numel() for _, p in self.frozen),
            "trainable_parameters": sum(p.numel() for p in self.head.parameters()),
            "trainable_names": [n for n, p in self.model.named_parameters() if p.requires_grad],
        }

    def _install_capture(self):
        policy = self

        def sample_step(head, logits):
            scores = logits[:, -1].float().clone() / policy.config.get("speech_temperature", 1.0)
            penalty = policy.config.get("speech_repetition_penalty", 1.0)
            if penalty != 1.0:
                history = torch.cat([head.crq_speech_ids, *head.crq_generate_tokens], dim=-1)
                history = history.unique()
                values = scores[:, history]
                scores[:, history] = torch.where(values < 0, values * penalty, values / penalty)
                policy.pending_histories.append(history.detach().cpu().numpy())
            # Exactly the same support / temperature is used by replay.
            allow_eos = (
                not policy._active_sampling
            ) or policy.speech_action_count >= policy.config["min_audio_tokens"]
            mask = policy.support_mask(policy.action_count, scores.device, allow_eos=allow_eos)
            scores = scores.masked_fill(~mask, float("-inf"))
            lp = scores.log_softmax(-1)
            tokens = torch.multinomial(lp.exp(), 1).squeeze(-1)
            policy.pending_logps.append(lp.gather(-1, tokens[:, None]).squeeze(-1).detach())
            policy.pending_eos.append(allow_eos)
            policy.action_count += 1
            return tokens, logits

        def captured_forward(head, *args, **kwargs):
            policy._active_sampling = bool(policy.model.generate_speech.any())
            used = policy._active_sampling or not policy._speech_started
            policy._speech_started |= policy._active_sampling
            features = kwargs["inputs_embeds"].detach().float()
            policy.pending_logps = []
            policy.pending_eos = []
            policy.pending_histories = []
            kwargs["inputs_embeds"] = features
            result = policy._original_generate(head, *args, **kwargs)
            actions = head.crq_generate_tokens.detach().clone()
            assert len(policy.pending_logps) == head.group_size
            # FAC replaces the ENTIRE group with EOS when any subtoken is EOS.
            # Only completed, non-terminating groups count toward the minimum;
            # BOS/PAD are alignment markers, not acoustic frames. Keeping the
            # count fixed within a group also prevents EOS from discarding the
            # very acoustic tokens that just satisfied the minimum length.
            if policy._active_sampling and not bool((actions == head.config.eos_token_id).any()):
                policy.speech_action_count += int(((actions >= 0) & (actions < 6561)).sum().item())
            policy.trace.append(
                {
                    "features": features.cpu(),
                    "actions": actions.cpu(),
                    "old_logp": torch.cat(policy.pending_logps).cpu(),
                    "allow_eos": policy.pending_eos,
                    "used": used,
                    "repetition_histories": policy.pending_histories,
                }
            )
            return result

        self.head.sampling_step = types.MethodType(sample_step, self.head)
        self.head.crq_generate_forward = types.MethodType(captured_forward, self.head)

    def support_mask(self, step: int, device, allow_eos=None):
        # Match the official decoder's vocabulary. In particular it emits BOS
        # groups before the first acoustic frame. Removing BOS here renormalizes
        # tiny acoustic probabilities into audible garbage at the beginning.
        # Special tokens are filtered only when converting the final stream to
        # CosyVoice codes, never while sampling or reconstructing log-probability.
        mask = torch.ones(self.head.config.codebook_size, dtype=torch.bool, device=device)
        allow_eos = (step >= self.config["min_audio_tokens"]) if allow_eos is None else allow_eos
        if not allow_eos:
            mask[self.model.config.audio_config.eos_token_id] = False
        return mask

    def build_prompt(self, row):
        import librosa
        from utils.constant import AUDIO_TEMPLATE
        from fac_grpo.rewards.conditions import student_system_prompt

        audio, _ = librosa.load(row["instruction_wav_path"], sr=16000, mono=True)
        conversation = [
            {"role": "system", "content": student_system_prompt(row.get("c_x"))},
            {"role": "user", "content": AUDIO_TEMPLATE},
        ]
        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        return self.processor(
            text=text, audio=[audio], return_tensors="pt", return_token_type_ids=False
        )

    def _decode(self, codes):
        if self.detokenizer is None:
            from utils.cosyvoice_detokenizer import get_audio_detokenizer

            from fac_grpo.utils.compat import available_onnx_providers

            from fac_grpo.checkpointing.checkpoint import capture_rng, restore_rng

            rng = capture_rng()
            try:
                with available_onnx_providers():
                    self.detokenizer = get_audio_detokenizer()
            finally:
                restore_rng(rng)
        from utils.cosyvoice_detokenizer import token2wav

        if not codes:
            return np.zeros(0, dtype=np.float32)
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            torch.manual_seed(self.config.get("vocoder_seed", 123))
            speech = token2wav(
                self.detokenizer, codes, embedding=None, token_hop_len=750, pre_lookahead_len=3
            )
        return speech.detach().float().cpu().numpy().reshape(-1)

    @torch.no_grad()
    def rollout(self, row, step, rank, group_size):
        inputs = {
            k: v.to("cuda:0") if torch.is_tensor(v) else v
            for k, v in self.build_prompt(row).items()
        }
        prompt_length = inputs["input_ids"].shape[1]
        self.candidates = []
        metadata = []
        for i in range(group_size):
            self.trace = []
            self.action_count = 0
            self.speech_action_count = 0
            self._speech_started = False
            self.model.eval()
            try:
                generated, audio_ids = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                    max_new_tokens=self.config["max_new_tokens"],
                    eos_token_id=151645,
                    pad_token_id=151643,
                )
            finally:
                # FAC overrides forward at instance level during generate().
                self.head.__dict__.pop("forward", None)
                self.head.crq_past_key_values = None
                self.head.crq_audio_embeds = None
            text = self.processor.decode(
                generated[0, prompt_length:], skip_special_tokens=True
            ).strip()
            emitted = audio_ids[0].tolist()
            first_codec = next((j for j, token in enumerate(emitted) if 0 <= token < 6561), len(emitted))
            audio_codes = [int(t) for t in emitted if 0 <= t < 6561]
            wav = self._decode(audio_codes)
            path = (
                self.output
                / "audio"
                / f"step-{step:05d}"
                / f"rank-{rank:02d}-candidate-{i:02d}.wav"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            if len(wav):
                sf.write(path, wav, 24000)
            candidate = {
                "trace": self.trace,
                "text": text,
                "wav_path": str(path),
                "row": row,
                "old_logp": (
                    torch.cat([t["old_logp"] for t in self.trace if t["used"]])
                    if self.trace
                    else torch.empty(0)
                ),
            }
            self.candidates.append(candidate)
            metadata.append(
                {
                    "rank": rank,
                    "candidate": i,
                    "text": text,
                    "wav_path": str(path),
                    "c_x": row["c_x"],
                    "id": row["id"],
                    "instruction_text": row["instruction_text"],
                    "instruction_wav_path": row["instruction_wav_path"],
                    "student_prompt_name": student_prompt_name(row.get("c_x")),
                    "duration": len(wav) / 24000,
                    "audio_tokens": len(audio_codes),
                    "speech_sampling_version": "full_vocabulary_v2",
                    "initial_audio_tokens": emitted[:15],
                    "initial_audio_bos_tokens": emitted[:first_codec].count(self.head.config.bos_token_id),
                    "policy_tokens": len(candidate["old_logp"]),
                    "truncated": not bool((audio_ids == 6562).any()),
                }
            )
        return metadata

    def logprobs(self, candidate, head=None):
        head = self.head if head is None else head
        device = head.lm_head.weight.device
        blocks, positions, targets = [], [], []
        eos_flags, decision_mask = [], []
        offset = 0
        previous = torch.tensor([head.config.bos_token_id], device=device)
        for record in candidate["trace"]:
            features = record["features"].to(device)
            actions = record["actions"].to(device).reshape(-1)
            up = head.pre_matching(features).reshape(1, -1, head.hidden_size)
            # The original cached CRQ computation consumes these exact blocks.
            prefix = up[:, :-4] + head.lm_head.weight[previous].reshape(1, 1, -1)
            rest = up[:, -4:] + head.lm_head.weight[actions[:-1]].unsqueeze(0)
            block = torch.cat([prefix, rest], dim=1)
            blocks.append(head.input_matching(block))
            positions.extend(range(offset + block.shape[1] - 5, offset + block.shape[1]))
            targets.append(actions)
            eos_flags.extend(record["allow_eos"])
            decision_mask.extend([record["used"]] * len(actions))
            offset += block.shape[1]
            previous = actions[-1:]
        if not blocks:
            raise RuntimeError("No stochastic speech actions; cannot train an empty rollout")
        inputs = torch.cat(blocks, dim=1)
        out = head.crq_transformer(inputs_embeds=inputs, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state[:, positions]
        logits = head.lm_head(head.output_matching(hidden))[0].float() / self.config.get(
            "speech_temperature", 1.0
        )
        penalty = self.config.get("speech_repetition_penalty", 1.0)
        if penalty != 1.0:
            histories = [h for r in candidate["trace"] for h in r["repetition_histories"]]
            if len(histories) != len(logits):
                raise RuntimeError("Missing exact repetition-penalty contexts during replay")
            seen = np.zeros(tuple(logits.shape), dtype=bool)
            for i, history in enumerate(histories):
                seen[i, history] = True
            seen = torch.as_tensor(seen, device=logits.device)
            penalized = torch.where(logits < 0, logits * penalty, logits / penalty)
            logits = torch.where(seen, penalized, logits)
        masks = torch.stack(
            [
                self.support_mask(i, logits.device, allow_eos=flag)
                for i, flag in enumerate(eos_flags)
            ]
        )
        logits = logits.masked_fill(~masks, float("-inf"))
        tokens = torch.cat(targets)
        return logits.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)[decision_mask]

    def audit_freeze(self):
        changed = [
            n for n, p in self.frozen if p._version != self.frozen_versions[n] or p.grad is not None
        ]
        if changed:
            raise RuntimeError(f"Frozen parameters changed or received gradients: {changed[:8]}")
        assert (
            self.head.lm_head.weight.data_ptr()
            != self.model.audio_tower.embed_tokens.weight.data_ptr()
        )
        return {
            "frozen_unchanged": True,
            "trainable_parameters": self.report["trainable_parameters"],
            "head_fingerprint": hashlib.sha256(
                self.head.lm_head.weight.detach().reshape(-1)[:16384].cpu().numpy().tobytes()
            ).hexdigest(),
        }

    def init_distributed(self, rank, world_size, address):
        from datetime import timedelta
        import torch.distributed as dist

        self.rank, self.world_size = rank, world_size
        dist.init_process_group(
            "nccl",
            init_method=address,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=15),
        )
        self.distributed = True
        test = torch.tensor(float(rank + 1), device="cuda:0")
        dist.all_reduce(test)
        expected = world_size * (world_size + 1) / 2
        assert test.item() == expected, (test.item(), expected)
        return {"rank": rank, "collective_test_sum": test.item()}

    def update(self, advantages, accumulation_steps=1, begin=True, finish=True, prompt_weight=None):
        """Accumulate real prompts; idle tail ranks still join the final collective.

        The driver supplies world_size / real_prompts_in_this_update. Combined
        with all-reduce averaging, this gives each real prompt equal weight,
        including when some ranks do not receive a final rollout.
        """
        from fac_grpo.training.objective import clipped_objective
        import torch.distributed as dist
        import math
        import time

        started = time.time()
        scale = 1.0 / accumulation_steps if prompt_weight is None else prompt_weight
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Prompt weight must be finite and positive")
        candidates = [] if advantages is None else self.candidates
        if advantages is not None and (not candidates or len(candidates) != len(advantages)):
            raise ValueError("Each real rollout candidate needs exactly one advantage")
        if begin:
            self.optimizer.zero_grad(set_to_none=True)
        metrics = []
        for candidate, advantage in zip(candidates, [] if advantages is None else advantages):
            lp = self.logprobs(candidate)
            old = candidate["old_logp"].to(lp.device)
            if not torch.isfinite(lp).all():
                raise RuntimeError("Nonfinite student log-probability")
            with torch.no_grad():
                ref = self.logprobs(candidate, self.reference)
            loss, stats = clipped_objective(
                lp, old, ref, advantage, self.config["clip_epsilon"], self.config["kl_beta"]
            )
            (loss * scale / len(candidates)).backward()
            metrics.append(stats)
        result = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]} if metrics else {}
        if not finish:
            result["backward_seconds"] = time.time() - started
            return result
        parameters = list(self.head.parameters())
        if self.distributed:
            # Idle tail ranks contribute zero (or their earlier accumulated
            # gradients), and perform exactly the same collectives/Adam step.
            for p in parameters:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad.div_(self.world_size)
        norm = torch.nn.utils.clip_grad_norm_(parameters, self.config["max_grad_norm"])
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradient norm")
        before = self.head.lm_head.weight.detach().reshape(-1)[:4096].clone()
        self.optimizer.step()
        head_delta = (
            (self.head.lm_head.weight.detach().reshape(-1)[:4096] - before).abs().max().item()
        )
        self.audit_freeze()
        result.update(
            grad_norm=float(norm),
            head_weight_delta_max=head_delta,
            peak_memory_gib=torch.cuda.max_memory_allocated() / 1024**3,
            update_seconds=time.time() - started,
        )
        return result

    def replay_check(self):
        comparisons = []
        with torch.no_grad():
            for c in self.candidates:
                replay = self.logprobs(c)
                delta = replay - c["old_logp"].to(replay.device)
                comparisons.append(
                    {"max_abs": delta.abs().max().item(), "mean_abs": delta.abs().mean().item()}
                )
        maximum = max(x["max_abs"] for x in comparisons)
        if maximum > self.config["replay_tolerance"]:
            raise RuntimeError(f"Rollout/replay policy mismatch: {maximum}; refusing to train")
        return comparisons

    def load_checkpoint(self, checkpoint, load_optimizer=True):
        from fac_grpo.checkpointing.hf_weights import read_speech_head

        path = Path(checkpoint)
        if (path / "training_state.pt").is_file():
            state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
            if state["base_model"] != self.config["student_model"]:
                raise ValueError("Checkpoint base model does not match configuration")
            if load_optimizer:
                from fac_grpo.checkpointing.resume import validate_resume_config
                validate_resume_config(state["config"], self.config)
            if "speech_head" in state:
                self.head.load_state_dict(state["speech_head"], strict=True)
            else:
                hf_path = Path(state["hf_checkpoint"])
                if not hf_path.exists():
                    hf_path = self.output / "checkpoints/hf" / hf_path.name
                self.head.load_state_dict(read_speech_head(hf_path), strict=True)
            if load_optimizer:
                self.optimizer.load_state_dict(state["optimizer"])
                self.pending_rng = state["rng_states"][self.rank]
            return state["step"]
        if (path / "config.json").is_file():
            self.head.load_state_dict(read_speech_head(path), strict=True)
            if load_optimizer:
                raise ValueError("HF exports contain weights only; resume from checkpoint-latest")
            return json.loads((path / "training_metadata.json").read_text())["step"]
        # Compatibility with earlier pilot checkpoints, used only for inference.
        state = torch.load(path / "speech_head.pt", map_location="cpu", weights_only=False)
        if state["base_model"] != self.config["student_model"]:
            raise ValueError("Checkpoint base model does not match configuration")
        self.head.load_state_dict(state["speech_head"], strict=True)
        if load_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        return state["step"]

    def rng_state(self):
        from fac_grpo.checkpointing.checkpoint import capture_rng

        return capture_rng()

    def restore_pending_rng(self):
        from fac_grpo.checkpointing.checkpoint import restore_rng

        if self.pending_rng is not None:
            restore_rng(self.pending_rng)
            assert torch.equal(torch.get_rng_state(), self.pending_rng["torch"])
            assert all(
                torch.equal(a, b)
                for a, b in zip(torch.cuda.get_rng_state_all(), self.pending_rng["cuda"])
            )
            self.pending_rng = None
        return {"rank": self.rank, "rng_ready": True}

    @torch.no_grad()
    def verify_hf_export(self, path):
        """Exercise the public HF auto loader on the complete real checkpoint."""
        from transformers import AutoModelForSeq2SeqLM, AutoProcessor

        loaded = AutoModelForSeq2SeqLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        AutoProcessor.from_pretrained(path, trust_remote_code=True)
        for name, value in self.model.state_dict().items():
            other = loaded.state_dict()[name]
            if not torch.equal(value, other):
                raise RuntimeError(f"HF roundtrip changed parameter: {name}")
        candidate = self.candidates[0]
        before = self.logprobs(candidate)
        after = self.logprobs(candidate, loaded.audio_invert_tower)
        delta = (before - after).abs().max().item()
        if delta > 1e-5:
            raise RuntimeError(f"HF roundtrip changed replay logprobs: {delta}")
        result = {
            "all_parameters_exact": True,
            "speech_head_dtype": "float32",
            "speech_head_untied": True,
            "replay_max_abs": delta,
            "processor_loaded": True,
        }
        del loaded
        torch.cuda.empty_cache()
        return result

    def save(self, step, rng_states, trainer_state, save_state=True):
        from fac_grpo.checkpointing.checkpoint import export_huggingface, publish_training_state

        metadata = dict(trainer_state, step=step, base_model=self.config["student_model"],
                        learning_rates=[group["lr"] for group in self.optimizer.param_groups],
                        lr_schedule="constant", full_training_state=save_state,
                        state_format_version=2 if save_state else None,
                        embedded_speech_head=save_state)
        destination = self.output / "checkpoints/hf" / f"checkpoint-{step:05d}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        path = export_huggingface(self, destination)
        if self.config.get("verify_hf_exports", False):
            from fac_grpo.checkpointing.checkpoint import capture_rng, restore_rng

            rng = capture_rng()
            try:
                validation = self.verify_hf_export(path)
            finally:
                restore_rng(rng)
            (path / "hf_roundtrip.json").write_text(json.dumps(validation, indent=2))
        (path / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (path / "freeze_audit.json").write_text(json.dumps(self.audit_freeze(), indent=2))
        if not save_state:
            return {"hf_checkpoint": str(path), "training_state": None, "step": step}
        if len(rng_states) != self.config["student_workers"]:
            raise ValueError("A complete RNG state for every student rank is required")
        (self.output / "checkpoints/state").mkdir(parents=True, exist_ok=True)
        latest = publish_training_state(
            self.output / "checkpoints/state",
            {
                "format_version": 2,
                "speech_head": self.head.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": step,
                "base_model": self.config["student_model"],
                "config": self.config,
                "hf_checkpoint": str(path),
                "rng_states": rng_states,
                "trainer_state": trainer_state,
                "lr_scheduler": None,  # Constant LR; the optimizer stores the actual LR.
                "lr_schedule": "constant",
            },
            metadata,
            keep_last=self.config["state_keep_last"],
        )
        return {"hf_checkpoint": str(path), "training_state": str(latest), "step": step}
