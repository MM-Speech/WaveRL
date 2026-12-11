"""Step-Audio 2 uses one next-token distribution over the interleaved reply."""
from datetime import timedelta
from pathlib import Path
import hashlib
import io
import json
import math
import time

import numpy as np
import soundfile as sf
import torch
from stepaudio2 import StepAudio2
from utils import padding_mels
from step_grpo.optim.cpu_reference import CPUReference
from step_grpo.optim.joint_optimizer import ShardedCPUAdamW
from step_grpo.training.objective import clipped_objective

AUDIO_OFFSET = 151696
CODEBOOK_SIZE = 6561
AUDIO_START = 151688
AUDIO_PATCH = 151690


class StepPolicy:
    def __init__(self, config, output_dir, rank=0):
        self.config, self.output, self.rank = config, Path(output_dir), rank
        self.world_size = config['student_workers']
        self.engine = StepAudio2(config['student_model'])
        self.model = self.engine.llm
        self.tokenizer = self.engine.llm_tokenizer
        for symbol, expected in [('<audio_start>', AUDIO_START), ('<audio_patch>', AUDIO_PATCH),
                                 ('<audio_0>', AUDIO_OFFSET), ('<audio_6560>', AUDIO_OFFSET + CODEBOOK_SIZE - 1)]:
            if self.tokenizer.convert_tokens_to_ids(symbol) != expected:
                raise ValueError(f'Unexpected Step tokenizer mapping for {symbol}')
        if (config['sampling_top_p'], config['sampling_top_k'], config['sampling_repetition_penalty']) != (1., 0, 1.):
            raise ValueError('Rollout and replay implement temperature-only sampling')
        self.model.requires_grad_(True)
        self.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.adapter.gradient_checkpointing = False
        self.model.encoder.gradient_checkpointing = False
        self.train_frontend = config['train_input_audio']
        if not self.train_frontend:
            self.model.encoder.requires_grad_(False).eval()
            self.model.adapter.requires_grad_(False).eval()
        named = list(self.model.named_parameters())
        self.trainable = [(n,p) for n,p in named if p.requires_grad]
        self.frozen = [(n,p) for n,p in named if not p.requires_grad]
        self.frozen_versions = {n:p._version for n,p in self.frozen}
        manifest = json.loads((Path(config['student_model'])/'model.safetensors.index.json').read_text())['weight_map']
        if set(manifest) != {n for n,p in named}:
            raise ValueError('Trainable parameter names differ from the original checkpoint')
        expected_frozen = {n for n in manifest if n.startswith(('encoder.', 'adapter.')) and not self.train_frontend}
        if expected_frozen != set(self.frozen_versions):
            raise ValueError('Frozen parameter names disagree with the Step frontend boundary')
        self.reference_weights = CPUReference(self.trainable)
        # Incremental and dense BF16 attention differ enough to distort GRPO
        # ratios on this backend. Keep acoustic feature extraction native BF16.
        self.model.model.float()
        self.model.lm_head.float()
        self.optimizer = ShardedCPUAdamW(self.trainable, rank, self.world_size, config['learning_rate'])
        self.decoder = None
        self.pending_rng = None
        self.candidates = []
        self.report = dict(trainable_parameters=sum(p.numel() for _, p in self.trainable),
                           frozen_parameters=sum(p.numel() for _,p in self.frozen),
                           frozen_tensors=len(self.frozen), trainable_names=[n for n,_ in self.trainable],
                           training_scope=config['training_scope'], backbone_dtype='float32',
                           optimizer_layout_hash=self.optimizer.layout_hash)
        self.resume_step = None
        if config.get('resume_checkpoint'):
            from step_grpo.checkpointing.joint_checkpoint import load_joint_checkpoint
            self.resume_step = load_joint_checkpoint(self, config['resume_checkpoint'])
        self.report.update(resume_step=self.resume_step, optimizer_state_entries=len(self.optimizer.state))

    def prompt(self, wav):
        messages = [{'role':'system','content':'You are a helpful assistant.'},
                    {'role':'human','content':[{'type':'audio','audio':wav}]},
                    {'role':'assistant','content':'<tts_start>','eot':False}]
        parts, mels = self.engine.apply_chat_template(messages)
        ids = torch.cat([self.tokenizer(s, return_tensors='pt').input_ids for s in parts], 1).cuda()
        mel, lengths = padding_mels(mels)
        return ids, mel.cuda(), lengths.cuda()

    def embeddings(self, prompt):
        ids, mel, lengths = prompt
        features, lengths = self.model.encoder(mel.to(self.model.encoder.conv1.weight.dtype), lengths)
        features = self.model.adapter(features)
        spans = ((lengths-1)//2+1).tolist()
        starts = (ids[0].eq(AUDIO_START).nonzero().flatten()+1).tolist()
        if len(starts) != len(spans) or sum(spans) != int(ids.eq(AUDIO_PATCH).sum()):
            raise ValueError('Input audio mel/placeholder lengths disagree')
        emb = self.model.model.embed_tokens(ids)
        for chunk, (start, length) in enumerate(zip(starts, spans)):
            if not ids[0, start:start+length].eq(AUDIO_PATCH).all():
                raise ValueError('Input audio placeholder displaced')
            emb[0, start:start+length] = features[chunk, :length].to(emb.dtype)
        return emb

    def logits(self, hidden):
        # The rest of the padded output rows have no decodable Step codec entry.
        logits = self.model.lm_head(hidden)[..., :AUDIO_OFFSET+CODEBOOK_SIZE].float()
        return logits / self.config['speech_temperature']

    @torch.no_grad()
    def draw(self, prompt):
        self.model.eval()
        inputs = dict(inputs_embeds=self.embeddings(prompt))
        actions, logps = [], []
        for _ in range(self.config['max_new_tokens']):
            result = self.model.model(**inputs, use_cache=True, return_dict=True)
            logits = self.logits(result.last_hidden_state[:, -1])
            logp = logits.log_softmax(-1)
            token = torch.multinomial(logp.exp(), 1)
            actions.append(token)
            logps.append(logp.gather(-1, token))
            if int(token) == self.engine.eos_token_id:
                break
            inputs = dict(input_ids=token, past_key_values=result.past_key_values)
        return torch.cat(actions, 1)[0], torch.cat(logps, 1)[0]

    def logprobs(self, prompt, actions):
        emb = torch.cat([self.embeddings(prompt), self.model.model.embed_tokens(actions[:-1][None])], dim=1)
        hidden = self.model.model(inputs_embeds=emb, use_cache=False, return_dict=True).last_hidden_state
        hidden = hidden[0, -actions.numel():]
        parts = []
        for features, targets in zip(hidden.split(32), actions.split(32)):
            # Checkpoint the large-vocabulary projection, as well as the transformer.
            def selected(x, y):
                return -torch.nn.functional.cross_entropy(self.logits(x), y, reduction='none')
            if torch.is_grad_enabled():
                parts.append(torch.utils.checkpoint.checkpoint(selected, features, targets, use_reentrant=False))
            else:
                parts.append(selected(features, targets))
        return torch.cat(parts)

    @torch.no_grad()
    def rollout(self, row, step, rank, group_size):
        self.candidates = []
        self.current_prompt = self.prompt(row['instruction_wav_path'])
        records = []
        for i in range(group_size):
            actions, old = self.draw(self.current_prompt)
            raw = actions.tolist()
            eos = self.engine.eos_token_id
            text = self.tokenizer.decode([t for t in raw if t < AUDIO_START and t != eos], skip_special_tokens=True).strip()
            codes = [t-AUDIO_OFFSET for t in raw if t >= AUDIO_OFFSET]
            path = self.output/'audio'/f'step-{step:05d}'/f'rank-{rank:02d}-candidate-{i:02d}.wav'
            path.parent.mkdir(exist_ok=True, parents=True)
            duration = 0.
            if codes:
                if self.decoder is None:
                    from token2wav import Token2wav
                    from step_grpo.checkpointing.checkpoint import capture_rng, restore_rng
                    saved_rng = capture_rng()
                    try:
                        self.decoder = Token2wav(str(Path(self.config['student_model'])/'token2wav'))
                    finally:
                        restore_rng(saved_rng)
                # A fixed vocoder seed isolates decoder noise from policy exploration.
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(self.config['vocoder_seed'])
                    blob = self.decoder(codes, self.config['speaker_wav'])
                info = sf.info(io.BytesIO(blob))
                if info.frames <= 0 or info.samplerate != 24000:
                    raise ValueError('Invalid Step Token2wav result')
                path.write_bytes(blob)
                duration = info.duration
            self.candidates.append((actions, old))
            records.append(dict(rank=rank, candidate=i, text=text, wav_path=str(path),
                        id=row['id'], instruction_text=row['instruction_text'], c_x=row['c_x'],
                        instruction_wav_path=row['instruction_wav_path'], duration=duration,
                        policy_tokens=len(raw), audio_tokens=len(codes), student_prompt_name='step_audio_2_s2s',
                        action_ids=raw, speech_sampling_version=self.config['speech_sampling_version'],
                        truncated=raw[-1] != eos))
        return records

    @torch.no_grad()
    def replay_check(self):
        self.model.eval()
        results = []
        for actions, old in self.candidates:
            delta = self.logprobs(self.current_prompt, actions) - old
            mean, maximum = float(delta.abs().mean()), float(delta.abs().max())
            if not math.isfinite(maximum) or maximum > self.config['replay_tolerance'] or mean > .002:
                raise RuntimeError(f'Cached/dense policy mismatch, mean={mean}, max={maximum}')
            results.append(dict(max_abs=maximum, mean_abs=mean))
        return results

    def update(self, advantages, accumulation_steps=1, begin=True, finish=True, prompt_weight=None):
        started = time.time()
        scale = 1/accumulation_steps if prompt_weight is None else prompt_weight
        if begin:
            self.optimizer.zero_grad()
        batch = self.candidates if advantages is not None else []
        if advantages is not None and len(advantages) != len(batch):
            raise ValueError('Candidate/advantage count differs')
        statistics = []
        if batch:
            self.model.eval()
            with torch.no_grad(), self.reference_weights.score(self.trainable):
                ref = [self.logprobs(self.current_prompt, ids) for ids, _ in batch]
            self.model.train()
            if not self.train_frontend:
                self.model.encoder.eval()
                self.model.adapter.eval()
            for (ids, old), reference, advantage in zip(batch, ref, advantages):
                logp = self.logprobs(self.current_prompt, ids)
                loss, stats = clipped_objective(logp, old, reference, advantage,
                                                self.config['clip_epsilon'], self.config['kl_beta'])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite Step GRPO loss')
                (loss * scale / len(batch)).backward()
                statistics.append(stats)
        out = {k: float(np.mean([s[k] for s in statistics])) for k in statistics[0]} if statistics else {}
        if finish:
            if batch:
                missing = [name for name,p in self.trainable if p.grad is None]
                if missing:
                    raise RuntimeError(f'Disconnected Step parameters: {missing[:10]}')
                out['gradient_tensors'] = len(self.trainable)
                for label, parameter in self.probes().items():
                    if parameter.grad is None:
                        raise RuntimeError(f'Missing {label} gradient')
                    out[label+'_gradient_norm'] = float(torch.linalg.vector_norm(parameter.grad, dtype=torch.float32))
            self.check_frozen_frontend()
            out['frozen_gradient_tensors'] = 0
            out['grad_norm'] = self.optimizer.step(self.config['max_grad_norm'])
        out['update_seconds'] = time.time()-started
        return out

    def probes(self):
        probes = dict(embeddings=self.model.model.embed_tokens.weight,
                    backbone=self.model.model.layers[0].self_attn.q_proj.weight, joint_head=self.model.lm_head.weight)

        if self.train_frontend:
            probes.update(input_encoder=self.model.encoder.conv1.weight, adaptor=self.model.adapter.linear2.weight)
        return probes

    def check_frozen_frontend(self):
        for name, p in self.frozen:
            if p.requires_grad or p.grad is not None or p._version != self.frozen_versions[name]:
                raise RuntimeError(f'Frozen frontend parameter changed: {name}')

    def audit_freeze(self):
        self.check_frozen_frontend()
        self.reference_weights.audit()
        def digest(weight):
            return hashlib.sha256(weight.detach().flatten()[:16384].float().cpu().numpy().tobytes()).hexdigest()
        return dict(head_fingerprint=digest(self.model.lm_head.weight),
                    backbone_fingerprint=digest(self.probes()['backbone']), trainable_parameters=self.report['trainable_parameters'])

    def verify_hf_export(self, path):
        from safetensors import safe_open
        import json
        mapping = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        state = self.model.state_dict()
        for shard in sorted(set(mapping.values())):
            with safe_open(path/shard, framework='pt', device='cpu') as f:
                for name in f.keys():
                    if not torch.equal(f.get_tensor(name), state[name].detach().cpu()):
                        raise ValueError(f'Export differs: {name}')
        return dict(all_parameters_exact=True, tensors=len(mapping))

    def init_distributed(self, rank, world_size, address):
        import torch.distributed as dist
        dist.init_process_group('nccl', init_method=address, rank=rank, world_size=world_size, timeout=timedelta(minutes=15))
        t = torch.ones(1, device='cuda')
        dist.all_reduce(t)
        if int(t) != world_size:
            raise RuntimeError('Student collective failed')
        return dict(rank=rank, world_size=world_size)

    def rng_state(self):
        from step_grpo.checkpointing.checkpoint import capture_rng
        return capture_rng()

    def restore_pending_rng(self):
        from step_grpo.checkpointing.checkpoint import restore_rng
        if self.pending_rng is not None:
            restore_rng(self.pending_rng)
            self.pending_rng = None
        return dict(rank=self.rank, rng_ready=True)

    def prepare_checkpoint(self, step):
        from step_grpo.checkpointing.joint_checkpoint import prepare_joint_checkpoint
        return prepare_joint_checkpoint(self.output, step)

    def save_optimizer_shard(self, step):
        from step_grpo.checkpointing.joint_checkpoint import save_optimizer_shard
        return save_optimizer_shard(self, step)

    def save(self, step, rng_states, trainer_state, save_state=True):
        from step_grpo.checkpointing.joint_checkpoint import save_joint_checkpoint
        return save_joint_checkpoint(self, step, rng_states, trainer_state, save_state)
