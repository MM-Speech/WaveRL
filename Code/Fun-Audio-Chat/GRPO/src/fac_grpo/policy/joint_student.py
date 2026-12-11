"""Joint FAC backbone/speech policy with differentiable multimodal replay."""
import copy
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace, MethodType

import numpy as np
import torch
from torch import nn

from fac_grpo.policy.student import SpeechPolicy
from fac_grpo.optim.joint_optimizer import ShardedCPUAdamW
from fac_grpo.optim.cpu_reference import CPUReference


def cpu_copy(value):
    return value.detach().cpu().clone() if torch.is_tensor(value) else value


@contextmanager
def replace_forward(module, function):
    previous = module.__dict__.get('forward')
    module.forward = function
    try:
        yield
    finally:
        if previous is None:
            module.__dict__.pop('forward', None)
        else:
            module.forward = previous


class JointSpeechPolicy(SpeechPolicy):
    def __init__(self, config, output_dir, rank=0):
        from funaudiochat.register import register_funaudiochat
        from transformers import AutoModelForSeq2SeqLM, AutoProcessor
        register_funaudiochat()
        if not config.get('train_backbone') or config.get('text_greedy') is not False:
            raise ValueError('Joint training requires a trainable backbone and stochastic text actions')
        self.config, self.output, self.rank = config, Path(output_dir), rank
        self.world_size = config['student_workers']
        self.processor = AutoProcessor.from_pretrained(config['student_model'])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config['student_model'], torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map='cuda:0').eval()
        self.head = self.model.audio_invert_tower
        self.head.lm_head.weight = nn.Parameter(self.head.lm_head.weight.detach().clone())
        self.head.float()
        self.model.requires_grad_(True)
        if not config['train_input_audio']:
            self.model.audio_tower.requires_grad_(False)
            self.model.continuous_audio_tower.requires_grad_(False)
        # Preserve the original weights on CPU before upcasting the backbone.
        # FP32 replay keeps the established strict cached/dense tolerance.
        self.reference_weights = CPUReference([(n,p) for n,p in self.model.named_parameters() if p.requires_grad])
        self.reference = object()
        # FAC casts continuous features to the text embedding dtype before the
        # discrete audio projection, so all FAC modules must share FP32 here.
        # Frozen input modules stay frozen; dtype does not change update scope.
        self.model.float()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if any(isinstance(m, nn.Dropout) and m.p for m in self.model.modules()):
            raise ValueError('Exact eval/train replay requires zero dropout')
        self.trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.frozen = [(n, p) for n, p in self.model.named_parameters() if not p.requires_grad]
        self.frozen_versions = {n: p._version for n, p in self.frozen}
        self.optimizer = ShardedCPUAdamW(self.trainable, rank, self.world_size, config['learning_rate'])
        self.model.sp_gen_kwargs.update(text_greedy=False, only_crq_sampling=True,
                                        disable_speech=False, force_text_abos=True)
        self._original_generate = type(self.head).crq_generate_forward
        self._install_capture()
        self._joint_capture = False
        self._install_joint_capture()
        self.candidates, self.pending_rng = [], None
        self.distributed, self.detokenizer, self.resume_step = False, None, None
        self.report = dict(training_scope=config['training_scope'], train_backbone=True,
                           train_input_audio=config['train_input_audio'], text_greedy=False,
                           policy_actions='sampled_text_and_original_crq_tokens',
                           speech_sampling_version='full_vocabulary_v2',
                           trainable_prefix='language_model + audio_invert_tower + configured audio input modules',
                           output_weight_untied=True,
                           trainable_parameters=sum(p.numel() for _, p in self.trainable),
                           frozen_parameters=sum(p.numel() for _, p in self.frozen),
                           trainable_names=[n for n, _ in self.trainable],
                           optimizer='rank_sharded_cpu_fp32_adamw_v1',
                           backbone_dtype='float32', speech_head_dtype='float32', frozen_reference_location='cpu',
                           optimizer_shard_parameters=self.optimizer.loads[rank],
                           optimizer_state_entries=0)
        if config.get('resume_checkpoint'):
            self.resume_step = self.load_checkpoint(config['resume_checkpoint'])
        self.report.update(resume_step=self.resume_step, optimizer_state_entries=len(self.optimizer.state))

    def build_prompt(self, row):
        inputs = super().build_prompt(row)
        self._joint_prompt = {k: cpu_copy(v) for k, v in inputs.items()}
        return inputs

    def _install_joint_capture(self):
        original = self.model.prepare_inputs_for_generation
        policy = self

        def prepare(model, input_ids, *args, **kwargs):
            result = original(input_ids, *args, **kwargs)
            if policy._joint_capture:
                if model.is_prefill:
                    policy._joint_trace = []
                    policy._joint_rollouts.append(policy._joint_trace)
                speech = kwargs.get('speech_ids')
                policy._joint_trace.append(dict(
                    prefill=bool(model.is_prefill), previous_text_id=cpu_copy(input_ids[:, -1:]),
                    active_speech=bool(model.generate_speech.any()),
                    speech_tail=cpu_copy(speech[:, -model.config.audio_config.group_size:])
                    if speech is not None and speech.numel() else None,
                    single_modal=bool(kwargs.get('single_modal', False))))
            return result
        self.model.prepare_inputs_for_generation = MethodType(prepare, self.model)

        def capture_inputs(module, args, kwargs):
            if self._joint_capture:
                row = self._joint_trace[-1]
                row.update(input_embeddings=cpu_copy(kwargs['inputs_embeds']),
                           position_ids=cpu_copy(kwargs.get('position_ids')),
                           attention_mask=cpu_copy(kwargs.get('attention_mask')))
        self.model.language_model.register_forward_pre_hook(capture_inputs, with_kwargs=True)

    @contextmanager
    def _capture_text_sampler(self):
        module = importlib.import_module(type(self.model).__module__)
        original = module.torch
        policy = self

        class TorchProxy:
            def __getattr__(self, name):
                return getattr(original, name)

            def multinomial(self, probabilities, *args, **kwargs):
                sampled = original.multinomial(probabilities, *args, **kwargs)
                if policy._joint_capture and probabilities.shape[-1] == policy.model.vocab_size:
                    row = policy._joint_trace[-1]
                    forced = len(policy._joint_trace) == 1
                    replaced_by_audio_eos = row['active_speech'] and bool(
                        (policy.trace[-1]['actions'] == policy.head.config.eos_token_id).any())
                    row.update(text_action=cpu_copy(sampled.reshape(-1)),
                               text_old_logp=cpu_copy(probabilities.gather(-1, sampled).log().reshape(-1)),
                               text_used=not (forced or replaced_by_audio_eos))
                return sampled
        module.torch = TorchProxy()
        try:
            yield
        finally:
            module.torch = original

    @torch.no_grad()
    def rollout(self, row, step, rank, group_size):
        self._joint_rollouts = []
        self._joint_capture = True
        try:
            with self._capture_text_sampler():
                metadata = super().rollout(row, step, rank, group_size)
        finally:
            self._joint_capture = False
        if len(self._joint_rollouts) != len(self.candidates):
            raise RuntimeError('Missing joint rollout traces')
        for candidate, trace, record in zip(self.candidates, self._joint_rollouts, metadata):
            if len(trace) != len(candidate['trace']) or any('text_used' not in r for r in trace):
                raise RuntimeError('Incomplete speech/text action alignment')
            text_lp = [r['text_old_logp'] for r in trace if r['text_used']]
            candidate['joint'] = dict(prompt=self._joint_prompt, trace=trace)
            candidate['old_logp'] = torch.cat([candidate['old_logp'], *text_lp])
            record.update(policy_tokens=len(candidate['old_logp']), text_policy_tokens=len(text_lp),
                          training_scope=self.config['training_scope'])
        return metadata

    def _prompt_embeddings(self, model, prompt):
        """Reuse FAC's exact audio/text embedding construction without a trunk/head pass."""
        captured = {}

        def language(*args, **kwargs):
            embeds = kwargs['inputs_embeds']
            captured['inputs'] = embeds
            return SimpleNamespace(hidden_states=(torch.zeros_like(embeds),),
                                   logits=embeds.new_empty(0), loss=None, past_key_values=None, attentions=None)

        def head(*args, **kwargs):
            captured['text_bonus'] = kwargs['inputs_embeds']
            return SimpleNamespace(loss=None, logits=kwargs['inputs_embeds'].new_empty(0))

        inputs = {k: v.to('cuda:0').clone() if torch.is_tensor(v) else v for k, v in prompt.items()}
        with replace_forward(model.language_model, language), replace_forward(model.audio_invert_tower, head):
            model(**inputs, use_cache=False, return_dict=True)
        return captured['inputs'], captured['text_bonus'].detach()

    def _replay_features(self, candidate, model):
        trace = candidate['joint']['trace']
        first, bonus = self._prompt_embeddings(model, candidate['joint']['prompt'])
        blocks, bonuses = [first], [bonus]
        for row in trace[1:]:
            text = model.get_input_embeddings()(row['previous_text_id'].to('cuda:0'))
            block = text
            if row['active_speech'] and row['speech_tail'] is not None:
                audio = model.audio_tower(row['speech_tail'].to('cuda:0'))[0]
                block = audio if row['single_modal'] else (text + audio) / 2
            blocks.append(block)
            bonuses.append(text.detach())
        inputs = torch.cat(blocks, dim=1)
        input_error = max(float((block.detach().float()-row['input_embeddings'].to(block.device).float()).abs().max())
                          for block, row in zip(blocks, trace))
        positions = [r['position_ids'] for r in trace]
        if any(p is None for p in positions):
            raise RuntimeError('Joint replay needs the actual generation position IDs')
        attention = trace[-1]['attention_mask']
        output = model.language_model.model(
            inputs_embeds=inputs, position_ids=torch.cat(positions, dim=-1).to('cuda:0'),
            attention_mask=attention.to('cuda:0') if attention is not None else None,
            use_cache=False, output_hidden_states=False, return_dict=True)
        features, text_hidden, targets = [], [], []
        offset = 0
        for row, block, bonus in zip(trace, blocks, bonuses):
            length = block.shape[1]
            hidden = output.last_hidden_state[:, offset:offset+length]
            features.append((hidden + bonus).float())
            if row['text_used']:
                text_hidden.append(hidden[:, -1])
                targets.append(row['text_action'].to('cuda:0'))
            offset += length
        self._last_joint_replay = dict(input_embedding_max_abs=input_error,
            speech_feature_max_abs=max(float((f.detach()-r['features'].to(f.device)).abs().max())
                                       for f,r in zip(features,candidate['trace'])))
        text_logps = []
        if text_hidden:
            hidden = torch.cat(text_hidden)
            tokens = torch.cat(targets)
            for start in range(0, len(tokens), 64):
                logits = model.language_model.lm_head(hidden[start:start+64]).float()
                # Generation uses temperature1, top_p1, top_k0 and no text penalties.
                text_logps.append(logits.log_softmax(-1).gather(-1, tokens[start:start+64, None]).squeeze(-1))
        return features, text_logps

    def logprobs(self, candidate, head=None):
        if head is not None and head is not self.reference:
            raise ValueError('Joint replay requires the corresponding complete reference model')
        if head is self.reference:
            with self.reference_weights.score(self.trainable):
                return self._joint_logprobs(candidate, training=False)
        return self._joint_logprobs(candidate, training=torch.is_grad_enabled())

    def _joint_logprobs(self, candidate, training):
        model = self.model
        model.train(training)
        features, text = self._replay_features(candidate, model)
        replay = dict(candidate, trace=[dict(row, features=f) for row, f in zip(candidate['trace'], features)])
        speech = SpeechPolicy.logprobs(self, replay, head=model.audio_invert_tower)
        return torch.cat([speech, *text])

    def replay_check(self):
        import json
        comparisons = []
        with torch.no_grad():
            for candidate in self.candidates:
                replay = self.logprobs(candidate)
                delta = replay-candidate['old_logp'].to(replay.device)
                comparisons.append(dict(self._last_joint_replay,
                                        max_abs=float(delta.abs().max()), mean_abs=float(delta.abs().mean())))
        destination = self.output / 'logs/joint_replay_diagnostics.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(comparisons, indent=2)+'\n')
        if max(r['max_abs'] for r in comparisons) > self.config['replay_tolerance']:
            raise RuntimeError(f'Joint rollout/replay mismatch: {comparisons}; refusing to train')
        return comparisons

    def audit_freeze(self):
        changed = [name for name, p in self.frozen if p._version != self.frozen_versions[name] or p.grad is not None]
        if changed:
            raise RuntimeError(f'Frozen input modules changed: {changed[:5]}')
        self.reference_weights.audit()
        tensors = dict(self.model.named_parameters())
        backbone = next(p for n, p in self.trainable if n.startswith('language_model.model.layers.'))
        fingerprint = lambda p: hashlib.sha256(p.detach().reshape(-1)[:16384].float().cpu().numpy().tobytes()).hexdigest()
        return dict(frozen_unchanged=True, trainable_parameters=self.report['trainable_parameters'],
                    head_fingerprint=fingerprint(self.head.lm_head.weight), backbone_fingerprint=fingerprint(backbone),
                    train_backbone=True, optimizer_layout_hash=self.optimizer.layout_hash,
                    text_head_trainable=tensors['language_model.lm_head.weight'].requires_grad)

    def update(self, advantages, accumulation_steps=1, begin=True, finish=True, prompt_weight=None):
        from fac_grpo.training.objective import clipped_objective
        import math
        import time
        started = time.time()
        scale = 1 / accumulation_steps if prompt_weight is None else prompt_weight
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid prompt normalization')
        candidates = [] if advantages is None else self.candidates
        if advantages is not None and len(advantages) != len(candidates):
            raise ValueError('Candidate advantage alignment differs')
        if begin:
            self.optimizer.zero_grad()
        metrics = []
        for candidate, advantage in zip(candidates, [] if advantages is None else advantages):
            with torch.no_grad():
                reference = self.logprobs(candidate, self.reference)
            logp = self.logprobs(candidate)
            if not torch.isfinite(logp).all():
                raise RuntimeError('Nonfinite joint log probabilities')
            loss, stats = clipped_objective(logp, candidate['old_logp'].to(logp.device), reference,
                                           advantage, self.config['clip_epsilon'], self.config['kl_beta'])
            (loss * scale / len(candidates)).backward()
            metrics.append(stats)
        result = {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]} if metrics else {}
        if not finish:
            return dict(result, backward_seconds=time.time()-started)
        probes = dict(speech_head=self.head.lm_head.weight,
                      backbone=next(p for n, p in self.trainable if n.startswith('language_model.model.layers.')),
                      text_head=self.model.language_model.lm_head.weight)
        before = {name: p.detach().reshape(-1)[:16384].float().clone() for name, p in probes.items()}
        for name, p in probes.items():
            result[name+'_gradient_norm'] = 0.0 if p.grad is None else float(p.grad.float().norm())
        norm = self.optimizer.step(self.config['max_grad_norm'])
        for name, p in probes.items():
            result[name+'_weight_delta_max'] = float((p.detach().reshape(-1)[:16384].float()-before[name]).abs().max())
        self.audit_freeze()
        return dict(result, grad_norm=norm, head_weight_delta_max=result['speech_head_weight_delta_max'],
                    peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3, update_seconds=time.time()-started)

    def load_checkpoint(self, checkpoint, load_optimizer=True):
        from fac_grpo.checkpointing.joint_checkpoint import load_joint_checkpoint
        return load_joint_checkpoint(self, checkpoint, load_optimizer=load_optimizer)

    def prepare_checkpoint(self, step):
        from fac_grpo.checkpointing.joint_checkpoint import prepare_joint_checkpoint
        return prepare_joint_checkpoint(self.output, step)

    def save_optimizer_shard(self, step):
        from fac_grpo.checkpointing.joint_checkpoint import save_optimizer_shard
        return save_optimizer_shard(self, step)

    def save(self, step, rng_states, trainer_state, save_state=True):
        from fac_grpo.checkpointing.joint_checkpoint import save_joint_checkpoint
        return save_joint_checkpoint(self, step, rng_states, trainer_state, save_state)

    @torch.no_grad()
    def verify_hf_export(self, path):
        from transformers import AutoModelForSeq2SeqLM, AutoProcessor
        loaded = AutoModelForSeq2SeqLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.float32,
            attn_implementation='sdpa', device_map='cuda:0').eval()
        # Match the configured input-module dtypes as well as the trained modules.
        loaded.audio_tower.to(dtype=next(self.model.audio_tower.parameters()).dtype)
        loaded.continuous_audio_tower.to(dtype=next(self.model.continuous_audio_tower.parameters()).dtype)
        AutoProcessor.from_pretrained(path, trust_remote_code=True)
        other = loaded.state_dict()
        for name, tensor in self.model.state_dict().items():
            if not torch.equal(tensor, other[name]):
                raise RuntimeError(f'Full HF export changed weight: {name}')
        candidate = self.candidates[0]
        before = self.logprobs(candidate)
        features, text = self._replay_features(candidate, loaded)
        replay = dict(candidate, trace=[dict(r, features=f) for r, f in zip(candidate['trace'], features)])
        speech = SpeechPolicy.logprobs(self, replay, loaded.audio_invert_tower)
        after = torch.cat([speech, *text])
        difference = float((before-after).abs().max())
        if difference > 1e-5:
            raise RuntimeError(f'Full HF export changed joint log probabilities: {difference}')
        del other, loaded
        torch.cuda.empty_cache()
        return dict(all_parameters_exact=True, backbone_included=True,
                    speech_head_dtype='float32', speech_head_untied=True,
                    joint_replay_max_abs=difference, processor_loaded=True)
