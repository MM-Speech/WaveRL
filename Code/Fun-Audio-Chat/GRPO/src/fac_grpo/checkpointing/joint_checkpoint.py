"""Atomic full-FAC weights plus every FP32 master/Adam shard and rank RNG."""
import json
import logging
import os
from pathlib import Path
import re
import shutil

import torch

from fac_grpo.checkpointing.checkpoint import export_huggingface, capture_rng, restore_rng


def prune_joint_checkpoints(policy, states):
    """Prune old states without invalidating mapped references or a new save."""
    completed = sorted([p for p in Path(states).iterdir()
                        if re.fullmatch(r'checkpoint-\d+', p.name)
                        and p.is_dir() and not p.is_symlink()],
                       key=lambda p: int(p.name.split('-')[1]), reverse=True)
    pinned = getattr(policy, 'reference_checkpoint', None)
    pinned = Path(pinned).resolve() if pinned is not None else None
    result = dict(removed=[], pinned=[], deferred=[])
    for old in completed[policy.config['state_keep_last']:]:
        if pinned is not None and old.resolve() == pinned:
            # All ranks retain mmap views of this state's immutable reference.
            # Network filesystems may leave open-file tombstones when such a file is unlinked.
            result['pinned'].append(str(old))
            continue
        try:
            shutil.rmtree(old)
        except OSError as error:
            # The latest checkpoint is already committed. A retention failure
            # must not turn a successful optimizer update/save into a failure.
            logging.getLogger(__name__).warning('Deferring old checkpoint cleanup %s: %s', old, error)
            result['deferred'].append(dict(path=str(old), error=str(error)))
        else:
            result['removed'].append(str(old))
    return result


def stage_path(output, step):
    return Path(output) / 'checkpoints/state' / f'checkpoint-{step:05d}.partial'


def prepare_joint_checkpoint(output, step):
    stage = stage_path(output, step)
    if stage.with_name(stage.name.removesuffix('.partial')).exists():
        raise FileExistsError('Refusing to replace a committed joint checkpoint')
    stage.mkdir(parents=True, exist_ok=False)
    return str(stage)


def save_optimizer_shard(policy, step):
    stage = stage_path(policy.output, step)
    if not stage.is_dir():
        raise FileNotFoundError('Joint checkpoint staging directory was not prepared')
    name = f'optimizer-rank-{policy.rank:02d}.pt'
    temporary = stage / (name + '.partial')
    torch.save(policy.optimizer.state_dict(), temporary)
    os.replace(temporary, stage / name)
    record = dict(file=name, bytes=(stage / name).stat().st_size, rank=policy.rank,
                  world_size=policy.world_size, layout_hash=policy.optimizer.layout_hash)
    (stage / f'optimizer-rank-{policy.rank:02d}.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def save_joint_checkpoint(policy, step, rng_states, trainer_state, save_state):
    metadata = dict(trainer_state, step=step, base_model=policy.config['student_model'],
                    learning_rates=[g['lr'] for g in policy.optimizer.param_groups], lr_schedule='constant',
                    full_training_state=save_state, state_format_version=3 if save_state else None,
                    embedded_full_model=save_state, training_scope=policy.config['training_scope'])
    destination = policy.output / 'checkpoints/hf' / f'checkpoint-{step:05d}'
    destination.parent.mkdir(parents=True, exist_ok=True)
    path = export_huggingface(policy, destination)
    if policy.config.get('verify_hf_exports', False):
        rng = capture_rng()
        try:
            check = policy.verify_hf_export(path)
        finally:
            restore_rng(rng)
        (path / 'hf_roundtrip.json').write_text(json.dumps(check, indent=2) + '\n')
    (path / 'training_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (path / 'parameter_audit.json').write_text(json.dumps(policy.audit_freeze(), indent=2) + '\n')
    if not save_state:
        return dict(hf_checkpoint=str(path), training_state=None, step=step)
    if len(rng_states) != policy.world_size:
        raise ValueError('Every student rank must supply its RNG state')
    stage = stage_path(policy.output, step)
    shards = []
    for rank in range(policy.world_size):
        item = json.loads((stage / f'optimizer-rank-{rank:02d}.json').read_text())
        if (item['rank'] != rank or item['world_size'] != policy.world_size or
            item['layout_hash'] != policy.optimizer.layout_hash or
            item['bytes'] != (stage / item['file']).stat().st_size or item['bytes'] <= 0):
            raise ValueError('Missing or inconsistent joint optimizer shard')
        shards.append(item)
    metadata['optimizer_shards'] = shards
    state = dict(format_version=3, model=policy.model.state_dict(),
                 reference_weights=policy.reference_weights.weights, optimizer_shards=shards,
                 trainable_names=[name for name, _ in policy.trainable], optimizer_layout_hash=policy.optimizer.layout_hash,
                 step=step, base_model=policy.config['student_model'], config=policy.config,
                 hf_checkpoint=str(path), rng_states=rng_states, trainer_state=trainer_state,
                 lr_schedule='constant', lr_scheduler=None)
    torch.save(state, stage / 'training_state.pt')
    (stage / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    final = stage.with_name(stage.name.removesuffix('.partial'))
    stage.rename(final)
    states = final.parent
    temporary = states / 'checkpoint-latest.partial'
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(final.name, target_is_directory=True)
    os.replace(temporary, states / 'checkpoint-latest')
    retention = prune_joint_checkpoints(policy, states)
    return dict(hf_checkpoint=str(path), training_state=str(states / 'checkpoint-latest'), step=step,
                retention=retention)


def finite_tensor(tensor):
    return all(bool(torch.isfinite(chunk).all()) for chunk in tensor.detach().reshape(-1).split(1_048_576))


def validate_joint_state(checkpoint, state, config, metadata):
    from fac_grpo.checkpointing.resume import validate_resume_config
    validate_resume_config(state['config'], config)
    if state['format_version'] != 3 or metadata['state_format_version'] != 3:
        raise ValueError('Joint training requires full-model state format3')
    if state['step'] != metadata['step'] or state['base_model'] != config['student_model']:
        raise ValueError('Joint checkpoint identity mismatch')
    for key in ('microstep_cursor', 'dataset_sha256', 'grad_accum', 'world_size', 'run_id'):
        if state['trainer_state'][key] != metadata[key]:
            raise ValueError(f'Joint checkpoint metadata mismatch: {key}')
    if metadata['world_size'] != config['student_workers'] or len(state['rng_states']) != metadata['world_size']:
        raise ValueError('Joint checkpoint worker count or RNG states differ')
    if any(not {'python', 'numpy', 'torch', 'cuda'} <= r.keys() for r in state['rng_states']):
        raise ValueError('Incomplete rank RNG state')
    weights = state['model']
    if not any(n.startswith('language_model.') for n in weights) or not any(n.startswith('audio_invert_tower.') for n in weights):
        raise ValueError('Checkpoint omits the trained backbone or speech head')
    if any(not finite_tensor(t) for t in weights.values()):
        raise ValueError('Nonfinite model weights')
    reference=state.get('reference_weights',{})
    if set(reference) != set(state['trainable_names']):
        raise ValueError('Missing frozen full-policy reference weights')
    if any(name not in weights or tensor.shape != weights[name].shape or not finite_tensor(tensor)
           for name,tensor in reference.items()):
        raise ValueError('Invalid frozen reference state')
    names = set()
    entries = 0
    learning_rates = []
    adam_steps = set()
    if state.get('lr_schedule') != 'constant' or state.get('lr_scheduler') is not None:
        raise ValueError('Joint checkpoint must retain the constant learning-rate schedule')
    shards = state['optimizer_shards']
    if len(shards) != config['student_workers'] or shards != metadata['optimizer_shards']:
        raise ValueError('Incomplete optimizer shard manifest')
    for rank, info in enumerate(shards):
        if info['file'] != f'optimizer-rank-{rank:02d}.pt' or info['rank'] != rank:
            raise ValueError('Unexpected optimizer shard path/rank')
        path = Path(checkpoint) / info['file']
        if path.stat().st_size != info['bytes']:
            raise ValueError('Truncated optimizer shard')
        shard = torch.load(path, map_location='cpu', weights_only=False)
        if shard['rank'] != rank or shard['world_size'] != config['student_workers'] or shard['layout_hash'] != state['optimizer_layout_hash']:
            raise ValueError('Optimizer shard layout mismatch')
        if set(shard['names']) != set(shard['masters']) or names.intersection(shard['names']):
            raise ValueError('Missing or duplicate optimizer masters')
        names.update(shard['names'])
        for name, master in shard['masters'].items():
            if name not in weights or master.dtype != torch.float32 or master.shape != weights[name].shape or not finite_tensor(master):
                raise ValueError(f'Invalid optimizer master: {name}')
            if not torch.equal(master.to(dtype=weights[name].dtype), weights[name]):
                raise ValueError(f'GPU weights differ from the saved FP32 master: {name}')
        optimizer = shard['optimizer']
        if not optimizer['state'] or not optimizer['param_groups']:
            raise ValueError('Missing Adam state')
        rates = [group['lr'] for group in optimizer['param_groups']]
        if rates != metadata['learning_rates']:
            raise ValueError('Optimizer learning rates differ from checkpoint metadata')
        learning_rates.append(rates)
        entries += len(optimizer['state'])
        for values in optimizer['state'].values():
            if any(isinstance(v, torch.Tensor) and not finite_tensor(v) for v in values.values()):
                raise ValueError('Nonfinite Adam state')
            adam_steps.add(int(values['step']))
        del shard
    if names != set(state['trainable_names']):
        raise ValueError('Optimizer shards do not cover all trained parameters')
    return dict(step=state['step'], optimizer_entries=entries, rng_ranks=len(state['rng_states']),
                embedded_full_model=True, optimizer_shards=len(shards),
                learning_rates_by_rank=learning_rates, lr_schedule=state['lr_schedule'],
                adam_steps=sorted(adam_steps), microstep_cursor=metadata['microstep_cursor'],
                prompts_seen=metadata.get('prompts_seen'), run_id=metadata['run_id'])


def load_joint_checkpoint(policy, checkpoint, load_optimizer=True):
    from fac_grpo.checkpointing.resume import validate_resume_config
    checkpoint = Path(checkpoint)
    # Keep immutable reference tensors backed by the checkpoint mapping. All
    # six local ranks then share its physical pages instead of retaining six
    # anonymous CPU copies alongside their full-precision swap backups.
    # The live model is copied by load_state_dict; optimizer shards still have
    # ordinary private storage. The reference is only read, as audited below.
    state = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=False, mmap=True)
    if state.get('format_version') != 3:
        raise ValueError('Cannot resume backbone training from a speech-head-only state')
    validate_resume_config(state['config'], policy.config)
    policy.model.load_state_dict(state['model'], strict=True)
    if set(state.get('reference_weights',{})) != set(policy.reference_weights.weights):
        raise ValueError('Missing or incompatible fixed reference weights')
    policy.reference_weights.weights=state['reference_weights']
    policy.reference_weights.versions={name:p._version for name,p in policy.reference_weights.weights.items()}
    policy.reference_checkpoint = checkpoint.resolve()
    if load_optimizer:
        shard = torch.load(checkpoint / f'optimizer-rank-{policy.rank:02d}.pt', map_location='cpu', weights_only=False)
        policy.optimizer.load_state_dict(shard)
        policy.pending_rng = state['rng_states'][policy.rank]
    policy.frozen_versions = {name: p._version for name, p in policy.frozen}
    return state['step']
