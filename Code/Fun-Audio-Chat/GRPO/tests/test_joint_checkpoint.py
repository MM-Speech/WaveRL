import copy
import errno
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from fac_grpo.optim.cpu_reference import CPUReference
from fac_grpo.optim.joint_optimizer import ShardedCPUAdamW
from fac_grpo.checkpointing.joint_checkpoint import prepare_joint_checkpoint,save_optimizer_shard,save_joint_checkpoint,load_joint_checkpoint,validate_joint_state,prune_joint_checkpoints
from fac_grpo.checkpointing.checkpoint import capture_rng

class JointCheckpointTests(unittest.TestCase):
    def test_retention_keeps_mapped_reference_and_latest_three_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            states = Path(temporary)
            for step in [130, 140, 150, 160, 170]:
                (states / f'checkpoint-{step:05d}').mkdir()
            policy = SimpleNamespace(config={'state_keep_last': 3},
                                     reference_checkpoint=states / 'checkpoint-00140')
            result = prune_joint_checkpoints(policy, states)
            self.assertFalse((states / 'checkpoint-00130').exists())
            self.assertEqual(result['pinned'], [str(states / 'checkpoint-00140')])
            for step in [140, 150, 160, 170]:
                self.assertTrue((states / f'checkpoint-{step:05d}').is_dir())

    def test_busy_old_state_does_not_fail_committed_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            states = Path(temporary)
            for step in [140, 150, 160, 170]:
                (states / f'checkpoint-{step:05d}').mkdir()
            (states / 'checkpoint-latest').symlink_to('checkpoint-00170')
            policy = SimpleNamespace(config={'state_keep_last': 3})
            for code in [errno.ENOTEMPTY, errno.EBUSY]:
                with self.subTest(errno=code), patch('fac_grpo.checkpointing.joint_checkpoint.shutil.rmtree',
                        side_effect=OSError(code, 'open mapped file')) as remove, \
                        self.assertLogs('fac_grpo.checkpointing.joint_checkpoint', level='WARNING'):
                    result = prune_joint_checkpoints(policy, states)
                remove.assert_called_once_with(states / 'checkpoint-00140')
                self.assertEqual(len(result['deferred']), 1)
                self.assertEqual((states / 'checkpoint-latest').resolve(), states / 'checkpoint-00170')

    def test_resumed_reference_is_file_backed_and_does_not_modify_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            model = torch.nn.Module()
            model.language_model = torch.nn.Linear(3, 2, bias=False)
            model.audio_invert_tower = torch.nn.Linear(2, 2, bias=False)
            named = list(model.named_parameters())
            reference = CPUReference(named)
            original = {n: p.detach().clone() for n, p in named}
            with torch.no_grad():
                for _, p in named:
                    p.add_(2)
            current = {n: p.detach().clone() for n, p in named}
            cfg = dict(student_model='test-base', student_workers=1, train_backbone=True)
            checkpoint = path / 'training_state.pt'
            torch.save(dict(format_version=3, config=cfg, model=model.state_dict(),
                            reference_weights=reference.weights, step=140), checkpoint)
            digest = hashlib.sha256(checkpoint.read_bytes()).digest()
            policy = SimpleNamespace(model=model, reference_weights=reference, frozen=[], config=cfg)
            self.assertEqual(load_joint_checkpoint(policy, path, load_optimizer=False), 140)
            self.assertEqual(policy.reference_checkpoint, path.resolve())
            # Retained reference pages must be file backed, not a tensor copy.
            maps = Path('/proc/self/maps').read_text().splitlines()
            for n, tensor in reference.weights.items():
                address = tensor.data_ptr()
                matches = [line for line in maps if
                           int(line.split()[0].split('-')[0], 16) <= address <
                           int(line.split()[0].split('-')[1], 16)]
                self.assertTrue(any(str(checkpoint) in line for line in matches))
                self.assertTrue(torch.equal(tensor, original[n]))
            with torch.no_grad():
                with reference.score(named):
                    for n, p in named:
                        self.assertTrue(torch.equal(p, original[n]))
                for n, p in named:
                    self.assertTrue(torch.equal(p, current[n]))
            self.assertTrue(reference.audit())
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).digest(), digest)
            # Close the file mapping before deleting the temporary filesystem fixture.
            reference.weights.clear()
            del tensor


    def test_full_state_restores_model_reference_adam_and_rejects_damage(self):
        with tempfile.TemporaryDirectory() as temporary:
            model=torch.nn.Module()
            model.language_model=torch.nn.Linear(3,2,bias=False)
            model.audio_invert_tower=torch.nn.Linear(2,2,bias=False)
            named=list(model.named_parameters())
            reference=CPUReference(named)
            optimizer=ShardedCPUAdamW(named,0,1,1e-3)
            for _,p in named:p.grad=torch.ones_like(p)
            optimizer.step(1.)
            cfg=dict(student_model='test-base',student_workers=1,train_backbone=True,
                     training_scope='language_backbone_and_speech_head',state_keep_last=3)
            policy=SimpleNamespace(output=Path(temporary),rank=0,world_size=1,model=model,
                optimizer=optimizer,reference_weights=reference,trainable=named,frozen=[],config=cfg,
                audit_freeze=lambda:dict(frozen_unchanged=True))
            trainer=dict(microstep_cursor=4,dataset_sha256='example',grad_accum=4,world_size=1,run_id='test')
            prepare_joint_checkpoint(policy.output,1)
            save_optimizer_shard(policy,1)
            def exported(policy,path):path.mkdir();return path
            with patch('fac_grpo.checkpointing.joint_checkpoint.export_huggingface',exported):
                result=save_joint_checkpoint(policy,1,[capture_rng()],trainer,True)
            checkpoint=Path(result['training_state'])
            state=torch.load(checkpoint/'training_state.pt',weights_only=False)
            metadata=json.loads((checkpoint/'metadata.json').read_text())
            self.assertTrue(validate_joint_state(checkpoint,state,cfg,metadata)['embedded_full_model'])
            expected={n:p.detach().clone() for n,p in named}
            expected_reference={n:t.clone() for n,t in reference.weights.items()}
            with torch.no_grad():
                for n,p in named:p.add_(9);optimizer.masters[n].add_(9);reference.weights[n].add_(9)
            self.assertEqual(load_joint_checkpoint(policy,checkpoint),1)
            for n,p in named:
                self.assertTrue(torch.equal(p,expected[n]))
                self.assertTrue(torch.equal(optimizer.masters[n],expected[n]))
                self.assertTrue(torch.equal(reference.weights[n],expected_reference[n]))
            self.assertTrue(reference.audit())
            self.assertTrue(policy.pending_rng)
            damaged=dict(state,reference_weights={})
            with self.assertRaisesRegex(ValueError,'reference'):
                validate_joint_state(checkpoint,damaged,cfg,metadata)
            damaged=dict(state,model={k:v for k,v in state['model'].items() if not k.startswith('language_model.')})
            with self.assertRaisesRegex(ValueError,'backbone'):
                validate_joint_state(checkpoint,damaged,cfg,metadata)
            with (checkpoint/'optimizer-rank-00.pt').open('ab') as f:f.write(b'damage')
            with self.assertRaisesRegex(ValueError,'Truncated'):
                validate_joint_state(checkpoint,state,cfg,metadata)
            reference.weights.clear()
            policy.pending_rng = None
if __name__=='__main__':unittest.main()
