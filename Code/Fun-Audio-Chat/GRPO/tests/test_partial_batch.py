"""Real six-rank CPU collectives for complete, mixed, and idle-rank tail batches."""
import copy
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from fac_grpo.training.schedule import epoch_plan, microbatch_indices, step_microbatches, step_prompt_count
from fac_grpo.policy.student import SpeechPolicy
from fac_grpo.checkpointing.resume import validate_resume_config


def make_policy(distributed=False, world_size=1):
    p = SpeechPolicy.__new__(SpeechPolicy)
    p.head = nn.Module()
    # Use float64 for the mathematical oracle: zero-mean advantages can nearly
    # cancel the bias gradient, whose float32 summation order Adam amplifies.
    # Production parameters remain float32, unchanged by this test.
    p.head.lm_head = nn.Linear(1, 1, dtype=torch.float64)
    p.head.lm_head.weight.data.fill_(.2)
    p.head.lm_head.bias.data.fill_(.05)
    p.reference = copy.deepcopy(p.head).requires_grad_(False)
    p.reference.lm_head.weight.data.fill_(.19)
    p.optimizer = torch.optim.AdamW(p.head.parameters(), lr=.003, weight_decay=0.)
    p.config = dict(clip_epsilon=.2, kl_beta=.01, max_grad_norm=1.)
    p.distributed, p.world_size = distributed, world_size
    p.audit_freeze = lambda: None
    p.logprobs = lambda c, h=None: (h or p.head).lm_head(c['feature']).flatten()
    p.candidates = []
    return p


def candidates(policy, index):
    result = []
    for j in range(4):
        value = (index + 1) * (.1 + .03 * j)
        c = {'feature': torch.tensor([[value], [value * 1.2]], dtype=torch.float64)}
        c['old_logp'] = policy.logprobs(c).detach().clone()
        result.append(c)
    return result


def snapshots(policy, stats):
    return {'parameters': {k: v.detach().clone() for k, v in policy.head.state_dict().items()},
            'optimizer': copy.deepcopy(policy.optimizer.state_dict()), 'grad_norm': stats['grad_norm']}


def rank_worker(rank, world_size, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=world_size,
                            init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        policy = make_policy(True, world_size)
        history = []
        for row_count in [24, 9, 3]:
            microsteps, _ = epoch_plan(row_count, world_size, 4)
            for micro in range(microsteps):
                indices = microbatch_indices(row_count, world_size, micro)
                advantages = None
                if rank < len(indices):
                    policy.candidates = candidates(policy, indices[rank])
                    advantages = [1., -1., .5, -.5]
                # For inactive ranks, deliberately leave stale candidates from
                # an earlier step: None must skip them entirely.
                with patch('torch.cuda.max_memory_allocated', return_value=0):
                    stats = policy.update(advantages, microsteps, micro == 0, micro == microsteps - 1,
                                          prompt_weight=world_size / row_count)
            history.append(snapshots(policy, stats))
        torch.save(history, Path(directory) / f'rank-{rank}.pt')
    finally:
        dist.destroy_process_group()


class PartialBatchTests(unittest.TestCase):
    def test_actual_dataset_is_covered_once_with_six_students(self):
        microsteps, steps = epoch_plan(20523, 6, 4)
        self.assertEqual((microsteps, steps), (3421, 856))
        seen = [i for step in range(1, steps + 1)
                for micro in step_microbatches(step, microsteps, 4)
                for i in microbatch_indices(20523, 6, micro)]
        self.assertEqual(seen, list(range(20523)))
        tail = step_microbatches(steps, microsteps, 4)
        self.assertEqual(step_prompt_count(20523, 6, tail), 3)
        self.assertEqual(min(microsteps * 6, 20523), 20523)

    def test_six_rank_updates_match_real_prompt_mean_and_adam_states(self):
        reference = make_policy()
        expected = []
        for row_count in [24, 9, 3]:
            reference.candidates = [c for i in range(row_count) for c in candidates(reference, i)]
            with patch('torch.cuda.max_memory_allocated', return_value=0):
                stats = reference.update([1., -1., .5, -.5] * row_count)
            expected.append(snapshots(reference, stats))
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(rank_worker, args=(6, 'file://' + str(Path(directory) / 'rendezvous'), directory),
                     nprocs=6, join=True)
            rank_zero = torch.load(Path(directory) / 'rank-0.pt', weights_only=True)
            for rank in range(6):
                actual = torch.load(Path(directory) / f'rank-{rank}.pt', weights_only=True)
                for a, b, zero in zip(actual, expected, rank_zero):
                    for key in b['parameters']:
                        torch.testing.assert_close(a['parameters'][key], b['parameters'][key], rtol=1e-8, atol=1e-10)
                        torch.testing.assert_close(a['parameters'][key], zero['parameters'][key], rtol=0, atol=0)
                    self.assertAlmostEqual(a['grad_norm'], b['grad_norm'], places=10)
                    for index, state in b['optimizer']['state'].items():
                        for key, value in state.items():
                            torch.testing.assert_close(a['optimizer']['state'][index][key], value, rtol=1e-8, atol=1e-10)

    def test_resume_rejects_changed_tail_normalization(self):
        with self.assertRaises(ValueError):
            validate_resume_config({'batch_normalization_version': 'global_prompt_mean_v1'}, {})


if __name__ == '__main__':
    unittest.main()
