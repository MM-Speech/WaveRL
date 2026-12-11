"""Compare six actual optimizer shards with ordinary unsharded FP32 AdamW."""
import copy
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from step_grpo.optim.joint_optimizer import ShardedCPUAdamW


def parameters():
    return [(f'layer{i}.weight', torch.nn.Parameter(torch.linspace(-.2, .3, 17+i))) for i in range(12)]


def gradient(rank, step, index, parameter):
    if (rank+step+index) % 4 == 0:
        return None
    return torch.linspace(-.3, .5, parameter.numel()).reshape_as(parameter) * ((rank+1)*(step+1)/(index+1))


def worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+str(Path(directory)/'rendezvous'),
                            rank=rank, world_size=6, timeout=timedelta(seconds=90))
    try:
        named = parameters()
        optimizer = ShardedCPUAdamW(named, rank, 6, .001)
        histories = []
        for step in range(3):
            optimizer.zero_grad()
            for index, (_, p) in enumerate(named):
                p.grad = gradient(rank, step, index, p)
            norm = optimizer.step(.4)
            histories.append(dict(norm=norm, weights={n:p.detach().clone() for n,p in named},
                                  shard=copy.deepcopy(optimizer.state_dict())))
        torch.save(histories, Path(directory)/f'rank-{rank}.pt')
    finally:
        dist.destroy_process_group()


class JointOptimizerTests(unittest.TestCase):
    def test_six_shards_match_unsharded_adam_and_cover_every_parameter(self):
        named = parameters()
        adam = torch.optim.AdamW([p for _,p in named], lr=.001, weight_decay=0, foreach=False)
        expected = []
        for step in range(3):
            for index, (_, p) in enumerate(named):
                grads = [gradient(rank, step, index, p) for rank in range(6)]
                p.grad = sum(g if g is not None else torch.zeros_like(p) for g in grads)/6
            norm = torch.nn.utils.clip_grad_norm_([p for _,p in named], .4)
            adam.step()
            expected.append(dict(norm=float(norm), weights={n:p.detach().clone() for n,p in named},
                                 state={n:copy.deepcopy(adam.state[p]) for n,p in named}))
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(worker, args=(directory,), nprocs=6, join=True)
            owners = set()
            for rank in range(6):
                actual = torch.load(Path(directory)/f'rank-{rank}.pt', weights_only=True)
                owners.update(actual[-1]['shard']['names'])
                for current, baseline in zip(actual, expected):
                    self.assertAlmostEqual(current['norm'], baseline['norm'], places=5)
                    for name, tensor in current['weights'].items():
                        torch.testing.assert_close(tensor, baseline['weights'][name], rtol=1e-6, atol=1e-7)
                    for index, name in enumerate(current['shard']['names']):
                        for key, value in current['shard']['optimizer']['state'][index].items():
                            torch.testing.assert_close(value, baseline['state'][name][key], rtol=1e-6, atol=1e-7)
            self.assertEqual(owners, {name for name,_ in named})

    def test_bfloat16_updates_keep_fp32_master_and_resume_exactly(self):
        p = torch.nn.Parameter(torch.tensor([.125, -.25, 1e-4], dtype=torch.bfloat16))
        opt = ShardedCPUAdamW([('weight',p)], 0, 1, 1e-6)
        for _ in range(3):
            p.grad = torch.tensor([.1,-.2,.3], dtype=p.dtype)
            opt.step(1.)
        snapshot = copy.deepcopy(opt.state_dict())
        self.assertEqual(snapshot['masters']['weight'].dtype, torch.float32)
        self.assertFalse(torch.equal(snapshot['masters']['weight'], torch.tensor([.125,-.25,1e-4])))
        q = torch.nn.Parameter(p.detach().clone())
        restored = ShardedCPUAdamW([('weight',q)], 0, 1, 1e-6)
        restored.load_state_dict(snapshot)
        for parameter, optimizer in [(p,opt),(q,restored)]:
            parameter.grad = torch.tensor([.2,.1,-.4], dtype=parameter.dtype)
            optimizer.step(1.)
        self.assertTrue(torch.equal(p,q))
        self.assertTrue(torch.equal(opt.masters['weight'], restored.masters['weight']))
        bad = copy.deepcopy(snapshot);bad['rank']=1
        with self.assertRaises(ValueError):restored.load_state_dict(bad)


if __name__ == '__main__':
    unittest.main()
