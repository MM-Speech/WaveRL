"""Replicated GPU weights with rank-sharded FP32 CPU AdamW master states.

Every parameter's accumulated gradient is reduced to one stable owner. Owners
perform the same globally normalized/clipped AdamW update, then broadcast the
updated GPU weights. No GPU optimizer states or low-precision master updates.
"""
import hashlib
import json
import math

import torch
import torch.distributed as dist


def ownership(named_parameters, world_size):
    loads = [0] * world_size
    owners = {}
    for name, parameter in sorted(named_parameters, key=lambda item: (-item[1].numel(), item[0])):
        owner = min(range(world_size), key=lambda rank: (loads[rank], rank))
        owners[name] = owner
        loads[owner] += parameter.numel()
    return owners, loads


class ShardedCPUAdamW:
    def __init__(self, named_parameters, rank, world_size, learning_rate):
        self.named = list(named_parameters)
        self.rank, self.world_size = rank, world_size
        self.owners, self.loads = ownership(self.named, world_size)
        self.owned = [(name, p) for name, p in self.named if self.owners[name] == rank]
        self.masters = {name: torch.nn.Parameter(p.detach().to(device='cpu', dtype=torch.float32).clone())
                        for name, p in self.owned}
        if not self.masters:
            raise ValueError('Every optimizer rank must own at least one parameter')
        self.adam = torch.optim.AdamW(list(self.masters.values()), lr=learning_rate, weight_decay=0.0, foreach=False)
        self.param_groups = self.adam.param_groups
        self.layout_hash = hashlib.sha256(json.dumps(
            [(name, list(p.shape), self.owners[name]) for name, p in self.named]).encode()).hexdigest()

    @property
    def state(self):
        return self.adam.state

    def zero_grad(self, set_to_none=True):
        if not set_to_none:
            raise ValueError('Joint optimizer uses set_to_none=True')
        for _, p in self.named:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    def step(self, max_grad_norm):
        if self.world_size > 1 and (not dist.is_initialized() or dist.get_world_size() != self.world_size):
            raise RuntimeError('Optimizer shard layout differs from the active process group')
        device = self.named[0][1].device
        norm2 = torch.zeros((), device=device, dtype=torch.float32)
        # Do not create FP32 copies of full large gradients on the GPU.
        for name, p in self.named:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            owner = self.owners[name]
            if self.world_size > 1:
                dist.reduce(p.grad, dst=owner)
            if owner == self.rank:
                p.grad.div_(self.world_size)
                flat = p.grad.detach().reshape(-1)
                for chunk in flat.split(1_048_576):
                    norm2 += chunk.float().square().sum()
        if self.world_size > 1:
            dist.all_reduce(norm2)
        norm = norm2.sqrt().item()
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite joint-model gradient norm')
        coefficient = min(1.0, max_grad_norm / (norm + 1e-6))
        for name, p in self.owned:
            gradient = p.grad.detach().to(device='cpu', dtype=torch.float32)
            gradient.mul_(coefficient)
            self.masters[name].grad = gradient
        # Free device gradients before broadcast; CPU gradient storage is bounded
        # by one rank's shard, not a full copy of all model gradients per rank.
        for _, p in self.named:
            p.grad = None
        self.adam.step()
        with torch.no_grad():
            for name, p in self.named:
                if self.owners[name] == self.rank:
                    p.copy_(self.masters[name])
                if self.world_size > 1:
                    dist.broadcast(p, src=self.owners[name])
        self.adam.zero_grad(set_to_none=True)
        return norm

    def state_dict(self):
        return dict(version=1, rank=self.rank, world_size=self.world_size,
                    layout_hash=self.layout_hash, names=list(self.masters),
                    masters={name: p.detach() for name, p in self.masters.items()},
                    optimizer=self.adam.state_dict())

    def load_state_dict(self, state):
        for key, expected in [('version', 1), ('rank', self.rank), ('world_size', self.world_size),
                              ('layout_hash', self.layout_hash), ('names', list(self.masters))]:
            if state.get(key) != expected:
                raise ValueError(f'Joint optimizer resume changed {key}')
        with torch.no_grad():
            for name, master in self.masters.items():
                saved = state['masters'][name]
                if saved.shape != master.shape or saved.dtype != torch.float32 or not torch.isfinite(saved).all():
                    raise ValueError(f'Invalid FP32 master parameter: {name}')
                master.copy_(saved)
        self.adam.load_state_dict(state['optimizer'])
        # The saved BF16/FP32 model and master weights must agree exactly.
        for name, p in self.owned:
            if not torch.equal(p.detach().cpu(), self.masters[name].detach().to(dtype=p.dtype)):
                raise ValueError(f'Model/master checkpoint mismatch: {name}')
