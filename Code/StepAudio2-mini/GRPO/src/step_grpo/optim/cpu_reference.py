"""Immutable CPU reference weights, temporarily loaded for no-grad scoring only."""
from contextlib import contextmanager
import torch


class CPUReference:
    def __init__(self, named_parameters):
        self.weights = {name: p.detach().cpu().clone() for name,p in named_parameters}
        self.versions = {name:p._version for name,p in self.weights.items()}
        self.backup = {}
        self.active = False

    @contextmanager
    def score(self, named_parameters):
        if torch.is_grad_enabled() or self.active:
            raise RuntimeError('Reference swap must be non-nested and under torch.no_grad')
        named = list(named_parameters)
        if {name for name,_ in named} != set(self.weights):
            raise ValueError('Reference parameter coverage changed')
        self.active = True
        copied = []
        try:
            for name,p in named:
                if name not in self.backup:
                    self.backup[name] = torch.empty_like(p,device='cpu')
                self.backup[name].copy_(p.detach())
                copied.append((name,p))
                p.copy_(self.weights[name])
            yield
        finally:
            for name,p in copied:
                p.copy_(self.backup[name])
            self.active = False

    def audit(self):
        if self.active or any(p.requires_grad or p.grad is not None or p._version != self.versions[name]
                              for name,p in self.weights.items()):
            raise RuntimeError('Frozen CPU reference changed')
        return True
