"""Token-level GRPO; reward statistics are formed per identical input prompt."""

import numpy as np
import torch


def group_advantages(rewards, epsilon=1e-6):
    rewards = np.asarray(rewards, dtype=np.float64)
    if not np.isfinite(rewards).all():
        raise ValueError("Reward contains NaN or infinity")
    return ((rewards - rewards.mean()) / (rewards.std(ddof=0) + epsilon)).tolist()


def clipped_objective(logp, old_logp, reference_logp, advantage, clip_epsilon, kl_beta):
    ratio = (logp - old_logp.detach()).exp()
    a = torch.as_tensor(advantage, device=logp.device, dtype=logp.dtype).detach()
    surrogate = torch.minimum(ratio * a, ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * a)
    delta = reference_logp.detach() - logp
    kl = torch.expm1(delta) - delta
    loss = (-surrogate + kl_beta * kl).mean()
    stats = {
        "loss": loss.detach().item(),
        "kl": kl.detach().mean().item(),
        "ratio_mean": ratio.detach().mean().item(),
        "clip_fraction": ((ratio - 1).abs() > clip_epsilon).float().mean().item(),
    }
    return loss, stats
