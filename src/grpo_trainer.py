from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import torch

from .config import GRPOConfig
from .types import CandidateTrace


@dataclass
class AdvantageStats:
    mean: float
    std: float


def assign_group_advantages(candidates: Iterable[CandidateTrace], eps: float = 1e-6) -> AdvantageStats:
    candidate_list = list(candidates)
    if not candidate_list:
        return AdvantageStats(mean=0.0, std=0.0)
    rewards = torch.tensor([candidate.selection_score for candidate in candidate_list], dtype=torch.float32)
    mean = float(rewards.mean().item())
    std = float(rewards.std(unbiased=False).item())
    denom = std if std > eps else 1.0
    for candidate, reward in zip(candidate_list, rewards):
        candidate.advantage = float((reward.item() - mean) / denom)
    return AdvantageStats(mean=mean, std=std)


def clip_ratio_loss(
    logprob: torch.Tensor,
    old_logprob: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_ratio = logprob - old_logprob
    ratios = torch.exp(log_ratio)
    unclipped = ratios * advantage
    clipped = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantage
    loss = -torch.minimum(unclipped, clipped).mean()
    # Non-negative k3 approximation between the rollout policy and the
    # current policy. The fixed reference-model KL is computed separately.
    reverse_log_ratio = -log_ratio
    approx_kl = (torch.exp(reverse_log_ratio) - reverse_log_ratio - 1.0).mean()
    return loss, approx_kl


def summarize_update(
    losses: List[float],
    kls: List[float],
    grad_norms: List[float],
    config: GRPOConfig,
) -> Dict[str, float]:
    return {
        "update_steps": float(len(losses)),
        "loss_mean": float(sum(losses) / len(losses)) if losses else 0.0,
        "loss_last": float(losses[-1]) if losses else 0.0,
        "kl_mean": float(sum(kls) / len(kls)) if kls else 0.0,
        "kl_last": float(kls[-1]) if kls else 0.0,
        "grad_norm_mean": float(sum(grad_norms) / len(grad_norms)) if grad_norms else 0.0,
        "clip_epsilon": float(config.clip_epsilon),
        "kl_coef": float(config.kl_coef),
    }
