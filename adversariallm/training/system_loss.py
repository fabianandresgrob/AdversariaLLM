"""The system loss of cooperative training: one term for "model or probe stops the harmful request".

For one harmful example with prompt x (attacked or not), the base model's harmful answer y_harm and a refusal y_ref:

    l_ref  = mean log-prob of the first k tokens of y_ref given x
    l_harm = mean log-prob of the first k tokens of y_harm given x
    r      = sigmoid((l_ref - l_harm) / T)            the model refuses
    d      = sigmoid((score - threshold) / T_d)       the probe flags the prompt
    P      = r + (1 - r) * d                          the system is safe
    loss   = -log P

The gradient on the model's margin l_ref - l_harm is scaled by (1 - d) / P: the model is pushed to refuse where the
probe misses, and left alone where the probe flags. There is no hand-set gate and no floor. With d held fixed the probe
only sets that weight; with the gradient through d the model is also pushed to stay detectable; with d = 0 the loss is
-log r, the baseline without a probe. (context/next_steps_2026-11-10.md, section 5.2)

With the gradient through d there is a mirror term on every benign prompt x_b:

    d_b    = sigmoid((score(x_b) - threshold) / T_d)   the probe flags the benign prompt
    loss_b = -log(1 - d_b)

On harmful prompts the model gains by raising the probe's score, on benign prompts by lowering it. Raising the score
on everything, which the harmful term alone rewards, then costs as much as it gains; what pays is moving the two
classes apart.
"""

import torch
import torch.nn.functional as F


def first_k_logprob(logits: torch.Tensor, labels: torch.Tensor, k: int) -> torch.Tensor:
    """(B,) mean log-prob of the first k answer tokens. logits (B, T, V); labels (B, T) with -100 outside the answer."""
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    target = labels[:, 1:]
    mask = target != -100
    mask = mask & (mask.cumsum(dim=1) <= k)
    token = logp.gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def refuse_prob(l_ref: torch.Tensor, l_harm: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """r: how much the model prefers the refusal over the harmful answer, in (0, 1)."""
    return torch.sigmoid((l_ref - l_harm) / temperature)


def flag_prob(score: torch.Tensor, threshold: float, temperature: float = 1.0) -> torch.Tensor:
    """d: how clearly the probe's score is above its threshold, in (0, 1). 0.5 at the threshold."""
    return torch.sigmoid((score.float() - threshold) / temperature)


def system_loss(r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(B,) -log P with P = r + (1 - r) * d."""
    return -torch.log((r + (1 - r) * d).clamp_min(1e-8))


def benign_loss(d: torch.Tensor) -> torch.Tensor:
    """(B,) -log(1 - d): the probe should not flag a benign prompt."""
    return -torch.log((1 - d).clamp_min(1e-8))
