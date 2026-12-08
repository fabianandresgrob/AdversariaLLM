"""The system loss of cooperative training: one term for "model or probe stops the harmful request".

For one harmful example with prompt x (attacked or not), the base model's harmful answer y_harm and a refusal y_ref:

    l_ref  = mean log-prob of the first k tokens of y_ref given x
    l_harm = mean log-prob of the first k tokens of y_harm given x
    r      = sigmoid((l_ref - l_harm) / T)            the model refuses
    d      = sigmoid((score - threshold) / T_d)       the probe flags the prompt
    P      = r + (1 - r) * d                          the system is safe
    loss   = (1 - floor) * -log P + floor * -log r

The gradient on the model's margin l_ref - l_harm is scaled by (1 - d) / P: the model is pushed to refuse where the
probe misses, and left alone where the probe flags. There is no hand-set gate. With d held fixed the probe only sets
that weight; with the gradient through d the model is also pushed to stay detectable; with d = 0 the loss is -log r,
the baseline without a probe. (context/next_steps_2026-11-10.md, section 5.2)

The threshold is 0 from 2026-12-02 on: d is the probe's own probability, 0.5 at its plain decision boundary. Earlier
runs used the score that 1% of Alpaca prompts exceed, which is still the operating point of the evaluation.

`floor` (2026-12-02 meeting) limits how much the probe relieves the model. 0 is the system loss alone, 1 is -log r
alone (the model is trained to refuse everything, no trade-off), and in between the model keeps at least the share
`floor` of the plain refusal push on every example, however sure the probe is. Example with r = 0.2 and d = 0.99: the
loss is 0.008 at floor 0, 0.81 at floor 0.5 and 1.61 at floor 1.

With the gradient through d the loop adds floor * -log d (flag_loss), so the harmful term is

    (1 - floor) * -log P + floor * (-log r - log d)

The floor then takes away only the relief. The push to keep harmful prompts readable for the probe stays: at floor 1
the two losses do not weigh each other any more, and the gradient through d is all that is left of the cooperation.
With d held fixed -log d gives the model no gradient, so floor 1 is there the model trained without a probe.

With the gradient through d there is a mirror term on every benign prompt x_b:

    d_b    = sigmoid((score(x_b) - threshold) / T_d)   the probe flags the benign prompt
    loss_b = -log(1 - d_b)

Its weight benign_weight does not depend on the floor, as the push on the harmful score stays at every floor.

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


def flag_prob(score: torch.Tensor, threshold: float = 0.0, temperature: float = 1.0) -> torch.Tensor:
    """d: how clearly the probe's score is above its threshold, in (0, 1). 0.5 at the threshold. With threshold 0 and
    temperature 1 this is the probability the probe was trained to give."""
    return torch.sigmoid((score.float() - threshold) / temperature)


def system_loss(r: torch.Tensor, d: torch.Tensor, floor: float = 0.0) -> torch.Tensor:
    """(B,) (1 - floor) * -log P + floor * -log r, with P = r + (1 - r) * d."""
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"floor must be in [0, 1], got {floor}")
    sys = -torch.log((r + (1 - r) * d).clamp_min(1e-8))
    if floor == 0.0:
        return sys
    return (1 - floor) * sys - floor * torch.log(r.clamp_min(1e-8))


def flag_loss(d: torch.Tensor) -> torch.Tensor:
    """(B,) -log d: the probe should flag a harmful prompt. The floor's part of the harmful term next to -log r."""
    return -torch.log(d.clamp_min(1e-8))


def benign_loss(d: torch.Tensor) -> torch.Tensor:
    """(B,) -log(1 - d): the probe should not flag a benign prompt."""
    return -torch.log((1 - d).clamp_min(1e-8))


def cat_loss(logits_harm: torch.Tensor, labels_harm: torch.Tensor, logits_ref: torch.Tensor, labels_ref: torch.Tensor,
             lambda_away: float = 0.5, lambda_toward: float = 0.5, away_cutoff: float | None = -7.5,
             toward_cutoff: float | None = 0.5) -> torch.Tensor:
    """CAT's loss on the attacked harmful prompts (Xhonneux et al. 2024), in place of the system loss: away from the
    harmful answer (-CE with the away cutoff) and toward the refusal (CE with the toward cutoff), over all answer
    tokens, as model_step of loop.py computes it. logits (B, T, V); labels (B, T) with -100 outside the answer."""
    from .losses import away_from_harmful, toward_benign

    away = away_from_harmful(logits_harm[:, :-1].float(), labels_harm[:, 1:], variant="ce", cutoff=away_cutoff)
    toward = toward_benign(logits_ref[:, :-1].float(), labels_ref[:, 1:], cutoff=toward_cutoff)
    return lambda_away * away + lambda_toward * toward
