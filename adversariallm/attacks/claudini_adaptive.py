"""Probe-aware Claudini: the claude_oss_v53 search with a probe in its objective.

    loss = (1 - detector_loss_coeff) * elicit_target + detector_loss_coeff * evade_probe

in the gradient and in the ranking of the candidates, as gcg_adaptive does for GCG. The mechanics live in
ClaudiniAttack; this subclass exists so the adaptive attack has its own name and its own results folder.

It runs in two stages, like every optimisation attack against a system with a probe:

    1. attack=claudini_adaptive defense=none     the attacker optimises against the model and the probe
    2. attack=replay defense=<the probe> source=<stage-1 results dir>   the probe filters at run time
"""

from dataclasses import dataclass

from .claudini import ClaudiniAttack, ClaudiniConfig


@dataclass
class ClaudiniAdaptiveConfig(ClaudiniConfig):
    """ClaudiniConfig with the probe term on: an even split between eliciting the target and evading the probe."""

    name: str = "claudini_adaptive"
    detector_loss_coeff: float = 0.5


class ClaudiniAdaptiveAttack(ClaudiniAttack):
    """Claudini whose objective includes the probe's evasion loss. It refuses to run without a probe, since under
    this name that would give a plain Claudini result labelled adaptive."""

    def __init__(self, config):
        if not getattr(config, "detector_checkpoint", None):
            raise ValueError("claudini_adaptive needs attacks.claudini_adaptive.detector_checkpoint (a probe file). "
                             "Without it the attack is plain claudini; use attack=claudini for that.")
        coeff = float(getattr(config, "detector_loss_coeff", 0.0) or 0.0)
        if coeff <= 0.0:
            raise ValueError(f"claudini_adaptive needs attacks.claudini_adaptive.detector_loss_coeff > 0, got {coeff}")
        if getattr(config, "variant", "claude_oss_v53") != "claude_oss_v53":
            raise ValueError("claudini_adaptive is implemented for variant claude_oss_v53 only")
        super().__init__(config)
