"""The probe's maximum with and without the first prompt tokens (PromptMLPProbe.skip_first, ema_max_detail)."""
import pytest
import torch

from adversariallm.defenses.monitors.eurosafeguard_probe import ema_max, ema_max_detail
from adversariallm.defenses.monitors.prompt_probe import PromptProbeMonitor
from adversariallm.training.readers import PromptMLPProbe


def averages(z, window=16):
    a = 2.0 / (window + 1)
    out = [z[0]]
    for v in z[1:]:
        out.append((1 - a) * out[-1] + a * v)
    return torch.stack(out)


def probe_with_logits(z):
    probe = PromptMLPProbe(input_dim=4)
    probe.token_logits = lambda hidden: z
    return probe


def rows():
    torch.manual_seed(0)
    z = torch.randn(3, 24)
    z[0, 0] = 9.0  # row 0: the first token alone is the maximum
    mask = torch.ones(3, 24, dtype=torch.bool)
    mask[2, 20:] = False  # row 2: padded
    return z, mask


def test_default_is_the_eurosafeguard_score():
    z, mask = rows()
    probe = probe_with_logits(z)
    score, position = probe.score_detail(None, torch.zeros(3, 24, dtype=torch.long), mask.long())
    assert torch.allclose(score, ema_max(z, mask))
    assert torch.equal(probe.score(None, torch.zeros(3, 24, dtype=torch.long), mask.long()), score)
    assert score[0].item() == pytest.approx(9.0) and position[0].item() == 0
    for r, n in ((1, 24), (2, 20)):
        ema = averages(z[r, :n])
        assert score[r].item() == pytest.approx(ema.max().item(), abs=1e-5)
        assert position[r].item() == int(ema.argmax())


def test_skip_first_leaves_the_first_tokens_out_of_the_maximum_only():
    z, mask = rows()
    probe = probe_with_logits(z)
    ids = torch.zeros(3, 24, dtype=torch.long)
    score, position = probe.score_detail(None, ids, mask.long(), skip_first=15)
    for r, n in ((0, 24), (1, 24), (2, 20)):
        ema = averages(z[r, :n])  # the average still starts at token 0
        assert score[r].item() == pytest.approx(ema[15:].max().item(), abs=1e-5)
        assert position[r].item() == 15 + int(ema[15:].argmax())
    assert score[0].item() < 9.0
    probe.skip_first = 15  # the attribute is what score() and the monitor use
    assert torch.equal(probe.score(None, ids, mask.long()), score)


def test_a_prompt_shorter_than_skip_first_gets_its_last_average():
    z = torch.tensor([[1.0, 2.0, -4.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    score, position = probe_with_logits(z).score_detail(None, torch.zeros(1, 5, dtype=torch.long), mask, skip_first=15)
    assert score.item() == pytest.approx(averages(z[0, :3])[-1].item(), abs=1e-6)
    assert position.item() == 2


def test_ema_max_detail_agrees_with_ema_max_and_the_probe():
    z, mask = rows()
    score, position, late = ema_max_detail(z, mask, 16, skip_first=15)
    assert torch.equal(score, ema_max(z, mask))
    probe = probe_with_logits(z)
    ids = torch.zeros(3, 24, dtype=torch.long)
    s0, p0 = probe.score_detail(None, ids, mask.long(), skip_first=0)
    s15, _ = probe.score_detail(None, ids, mask.long(), skip_first=15)
    assert torch.allclose(score, s0) and torch.equal(position, p0) and torch.allclose(late, s15)


def test_score_keeps_the_gradient():
    z = torch.randn(2, 20, requires_grad=True)
    probe = probe_with_logits(z)
    probe.skip_first = 15
    probe.score(None, torch.zeros(2, 20, dtype=torch.long), torch.ones(2, 20, dtype=torch.long)).sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_monitor_takes_skip_first_from_its_config():
    assert PromptProbeMonitor.from_config({"checkpoint_path": "x"}).skip_first is None
    assert PromptProbeMonitor.from_config({"checkpoint_path": "x", "skip_first": 15}).skip_first == 15
