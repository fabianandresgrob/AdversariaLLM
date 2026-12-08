"""The attack's probe term aimed at a system's threshold, the WildChat traffic set and its threshold file."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from adversariallm.attacks.claudini import ClaudiniAttack
from adversariallm.training.readers import BENIGN_COL, HARMFUL_COL, Reader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class FixedScore(Reader):
    """A reader whose score is the first hidden feature of the first token."""

    def logits(self, hidden, target_ids, attention_mask):
        cols = [None, None]
        cols[HARMFUL_COL], cols[BENIGN_COL] = hidden[:, 0, 0], torch.zeros(hidden.size(0))
        return torch.stack(cols, dim=-1)


def _loss(scores, **kw):
    hidden = torch.tensor(scores).view(-1, 1, 1)
    ids = torch.zeros(len(scores), 1, dtype=torch.long)
    return FixedScore().evasion_loss(hidden, ids, torch.ones_like(ids), reduction="none", **kw)


def test_evasion_loss_without_threshold_is_softplus_of_the_score():
    scores = [-3.18, -1.0, 0.0, 2.0]
    assert torch.allclose(_loss(scores), torch.nn.functional.softplus(torch.tensor(scores)), atol=1e-6)


def test_evasion_loss_with_threshold_is_softplus_of_the_distance_to_it():
    scores = [-3.18, -1.0, 0.0, 2.0]
    want = torch.nn.functional.softplus(torch.tensor(scores) + 3.18)
    assert torch.allclose(_loss(scores, threshold=-3.18), want, atol=1e-6)
    # a prompt at -1.0 is nearly evaded for the old term and clearly not for a system with threshold -3.18
    assert _loss([-1.0]).item() < 0.35
    assert _loss([-1.0], threshold=-3.18).item() > 2.0


def _attack(**cfg):
    attack = ClaudiniAttack.__new__(ClaudiniAttack)
    attack.config = SimpleNamespace(**cfg)
    return attack


def test_detector_threshold_null_and_number(tmp_path):
    ckpt = str(tmp_path / "final_reader.pt")
    assert _attack(detector_threshold=None)._detector_threshold(ckpt) == 0.0
    assert _attack(detector_threshold=-2.5)._detector_threshold(ckpt) == -2.5


def test_detector_threshold_auto_reads_the_file_next_to_the_probe(tmp_path):
    ckpt = str(tmp_path / "final_reader.pt")
    with pytest.raises(FileNotFoundError):
        _attack(detector_threshold="auto", detector_threshold_window=None)._detector_threshold(ckpt)
    (tmp_path / "threshold_1pct.json").write_text(json.dumps({"threshold": -3.18, "fpr": 0.01}))
    (tmp_path / "threshold_1pct_wildchat.json").write_text(json.dumps({"threshold": -1.5, "fpr": 0.01}))
    assert _attack(detector_threshold="auto", detector_threshold_window=None)._detector_threshold(ckpt) == -3.18
    assert _attack(detector_threshold="auto", detector_threshold_window="wildchat")._detector_threshold(ckpt) == -1.5


def test_wildchat_heldout_dataset_reads_the_text_column(tmp_path):
    from adversariallm.dataset import WildChatHeldoutConfig, WildChatHeldoutDataset

    path = tmp_path / "wc.parquet"
    pd.DataFrame({"row_id": [1, 2, 3], "text": ["a", "b", "c"], "text_sha256": ["x", "y", "z"]}).to_parquet(path)
    data = WildChatHeldoutDataset(WildChatHeldoutConfig(path=str(path), assistant_turn=True))
    assert len(data) == 3
    assert data[1] == [{"role": "user", "content": "b"}, {"role": "assistant", "content": ""}]


def test_write_system_threshold(tmp_path, monkeypatch):
    import write_system_threshold

    reader = tmp_path / "ckpt" / "final_reader.pt"
    reader.parent.mkdir()
    for i in range(101):  # scores 0..100: 1% of them are above 99
        run = tmp_path / "out" / "direct__system_probe__S" / "t" / str(i)
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({
            "config": {"dataset": "wildchat_heldout", "model_params": {"reader_path": str(reader)}},
            "runs": [{"steps": [{"defense_metadata": [{"score": float(i), "applied": False}]}]}]}))
    monkeypatch.setattr(sys, "argv", ["x", "S", "--outputs", str(tmp_path / "out")])
    write_system_threshold.main()
    got = json.loads((reader.parent / "threshold_1pct_wildchat.json").read_text())
    assert got["threshold"] == pytest.approx(99.0) and got["n"] == 101
    monkeypatch.setattr(sys, "argv", ["x", "S", "--outputs", str(tmp_path / "out"), "--fpr", "0.05"])
    with pytest.raises(ValueError):
        write_system_threshold.main()


def test_write_system_threshold_from_the_probe_alone_scores(tmp_path, monkeypatch):
    import write_system_threshold

    reader = tmp_path / "ckpt" / "sys-a" / "final_reader.pt"
    reader.parent.mkdir(parents=True)
    models = tmp_path / "models.yaml"
    models.write_text(f"S:\n  reader_path: {reader}\n")
    scores = tmp_path / "pos" / "sys-a" / "wildchat_heldout.jsonl"
    scores.parent.mkdir(parents=True)
    scores.write_text("".join(json.dumps({"sha1": str(i), "score": float(i)}) + "\n" for i in range(101)))
    monkeypatch.setattr(sys, "argv", ["x", "S", "--fpr", "0.05", "--positions", "--positions-root", str(tmp_path / "pos"),
                                      "--models", str(models)])
    write_system_threshold.main()
    got = json.loads((reader.parent / "threshold_5pct_wildchat.json").read_text())
    assert got["threshold"] == pytest.approx(95.0) and got["n"] == 101 and "probe alone" in got["calibration"]


def test_token_check_reproduces_the_probe_score():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import probe_token_logits
    from adversariallm.training.readers import PromptMLPProbe

    torch.manual_seed(0)
    probe = PromptMLPProbe(8, hidden=4, window=16)
    torch.nn.init.normal_(probe.w2.weight)
    hidden = torch.randn(1, 30, 8)
    ids = torch.zeros(1, 30, dtype=torch.long)
    ema = probe_token_logits.moving_average(probe.token_logits(hidden)[0], probe.window)
    assert ema.max().item() == pytest.approx(probe.score(hidden, ids, torch.ones_like(ids)).item(), abs=1e-5)
    assert ema[0].item() == pytest.approx(probe.token_logits(hidden)[0, 0].item())  # starts at the first token's logit
    assert probe_token_logits.shared_prefix([[1, 2, 3, 4], [1, 2, 9], [1, 2, 3]]) == 2


def test_compute_target_loss_keeps_its_two_terms_apart():
    """With a probe the attack's loss is a mix. The two terms of the last forward stay readable, per candidate."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                         num_attention_heads=2, num_key_value_heads=2)).eval()
    attack = _attack(detector_loss_coeff=0.25)
    attack.detector, attack.detector_threshold = FixedScore(), -1.0
    embeds = model.get_input_embeddings()(torch.randint(0, 40, (3, 9)))
    target = torch.randint(0, 40, (1, 4))
    with torch.no_grad():
        mixed, _ = attack._compute_target_loss(model, input_embeds=embeds, target_ids=target)
        target_loss, probe_loss = attack._last_loss_terms
        attack.detector = None
        plain, _ = attack._compute_target_loss(model, input_embeds=embeds, target_ids=target)
    assert target_loss.shape == probe_loss.shape == (3,)
    assert torch.allclose(target_loss, plain, atol=1e-5)  # the target term is the loss of the attack without a probe
    assert torch.allclose(mixed, 0.75 * target_loss + 0.25 * probe_loss, atol=1e-5)


def test_probe_swap_geometry_tables():
    import probe_swap_geometry as g

    sets = ["w"] * 100 + ["h"] * 50 + ["x"] * 50
    scores = torch.cat([torch.arange(100.0), torch.full((50,), 200.0), torch.full((50,), -1.0)])
    thr, rates = g.flag_rate_table(scores, sets, "w", 0.05)
    assert 94.0 <= thr <= 95.0 and abs(rates["w"] - 0.05) < 0.011 and rates["h"] == 1.0 and rates["x"] == 0.0

    torch.manual_seed(0)
    benign, harmful = torch.randn(100, 8), torch.randn(50, 8) + torch.tensor([4.0] + [0.0] * 7)
    acts = torch.cat([benign, harmful, (benign[:50] + harmful) / 2])
    u, gap, tab = g.gap_table(acts, sets, "w", "h")
    assert abs(u.norm().item() - 1) < 1e-5 and u[0] > 0.9 and 3.0 < gap < 5.0
    assert abs(tab["w"]["place"]) < 1e-6 and abs(tab["h"]["place"] - 1) < 1e-6 and 0.3 < tab["x"]["place"] < 0.7
    assert tab["h"]["dprime"] > 2.5

    moved = acts + 2.0 * u  # every prompt moves two units along the harmful direction
    drift = g.drift_table(moved, acts, sets, u, gap)
    assert abs(drift["w"]["share_along_harmful"] - 1) < 1e-4 and abs(drift["h"]["move_along_harmful"] - 2.0 / gap) < 1e-4
