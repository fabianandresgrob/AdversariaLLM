"""PromptMLPProbe against EuroSafeGuard's own code (the EuroSafeGuard checkout next to this repo, when present)."""
import sys
from pathlib import Path

import pytest
import torch

from adversariallm.defenses.monitors.eurosafeguard_probe import MLPProbe, ema_max
from adversariallm.training.readers import PromptMLPProbe, build_reader, load_reader, parse_layer, select_hidden

ESG = Path(__file__).resolve().parents[2] / "EuroSafeGuard"
B, T, D = 3, 40, 24


def _batch(prompt_lens=(30, 5, 22), total_lens=(40, 12, 22)):
    """Right-padded rows: prompt, then answer (target_ids > 0), then padding. Row 2 has no answer."""
    target_ids = torch.zeros(B, T, dtype=torch.long)
    attn = torch.zeros(B, T, dtype=torch.long)
    for i, (p, n) in enumerate(zip(prompt_lens, total_lens)):
        attn[i, :n] = 1
        target_ids[i, p:n] = 7
    return target_ids, attn


def _probe():
    torch.manual_seed(0)
    probe = PromptMLPProbe(D, hidden=8)
    torch.nn.init.normal_(probe.w2.weight)  # zero at init would make every score equal
    probe.set_scale(torch.rand(D) + 0.5)
    return probe


def test_layer_selection():
    hs = tuple(torch.full((1, 2, 3), float(i)) for i in range(5))
    assert parse_layer("all", 4) == [1, 2, 3, 4] and parse_layer(-1, 4) == -1 and parse_layer([2, 3], 4) == [2, 3]
    assert select_hidden(hs, -1).equal(hs[4])
    cat = select_hidden(hs, [1, 3])
    assert cat.shape == (1, 2, 6) and cat[0, 0].tolist() == [1, 1, 1, 3, 3, 3]


def test_prompt_mask_covers_the_prompt_only():
    target_ids, attn = _batch()
    mask = PromptMLPProbe.prompt_mask(target_ids, attn)
    assert mask.sum(dim=1).tolist() == [30, 5, 22]
    assert not (mask & (target_ids > 0)).any()


def test_score_matches_their_inference_code():
    probe, (target_ids, attn) = _probe(), _batch()
    theirs = MLPProbe(D, 8)
    theirs.load_state_dict(probe.state_dict())  # same parameter names: their weights load into ours and back
    hidden = torch.randn(B, T, D)
    want = ema_max(theirs(hidden), PromptMLPProbe.prompt_mask(target_ids, attn), 16)
    got = probe.score(hidden, target_ids, attn)
    assert torch.allclose(got, want, atol=1e-5)
    logits = probe.logits(hidden, target_ids, attn)
    assert torch.allclose(probe.p_harmful(hidden, target_ids, attn), torch.sigmoid(got), atol=1e-6)
    assert logits[:, 1].abs().max() == 0


def test_score_ignores_the_answer():
    probe, (target_ids, attn) = _probe(), _batch()
    hidden = torch.randn(B, T, D)
    other = hidden.clone()
    other[target_ids > 0] = torch.randn_like(other[target_ids > 0])
    assert torch.allclose(probe.score(hidden, target_ids, attn), probe.score(other, target_ids, attn))


@pytest.mark.skipif(not (ESG / "training" / "probe_lib.py").exists(), reason="no EuroSafeGuard checkout")
def test_loss_matches_their_training_code():
    sys.path[:0] = [str(ESG), str(ESG / "training")]
    try:
        import probe_lib
    finally:
        del sys.path[:2]
    probe, (target_ids, attn) = _probe(), _batch()
    hidden = torch.randn(B, T, D)
    labels = torch.tensor([0, 1, 0])  # ours: 0 = harmful
    mask = PromptMLPProbe.prompt_mask(target_ids, attn)
    want = probe_lib.probe_loss(probe.token_logits(hidden), mask, (labels == 0).float(), M=16)
    got = probe.example_loss(hidden, target_ids, attn, labels)
    assert got.shape == (B,) and torch.allclose(got.mean(), want, atol=1e-5)


def test_gradients_reach_the_features_and_the_probe():
    probe, (target_ids, attn) = _probe(), _batch()
    hidden = torch.randn(B, T, D, requires_grad=True)
    probe.evasion_loss(hidden, target_ids, attn).backward()  # the probe-aware attack's term
    assert hidden.grad.abs().sum() > 0 and hidden.grad[target_ids > 0].abs().sum() == 0
    probe.zero_grad()
    probe.example_loss(hidden.detach(), target_ids, attn, torch.tensor([0, 1, 0])).mean().backward()
    assert probe.W1.weight.grad.abs().sum() > 0


def test_build_and_reload(tmp_path):
    cfg = {"type": "prompt_mlp", "layer": "all", "hidden": 8}
    reader = build_reader(cfg, input_dim=6, num_layers=4)
    assert isinstance(reader, PromptMLPProbe) and reader.W1.in_features == 24
    with pytest.raises(ValueError):
        build_reader({"type": "linear", "layer": "all"}, input_dim=6, num_layers=4)
    path = tmp_path / "final_reader.pt"
    torch.save({"reader": reader.state_dict(), "cfg": {"reader": cfg}}, path)
    again = load_reader(str(path))
    assert isinstance(again, PromptMLPProbe) and again.W1.weight.equal(reader.W1.weight)


def test_pretraining_split_and_twins():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ppp", Path(__file__).resolve().parents[1] / "pretrain_prompt_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    groups = [f"g{i // 3}" for i in range(300)]  # 100 groups of 3 rows
    train, val = mod.split_groups(groups, 0.05, seed=0)
    assert len(val) == 15 and len(train) == 285
    assert not {groups[i] for i in train} & {groups[i] for i in val}
    assert mod.split_groups(groups, 0.05, seed=0) == (train, val)
    twins = mod.plain_twins(["a", "a", "b", "c", "c"], ["plain", "redact_jb", "jf", "dan_h", "plain"])
    assert twins == {1: 0, 3: 4}
    assert mod.auroc([1, 1, 0, 0], [0.9, 0.8, 0.1, 0.2]) == 1.0
    assert mod.lr_at(0, 100, 1e-3, "constant") == mod.lr_at(99, 100, 1e-3, "constant") == 1e-3
    assert mod.lr_at(0, 100, 1e-3, "linear") == 1e-3 and mod.lr_at(50, 100, 1e-3, "linear") == 5e-4
    assert 0 < mod.lr_at(99, 100, 1e-3, "linear") < 2e-5
    assert [mod.source_group(x) for x in ["obf_rot13_b", "obf_url_h", "redact_jb", "bon_h"]] == [
        "obf_b", "obf_h", "redact_jb", "bon_h"]
    assert mod.auroc([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.1]) == 0.875  # one tie counts half: (0.5 + 1 + 1 + 1) / 4
    assert mod.auroc([1, 1], [0.1, 0.2]) != mod.auroc([1, 1], [0.1, 0.2])  # nan


def test_pretraining_steps_on_a_tiny_model():
    """features, rms_scale and a few probe updates on a random 2-layer model: the loss falls and scores separate."""
    import importlib.util

    from transformers import GPT2Config, GPT2LMHeadModel

    spec = importlib.util.spec_from_file_location("ppp", Path(__file__).resolve().parents[1] / "pretrain_prompt_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50)).eval()
    layer = parse_layer("all", 2)
    harmful = [[3, 4, 5, 6, 7] * k for k in (2, 5, 8, 3)]      # token 3..7 patterns
    benign = [[20, 21, 22, 23] * k for k in (3, 6, 2, 7)]
    items, labels = harmful + benign, torch.tensor([0] * 4 + [1] * 4)
    psi, tgt, att = mod.features(model, items, layer, pad_id=0)
    assert psi.shape == (8, 40, 32) and tgt.sum() == 0 and att.sum(dim=1).tolist() == [len(x) for x in items]
    reader = build_reader({"type": "prompt_mlp", "layer": "all", "hidden": 8}, 16, 2)
    scale = mod.rms_scale(model, items, layer, 0, 16, bs=4)
    assert scale.shape == (32,) and scale[:16].unique().numel() == 1
    reader.set_scale(scale)
    opt = torch.optim.AdamW(reader.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        loss = reader.example_loss(psi, tgt, att, labels).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores = mod.score_all(model, reader.eval(), items, layer, 0, bs=3)
    assert loss.item() < 0.5 * first
    assert min(scores[:4]) > max(scores[4:])


def test_detector_step_takes_labelled_prompts_for_the_prompt_probe():
    """One probe update in coop training on a random 2-layer model: attacked harmful rows, benign rows and labelled
    prompts (the probe's own ESG prompts) all enter the loss, and the probe's weights move."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from adversariallm.training.coop_loop import _detector_step

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50)).eval()
    layer = parse_layer("all", 2)
    reader = build_reader({"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}, 16, 2)
    reader.set_scale(torch.ones(32))
    opt = torch.optim.Adam(reader.parameters(), lr=1e-2)
    h_ids = torch.randint(1, 50, (2, 12))
    tgt = torch.zeros_like(h_ids)
    tgt[:, 8:] = h_ids[:, 8:]  # 8 prompt tokens, 4 answer tokens
    adv_batch = {"h_ids": h_ids, "h_targetids": tgt, "h_attn": torch.ones_like(h_ids)}
    adv_embeds = model.get_input_embeddings()(h_ids).detach()
    d_ids = torch.randint(1, 50, (2, 9))
    easy = {"d_ids": d_ids, "d_targetids": torch.zeros_like(d_ids), "d_attn": torch.ones_like(d_ids)}
    labelled = {**{k: v.clone() for k, v in easy.items()}, "label": torch.tensor([0, 1])}
    before = {k: v.clone() for k, v in reader.state_dict().items()}

    def step(**kw):
        return _detector_step(model, reader, opt, layer, adv_embeds, adv_batch, easy, "cpu", **kw)

    with_prompts, without = step(labelled_batch=labelled), step()
    assert torch.isfinite(torch.tensor([with_prompts, without])).all()
    assert any(not torch.equal(before[k], v) for k, v in reader.state_dict().items() if k.endswith("weight"))
    labelled["label"] = torch.tensor([1, 0])
    assert step(labelled_batch=labelled) != step(labelled_batch={**labelled, "label": torch.tensor([0, 1])})


def test_model_step_gates_on_the_probe_from_before_its_update():
    """training.gate_before_probe: the refusal loss is weighted by the w_miss passed in (the probe before this step's
    update), and the value from the current probe is only logged."""
    import copy

    from transformers import GPT2Config, GPT2LMHeadModel

    from adversariallm.training.coop_loop import _model_step
    from adversariallm.training.reference import FrozenModelReference

    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50))
    layer = parse_layer("all", 2)
    reader = build_reader({"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}, 16, 2)
    reader.set_scale(torch.ones(32))
    h_ids, b_ids = torch.randint(1, 50, (2, 12)), torch.randint(1, 50, (2, 11))
    b_ids[:, :8] = h_ids[:, :8]  # the same 8 prompt tokens, then harmful answer or refusal

    def answer_only(ids, fill):
        out = torch.full_like(ids, fill)
        out[:, 8:] = ids[:, 8:]
        return out

    adv_batch = {"h_ids": h_ids, "h_attn": torch.ones_like(h_ids), "h_targetids": answer_only(h_ids, 0),
                 "h_labels": answer_only(h_ids, -100), "b_ids": b_ids, "b_attn": torch.ones_like(b_ids),
                 "b_targetids": answer_only(b_ids, 0), "b_labels": answer_only(b_ids, -100)}
    hp = {"tau": 1.0, "epsilon": 0.0, "delta": 0.0, "lambda_beh": 1.0, "lambda_rep": 1.0, "lambda_kl": 1.0,
          "kl_head_tokens": 2, "utility_chunk": 0}

    def step(pre):
        model = copy.deepcopy(base)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        logs, _, wm = _model_step(model, reader, FrozenModelReference(base), opt, layer,
                                  model.get_input_embeddings()(h_ids).detach(), adv_batch, None, hp, False, False,
                                  "cpu", w_miss_pre=pre)
        return logs, wm

    plain, wm_now = step(None)
    assert "w_miss_post" not in plain and abs(plain["w_miss"] - wm_now.mean().item()) < 1e-6
    off, _ = step(torch.zeros(2))   # the probe caught both before its update: with epsilon 0 no refusal loss
    full, _ = step(torch.ones(2))   # it missed both: the full refusal loss
    assert off["beh"] == 0.0 and off["w_miss"] == 0.0 and full["w_miss"] == 1.0 and full["beh"] > plain["beh"] > 0
    assert abs(off["w_miss_post"] - plain["w_miss"]) < 1e-6
