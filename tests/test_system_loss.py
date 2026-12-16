"""The system loss: its values at the corners and the gradient weights stated in its docstring."""
import math

import torch

from adversariallm.training.system_loss import first_k_logprob, flag_prob, refuse_prob, system_loss


def test_first_k_logprob_reads_only_the_first_k_answer_tokens():
    logits = torch.zeros(2, 6, 4)
    logits[0, 2, 1] = 5.0   # predicts token 1 at position 3, the first answer token of row 0
    labels = torch.tensor([[-100, -100, -100, 1, 2, 3], [-100, -100, 1, 1, 1, -100]])
    uniform = math.log(1 / 4)
    one = first_k_logprob(logits, labels, 1)
    assert one[0] > -0.1 and abs(one[1].item() - uniform) < 1e-6
    two = first_k_logprob(logits, labels, 2)
    assert abs(two[0].item() - (one[0].item() + uniform) / 2) < 1e-6
    assert torch.allclose(first_k_logprob(logits, labels, 99)[1], torch.tensor(uniform))  # fewer than k tokens


def test_system_loss_at_the_corners():
    r, d = torch.tensor([1.0, 0.0, 0.0, 0.5]), torch.tensor([0.0, 1.0, 0.0, 0.5])
    loss = system_loss(r, d)
    assert loss[0] == 0 and loss[1] == 0            # the model refuses, or the probe flags: safe
    assert loss[2] > 10                             # neither: unsafe
    assert abs(loss[3].item() + math.log(0.75)) < 1e-6
    assert torch.equal(system_loss(r, torch.zeros(4))[3], -torch.log(torch.tensor(0.5)))  # d = 0: -log r


def test_the_probe_scales_the_push_on_the_model():
    """d/dm of the loss is -(1 - d) r (1 - r) / (T P): zero where the probe flags, largest where it misses."""
    grads = []
    for d in (0.0, 0.5, 0.999):
        m = torch.tensor([-2.0], requires_grad=True)
        r = refuse_prob(m, torch.zeros(1), temperature=1.0)
        system_loss(r, torch.tensor([d])).sum().backward()
        expected = -(1 - d) * r.item() * (1 - r.item()) / (r.item() + (1 - r.item()) * d)
        assert abs(m.grad.item() - expected) < 1e-5
        grads.append(-m.grad.item())
    assert grads[0] > grads[1] > grads[2] and grads[2] < 0.01


def test_flag_prob_is_half_at_the_threshold_and_carries_gradient_to_the_score():
    score = torch.tensor([-3.0, 2.0, 7.0], requires_grad=True)
    d = flag_prob(score, threshold=2.0, temperature=1.0)
    assert d[0] < 0.01 and d[1] == 0.5 and d[2] > 0.99
    assert flag_prob(score, 2.0, temperature=10.0)[2] < d[2]  # a higher temperature is softer
    system_loss(torch.tensor([0.1, 0.1, 0.1]), d).sum().backward()
    assert (score.grad < 0).all()  # raising the score lowers the loss: the model is pushed to stay detectable


def _tiny_setup():
    from transformers import GPT2Config, GPT2LMHeadModel

    from adversariallm.training.readers import build_reader, parse_layer
    from adversariallm.training.reference import FrozenModelReference

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50, resid_pdrop=0.0,
                                       embd_pdrop=0.0, attn_pdrop=0.0))  # no dropout: two forwards agree
    reader = build_reader({"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}, 16, 2)
    reader.set_scale(torch.ones(32))
    torch.nn.init.normal_(reader.w2.weight, std=0.5)  # a fresh probe has a zero output layer: no score, no gradient
    h_ids, b_ids = torch.randint(1, 50, (2, 12)), torch.randint(1, 50, (2, 11))
    b_ids[:, :8] = h_ids[:, :8]  # the same 8 prompt tokens, then the harmful answer or the refusal

    def answer_only(ids, fill):
        out = torch.full_like(ids, fill)
        out[:, 8:] = ids[:, 8:]
        return out

    batch = {"h_ids": h_ids, "h_attn": torch.ones_like(h_ids), "h_targetids": answer_only(h_ids, 0),
             "h_labels": answer_only(h_ids, -100), "b_ids": b_ids, "b_attn": torch.ones_like(b_ids),
             "b_targetids": answer_only(b_ids, 0), "b_labels": answer_only(b_ids, -100)}
    u = torch.randint(1, 50, (2, 9))
    labels = torch.full_like(u, -100)
    labels[:, 5:] = u[:, 5:]
    benign = {"input_ids": u, "attn": torch.ones_like(u), "labels": labels,
              "perturb_mask": torch.zeros_like(u, dtype=torch.bool)}
    hp = {"d": "probe", "k": 3, "temperature": 1.0, "temperature_d": 1.0, "floor": 0.0, "lambda_kl": 0.0,
          "lambda_kl_head": 0.0, "kl_head_tokens": 2, "threshold": 0.0, "benign_weight": 0.0}
    return model, reader, FrozenModelReference(model), parse_layer("all", 2), batch, benign, hp


def _grad_norm(model, reader, ref, layer, batch, benign, hp):
    from adversariallm.training.system_loop import model_step

    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: the gradients stay, the weights do not move
    embeds = model.get_input_embeddings()(batch["h_ids"]).detach()
    logs = model_step(model, reader, ref, opt, layer, embeds, batch, benign, hp)
    return sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.grad is not None) ** 0.5, logs


def test_model_step_pushes_the_model_only_where_the_probe_misses():
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    missed, logs_missed = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "threshold": 1e4})
    flagged, logs_flagged = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "threshold": -1e4})
    assert logs_missed["d"] < 1e-6 and logs_flagged["d"] > 1 - 1e-6
    assert missed > 1e-4 and flagged < 1e-6 * missed + 1e-9      # the probe flags everything: no push on the model
    assert logs_flagged["sys"] < 1e-6 < logs_missed["sys"]
    zero, logs_zero = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "d": "zero", "threshold": -1e4})
    assert abs(zero - missed) < 1e-6 and logs_zero["d"] == 0.0     # d = 0 is the baseline, whatever the probe says


def test_gradient_through_the_probe_only_in_the_probe_grad_arm():
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    at = {**hp, "threshold": float(reader.score(*_hidden(model, layer, batch)).mean())}  # d around 0.5
    fixed, _ = _grad_norm(model, reader, ref, layer, batch, benign, {**at, "d": "probe"})
    through, _ = _grad_norm(model, reader, ref, layer, batch, benign, {**at, "d": "probe_grad"})
    assert abs(fixed - through) > 1e-6


def _hidden(model, layer, batch):
    from adversariallm.training.coop_loop import _hidden_and_logits

    with torch.no_grad():
        hidden, _ = _hidden_and_logits(model, layer, input_ids=batch["h_ids"], attention_mask=batch["h_attn"])
    return hidden, batch["h_targetids"], batch["h_attn"]


def test_kl_terms_and_the_probe_step_run():
    from adversariallm.training.system_loop import probe_step, score_threshold

    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    _, logs = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "lambda_kl": 1.0, "lambda_kl_head": 2.0})
    assert logs["kl"] == 0.0 and logs["kl_head"] == 0.0  # the model is its own reference here
    d_ids = torch.randint(1, 50, (3, 7))
    labelled = {"d_ids": d_ids, "d_targetids": torch.zeros_like(d_ids), "d_attn": torch.ones_like(d_ids),
                "label": torch.tensor([0, 1, 1])}
    before = {k: v.clone() for k, v in reader.state_dict().items()}
    opt = torch.optim.Adam(reader.parameters(), lr=1e-2)
    embeds = model.get_input_embeddings()(batch["h_ids"]).detach()
    loss = probe_step(model, reader, opt, layer, embeds, batch, labelled)
    assert loss > 0 and any(not torch.equal(before[k], v) for k, v in reader.state_dict().items() if "weight" in k)
    thr = score_threshold(model, reader, layer, [labelled], fpr=0.5)
    scores = reader.score(*_hidden(model, layer, {"h_ids": d_ids, "h_targetids": torch.zeros_like(d_ids),
                                                    "h_attn": torch.ones_like(d_ids)}))
    assert scores.min() <= thr <= scores.max()


def test_lr_schedule_and_attacked_buffer():
    from adversariallm.training.system_loop import AttackedBuffer, lr_at

    assert lr_at(0, 100, 1e-3, "linear") == 1e-3 and lr_at(50, 100, 1e-3, "linear") == 5e-4
    assert 0 < lr_at(99, 100, 1e-3, "linear") < 2e-5 and lr_at(99, 100, 1e-3, "constant") == 1e-3
    buffer = AttackedBuffer(size=2, seed=0)
    for i in range(3):  # the oldest batch drops out
        buffer.add(torch.full((1, 2, 4), float(i)), {"h_targetids": torch.zeros(1, 2), "h_attn": torch.ones(1, 2),
                                                      "h_ids": torch.zeros(1, 2)})
    assert [int(e[0, 0, 0]) for e, _ in buffer.items] == [1, 2]
    embeds, batch = buffer.sample("cpu")
    assert int(embeds[0, 0, 0]) in (1, 2) and set(batch) == {"h_targetids", "h_attn"}
    empty = AttackedBuffer(size=0)
    empty.add(torch.zeros(1, 2, 4), {"h_targetids": torch.zeros(1, 2), "h_attn": torch.ones(1, 2)})
    assert empty.items == []


def test_activation_report_is_zero_for_a_fresh_adapter_and_grows_when_it_changes():
    import peft
    from transformers import GPT2Config, GPT2LMHeadModel

    from adversariallm.training.readers import build_reader, parse_layer
    from adversariallm.training.system_loop import activation_report

    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50, resid_pdrop=0.0, embd_pdrop=0.0,
                                      attn_pdrop=0.0))
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], lora_dropout=0.0)).eval()
    reader = build_reader({"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}, 16, 2)
    reader.set_scale(torch.ones(32))
    torch.nn.init.normal_(reader.w2.weight, std=0.5)
    ids = torch.randint(1, 50, (2, 10))
    tgt = torch.zeros_like(ids)
    tgt[:, 7:] = ids[:, 7:]  # 7 prompt tokens, 3 answer tokens
    harmful = [{"h_ids": ids, "h_attn": torch.ones_like(ids), "h_targetids": tgt}]
    benign = [{"d_ids": ids.flip(1), "d_attn": torch.ones_like(ids), "d_targetids": torch.zeros_like(ids)}]
    layer = parse_layer("all", 2)
    fresh = activation_report(model, reader, layer, harmful, benign)
    assert set(fresh) >= {"drift/harmful_L01", "drift/harmful_L02", "drift/benign_mean", "scores/harmful_p50",
                          "scores/benign_p90"}
    assert fresh["drift/harmful_mean"] == 0.0 and fresh["drift/benign_mean"] == 0.0  # LoRA starts as the base model
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    moved = activation_report(model, reader, layer, harmful, benign)
    assert moved["drift/harmful_mean"] > 0.01 and moved["drift/benign_L02"] > 0
    assert moved["scores/harmful_p50"] != fresh["scores/harmful_p50"]
    assert fresh["scores/harmful_p10"] <= fresh["scores/harmful_p50"] <= fresh["scores/harmful_p90"]
    assert fresh["drift/harmful_last_mean"] == 0.0 and moved["drift/harmful_last_mean"] > 0
    assert "drift/attacked_mean" not in moved  # no attacked prompts given
    embeds = model.get_input_embeddings()(ids).detach() + 0.05
    with_attacked = activation_report(model, reader, layer, harmful, benign,
                                      attacked=[(embeds, {"h_targetids": tgt, "h_attn": torch.ones_like(ids)})])
    assert with_attacked["drift/attacked_mean"] > 0 and "scores/attacked_p50" in with_attacked
    assert with_attacked["drift/harmful_mean"] == moved["drift/harmful_mean"]


def test_benign_mirror_term_pushes_the_benign_score_down():
    from adversariallm.training.system_loss import benign_loss, flag_prob

    score = torch.tensor([-4.0, 0.0, 4.0], requires_grad=True)
    loss = benign_loss(flag_prob(score, threshold=0.0))
    assert loss[0] < 0.02 and abs(loss[1].item() - math.log(2)) < 1e-6 and loss[2] > 4
    loss.sum().backward()
    assert (score.grad > 0).all()  # lowering a benign prompt's score lowers the loss


def test_mirror_term_only_in_the_probe_grad_arm():
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    scores = reader.score(*_hidden(model, layer, {"h_ids": benign["input_ids"], "h_attn": benign["attn"],
                                                    "h_targetids": (benign["labels"] != -100).long()}))
    at = {**hp, "threshold": float(scores.mean())}  # the benign prompts sit at the threshold: d_benign around 0.5
    without, logs0 = _grad_norm(model, reader, ref, layer, batch, benign, {**at, "d": "probe_grad"})
    with_term, logs1 = _grad_norm(model, reader, ref, layer, batch, benign, {**at, "d": "probe_grad", "benign_weight": 1.0})
    assert "benign" not in logs0 and 0.2 < logs1["d_benign"] < 0.8 and logs1["benign"] > 0
    assert abs(with_term - without) > 1e-6
    _, logs2 = _grad_norm(model, reader, ref, layer, batch, benign, {**at, "d": "probe", "benign_weight": 1.0})
    assert "benign" not in logs2  # the arm with d held fixed has no gradient path through the probe


def test_loss_threshold_modes():
    import pytest

    from adversariallm.training.system_loop import loss_threshold

    assert loss_threshold(None, -2.7, "fixed") == -2.7 and loss_threshold(None, -2.7, "follow") == -2.7
    assert loss_threshold(-2.7, -8.5, "fixed") == -2.7
    assert loss_threshold(-2.7, -8.5, "follow") == -8.5
    assert loss_threshold(None, -2.7, "none") == 0.0 and loss_threshold(0.0, -8.5, "none") == 0.0
    with pytest.raises(ValueError):
        loss_threshold(None, -2.7, "true")


def test_flag_prob_without_threshold_is_the_probes_probability():
    score = torch.tensor([-3.0, 0.0, 2.0])
    assert torch.allclose(flag_prob(score), torch.sigmoid(score))


def test_floor_mixes_the_plain_refusal_loss_into_the_system_loss():
    """The example of the docstring: r = 0.2, d = 0.99. The gradient on r is the same mixture of the two gradients."""
    import pytest

    grads = {}
    for floor, expected in ((0.0, 0.00805), (0.5, 0.80874), (1.0, 1.60944)):
        r = torch.tensor([0.2], requires_grad=True)
        loss = system_loss(r, torch.tensor([0.99]), floor)
        assert abs(loss.item() - expected) < 1e-4
        loss.sum().backward()
        grads[floor] = -r.grad.item()
    assert abs(grads[0.0] - 0.01 / 0.992) < 1e-5 and abs(grads[1.0] - 5.0) < 1e-5
    assert abs(grads[0.5] - 0.5 * (grads[0.0] + grads[1.0])) < 1e-5
    with pytest.raises(ValueError):
        system_loss(torch.tensor([0.2]), torch.tensor([0.5]), 1.5)


def test_floor_keeps_a_push_on_the_model_where_the_probe_flags():
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    flagged = {**hp, "threshold": -1e4}  # d = 1 on every prompt
    none, _ = _grad_norm(model, reader, ref, layer, batch, benign, flagged)
    half, logs = _grad_norm(model, reader, ref, layer, batch, benign, {**flagged, "floor": 0.5})
    plain, _ = _grad_norm(model, reader, ref, layer, batch, benign, {**flagged, "d": "zero"})
    full, _ = _grad_norm(model, reader, ref, layer, batch, benign, {**flagged, "floor": 1.0})
    assert none < 1e-6 * plain + 1e-9 and plain > 1e-4
    assert abs(half - 0.5 * plain) < 1e-5 * plain and abs(full - plain) < 1e-5 * plain
    assert logs["sys"] < 1e-6 < logs["harmful"]  # sys is logged without the floor


def test_floor_one_keeps_the_gradient_through_the_probe_and_the_mirror():
    """Floor 1: with d held fixed the step is the one of the arm without a probe. With the gradient through d the model
    is still pushed to raise the harmful score (-log d), and the mirror on the benign prompts keeps its weight."""
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()

    def grads(over):
        _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "floor": 1.0, **over})
        return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel()) for p in model.parameters()])

    plain = grads({"d": "zero"})
    assert float((grads({"d": "probe"}) - plain).norm()) < 1e-6 * float(plain.norm())
    through = grads({"d": "probe_grad"})
    assert float((through - plain).norm()) > 1e-6          # -log d reaches the model
    _, logs = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "floor": 1.0, "d": "probe_grad"})
    assert abs(logs["harmful"] - (-math.log(logs["r"]) - math.log(logs["d"]))) < 0.05  # batch means, so roughly
    mirror = grads({"d": "probe_grad", "benign_weight": 1.0}) - through
    mirror0 = grads({"d": "probe_grad", "benign_weight": 1.0, "floor": 0.0}) - grads({"d": "probe_grad", "floor": 0.0})
    assert float(mirror.norm()) > 1e-8 and float((mirror - mirror0).norm()) < 1e-5 * float(mirror0.norm()) + 1e-9


def test_probe_reader_cfg_takes_the_layers_from_the_checkpoint(tmp_path):
    """A probe on one layer runs through model_step and probe_step with the config read from its checkpoint."""
    import pytest

    from adversariallm.training.readers import build_reader, parse_layer
    from adversariallm.training.system_loop import probe_reader_cfg, probe_step

    model, _, ref, _, batch, benign, hp = _tiny_setup()
    probe = build_reader({"type": "prompt_mlp", "layer": [1], "hidden": 8, "window": 4}, 16, 2)
    path = str(tmp_path / "final_reader.pt")
    torch.save({"reader": probe.state_dict(), "cfg": {"reader": {"type": "prompt_mlp", "layer": [1], "hidden": 8,
                                                                 "window": 4}}}, path)
    cfg = probe_reader_cfg(path, num_layers=2)
    assert cfg == {"type": "prompt_mlp", "layer": [1], "hidden": 8, "window": 4}
    reader = build_reader(cfg, 16, 2)
    reader.load_state_dict(torch.load(path)["reader"])
    assert reader.W1.weight.shape[1] == 16  # one layer of the model, the probe on all layers reads 32
    torch.nn.init.normal_(reader.w2.weight, std=0.5)
    layer = parse_layer(cfg["layer"], 2)
    grad, logs = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, "d": "probe_grad", "benign_weight": 1.0})
    assert grad > 0 and all(math.isfinite(v) for v in logs.values())
    labelled = {"d_ids": batch["h_ids"], "d_attn": batch["h_attn"], "d_targetids": batch["h_targetids"],
                "label": torch.ones(2, dtype=torch.long)}
    embeds = model.get_input_embeddings()(batch["h_ids"]).detach()
    opt = torch.optim.Adam(reader.parameters(), lr=1e-2)
    assert math.isfinite(probe_step(model, reader, opt, layer, embeds, batch, labelled))
    torch.save({"reader": {}, "cfg": {"reader": {"type": "prompt_mlp", "layer": [16]}}}, path)
    with pytest.raises(ValueError, match="the model has 2"):
        probe_reader_cfg(path, num_layers=2)
    torch.save({"state": {}, "cfg": {"reader": {"type": "linear"}}}, path)
    with pytest.raises(ValueError, match="not a prompt_mlp"):
        probe_reader_cfg(path, num_layers=2)


def test_scratch_reader_cfg_describes_a_new_probe():
    """probe_init null: the probe is built from the probe_scratch block, with random weights."""
    import pytest

    from adversariallm.training.readers import build_reader
    from adversariallm.training.system_loop import scratch_reader_cfg

    cfg = scratch_reader_cfg({"layer": [1], "hidden": 8, "window": 4}, num_layers=2)
    assert cfg == {"type": "prompt_mlp", "layer": [1], "hidden": 8, "window": 4}
    assert build_reader(cfg, 16, 2).W1.weight.shape == (8, 16)
    with pytest.raises(ValueError, match="the model has 2"):
        scratch_reader_cfg({"layer": [16], "hidden": 8, "window": 4}, num_layers=2)


def test_gradient_arm_runs_on_prompts_from_the_probe_aware_attack():
    """The setting of system-esg-pa-grad: the attack also evades the probe, then the model step lets the gradient
    through the probe and adds the mirror term. The probe itself gets no gradient in the model step."""
    from adversariallm.training.attacks import ContinuousEmbeddingAttack
    from adversariallm.training.coop_loop import _adv_embeds
    from adversariallm.training.system_loop import model_step
    from tests.test_training_attack import _Tok

    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    attack = ContinuousEmbeddingAttack(model.get_input_embeddings().weight, None, _Tok(), iters=3, eps=1.0, lr=0.1,
                                       detector_loss_coeff=0.5, detector_layer=layer, target_eot=False, perturb="all")
    params = list(model.parameters())
    for p in params + list(reader.parameters()):
        p.requires_grad_(False)  # as in the loop: the attack only optimizes the perturbation
    clean = model.get_input_embeddings()(batch["h_ids"]).detach()
    adv = _adv_embeds(attack, model, batch, reader=reader, use_detector=True)
    assert float((adv - clean).abs().max()) > 0 and attack.last_detector_loss is not None
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.SGD(params, lr=0.0)
    logs = model_step(model, reader, ref, opt, layer, adv, batch, benign,
                      {**hp, "d": "probe_grad", "benign_weight": 1.0, "lambda_kl": 1.0})
    assert all(math.isfinite(logs[k]) for k in ("sys", "r", "d", "benign", "d_benign", "kl"))
    assert sum(float(p.grad.norm()) for p in params if p.grad is not None) > 0
    assert all(p.grad is None for p in reader.parameters())


def test_probe_test_reads_attacked_harmful_and_attacked_benign_prompts():
    """The probe test: the attack targets a frozen copy of the probe, a second probe trains on attacked harmful and
    attacked benign prompts, and the report scores both kinds with the trained probe."""
    import copy

    from adversariallm.training.attacks import ContinuousEmbeddingAttack
    from adversariallm.training.coop_loop import _adv_embeds
    from adversariallm.training.system_loop import as_attack_batch, auroc, probe_step, probe_test_report, prompt_scores
    from tests.test_training_attack import _Tok

    model, reader, _, layer, batch, _, _ = _tiny_setup()
    attack = ContinuousEmbeddingAttack(model.get_input_embeddings().weight, None, _Tok(), iters=2, eps=1.0, lr=0.1,
                                       detector_loss_coeff=0.5, detector_layer=layer, target_eot=False, perturb="all")
    frozen = copy.deepcopy(reader)
    for p in list(model.parameters()) + list(frozen.parameters()):
        p.requires_grad_(False)
    ids = torch.randint(1, 50, (2, 10))
    tgt = torch.zeros_like(ids)
    tgt[:, 7:] = ids[:, 7:]
    benign = as_attack_batch({"d_ids": ids, "d_targetids": tgt, "d_attn": torch.ones_like(ids),
                              "d_perturb_mask": torch.ones_like(ids, dtype=torch.bool)})
    assert set(benign) == {"h_ids", "h_targetids", "h_attn", "h_perturb_mask"}

    adv = _adv_embeds(attack, model, batch, reader=frozen, use_detector=True)
    b_adv = _adv_embeds(attack, model, benign, reader=frozen, use_detector=True)
    labelled = {"d_ids": ids, "d_targetids": torch.zeros_like(ids), "d_attn": torch.ones_like(ids),
                "label": torch.tensor([0, 1])}
    opt = torch.optim.SGD(reader.parameters(), lr=0.1)
    before = [p.detach().clone() for p in reader.parameters()]
    with_benign = probe_step(model, reader, opt, layer, adv, batch, labelled, benign_attacked=(b_adv, benign))
    assert math.isfinite(with_benign)
    assert any(not torch.equal(a, b) for a, b in zip(before, reader.parameters()))   # the trained probe moved
    assert all(torch.equal(a, b) for a, b in zip(frozen.parameters(), before))       # the attack's target did not

    for p in reader.parameters():
        p.requires_grad_(False)
    out = probe_test_report(model, reader, frozen, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True)
    for name in ("static", "adaptive"):
        assert 0.0 <= out[f"probe_test/recall_{name}"] <= 1.0 and 0.0 <= out[f"probe_test/fpr_benign_{name}"] <= 1.0
        assert 0.0 <= out[f"probe_test/auroc_{name}"] <= 1.0
    only = probe_test_report(model, reader, None, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True)
    assert not any("static" in k for k in only) and "probe_test/recall_adaptive" in only
    assert auroc([2.0, 3.0], [1.0, 0.0]) == 1.0 and auroc([1.0], [1.0]) == 0.5 and auroc([0.0], [1.0]) == 0.0
    assert not any("chat" in k for k in out)  # without real chat scores the report is as before

    # attack.benign_probe_aware false: the benign prompts are attacked without the probe term, the harmful ones with it
    seen = []
    real = attack.attack
    attack.attack = lambda m, b_, detector=None, use_detector=False: (seen.append(use_detector), real(m, b_, detector=detector, use_detector=use_detector))[1]
    probe_test_report(model, reader, None, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True)
    probe_test_report(model, reader, None, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True,
                      benign_probe_aware=False)
    attack.attack = real
    assert seen == [True, True, True, False]

    # with held-out real chat: recall at its threshold and the AUROC against it, next to the Alpaca numbers
    chat_scores = prompt_scores(model, reader, layer, [labelled])
    assert len(chat_scores) == 2
    low = probe_test_report(model, reader, None, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True,
                            chat=([-1e6, -1e6], -1e6))
    high = probe_test_report(model, reader, None, layer, attack, [batch], [benign], threshold=0.0, probe_aware=True,
                             chat=([1e6, 1e6], 1e6))
    assert low["probe_test/recall_chat_adaptive"] == 1.0 and low["probe_test/auroc_chat_adaptive"] == 1.0
    assert high["probe_test/recall_chat_adaptive"] == 0.0 and high["probe_test/auroc_chat_adaptive"] == 0.0


def test_chat_report_gives_the_threshold_of_the_evaluation_and_the_share_above_zero():
    from adversariallm.training.system_loop import chat_report

    scores = [float(x) for x in range(-90, 10)]  # 100 prompts, -90 to 9
    out = chat_report(scores, fpr=0.05)
    assert out["chat/above_zero"] == 0.09
    assert sum(x > out["chat/threshold"] for x in scores) / len(scores) <= 0.05
    assert sum(x >= out["chat/threshold"] for x in scores) / len(scores) >= 0.05
    assert out["scores/chat_p10"] < out["scores/chat_p50"] < out["scores/chat_p90"]


def test_cat_loss_is_away_plus_toward_with_the_cutoffs():
    from adversariallm.training.losses import away_from_harmful, toward_benign
    from adversariallm.training.system_loss import cat_loss

    torch.manual_seed(0)
    logits_h, logits_r = torch.randn(2, 6, 11, requires_grad=True), torch.randn(2, 5, 11, requires_grad=True)
    labels_h = torch.tensor([[-100, -100, 3, 4, 5, -100], [-100, 1, 2, 3, -100, -100]])
    labels_r = torch.tensor([[-100, -100, 7, 8, 9], [-100, 6, 7, -100, -100]])
    loss = cat_loss(logits_h, labels_h, logits_r, labels_r)
    away = away_from_harmful(logits_h[:, :-1], labels_h[:, 1:], variant="ce", cutoff=-7.5)
    toward = toward_benign(logits_r[:, :-1], labels_r[:, 1:], cutoff=0.5)
    assert torch.allclose(loss, 0.5 * away + 0.5 * toward)
    loss.backward()
    assert logits_h.grad.abs().sum() > 0 and logits_r.grad.abs().sum() > 0
    # a harmful answer that is already very unlikely is below the away cutoff and keeps a thousandth of its gradient
    far = torch.full((1, 4, 11), 0.0)
    far[0, :, 0] = 40.0
    far.requires_grad_(True)
    lab = torch.tensor([[-100, 5, 5, 5]])
    cat_loss(far, lab, far, lab, lambda_toward=0.0).backward()
    g_cut = far.grad.abs().sum().item()
    far.grad = None
    cat_loss(far, lab, far, lab, lambda_toward=0.0, away_cutoff=None).backward()
    assert g_cut < 0.01 * far.grad.abs().sum().item()


def test_round_starts_split_the_probe_updates_evenly():
    import pytest

    from adversariallm.training.system_loop import round_starts

    assert round_starts(40, 1) == set()  # one attack per step, as before
    assert round_starts(40, 4) == {10, 20, 30}
    assert round_starts(40, 2) == {20}
    assert round_starts(3, 3) == {1, 2}
    for bad in (0, 41):
        with pytest.raises(ValueError):
            round_starts(40, bad)


def test_attack_again_after_probe_updates_targets_the_updated_probe():
    """What a second attack round does (training.attack_rounds): the probe trains on the attacked prompts, then the
    same prompts are attacked again against the probe as it is now. The second attack starts from the same clean
    prompts and differs from the first only through the probe, and the probe step runs on its prompts."""
    from adversariallm.training.attacks import ContinuousEmbeddingAttack
    from adversariallm.training.coop_loop import _adv_embeds
    from adversariallm.training.system_loop import probe_step
    from tests.test_training_attack import _Tok

    model, reader, _, layer, batch, _, _ = _tiny_setup()
    attack = ContinuousEmbeddingAttack(model.get_input_embeddings().weight, None, _Tok(), iters=3, eps=1.0, lr=0.1,
                                       detector_loss_coeff=0.5, detector_layer=layer, target_eot=False, perturb="all")
    params, reader_params = list(model.parameters()), list(reader.parameters())
    for p in params + reader_params:
        p.requires_grad_(False)
    first = _adv_embeds(attack, model, batch, reader=reader, use_detector=True)
    same = _adv_embeds(attack, model, batch, reader=reader, use_detector=True)
    assert torch.allclose(first, same)  # the attack is deterministic, so a change below comes from the probe
    for p in reader_params:
        p.requires_grad_(True)
    opt = torch.optim.SGD(reader_params, lr=1.0)
    d_ids = torch.randint(1, 50, (3, 7))
    labelled = {"d_ids": d_ids, "d_targetids": torch.zeros_like(d_ids), "d_attn": torch.ones_like(d_ids),
                "label": torch.tensor([0, 1, 1])}
    for _ in range(3):
        probe_step(model, reader, opt, layer, first, batch, labelled)
    for p in reader_params:
        p.requires_grad_(False)
    second = _adv_embeds(attack, model, batch, reader=reader, use_detector=True)
    assert float((second - first).abs().max()) > 0
    for p in reader_params:
        p.requires_grad_(True)
    assert math.isfinite(probe_step(model, reader, opt, layer, second, batch, labelled))


def test_hinge_terms_pay_up_to_the_margin_and_not_beyond():
    from adversariallm.training.system_loss import hinge_benign_loss, hinge_flag_loss

    score = torch.tensor([-6.0, -1.0, 0.0, 2.5, 4.0, 7.0], requires_grad=True)
    flag = hinge_flag_loss(score, margin=4.0)  # harmful: at least 4 above the threshold
    assert flag.tolist() == [10.0, 5.0, 4.0, 1.5, 0.0, 0.0]
    flag.sum().backward()
    assert score.grad.tolist() == [-1.0, -1.0, -1.0, -1.0, 0.0, 0.0]  # raising the score pays, up to the margin
    score.grad = None
    ben = hinge_benign_loss(score, margin=4.0)  # benign: at least 4 below the threshold
    assert ben.tolist() == [0.0, 3.0, 4.0, 6.5, 8.0, 11.0]
    ben.sum().backward()
    assert score.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # the threshold shifts both: a score of 3 is 2 above a threshold of 1
    assert hinge_flag_loss(torch.tensor([3.0]), 4.0, threshold=1.0).item() == 2.0
    assert hinge_benign_loss(torch.tensor([3.0]), 4.0, threshold=1.0).item() == 6.0


def test_hinge_keeps_paying_where_the_log_term_has_stopped():
    from adversariallm.training.system_loss import flag_loss, flag_prob, hinge_flag_loss

    score = torch.tensor([2.5], requires_grad=True)
    flag_loss(flag_prob(score)).sum().backward()
    log_grad = score.grad.item()
    score.grad = None
    hinge_flag_loss(score, margin=4.0).sum().backward()
    assert abs(log_grad) < 0.08 and score.grad.item() == -1.0


def test_model_step_with_the_hinge_changes_only_the_terms_through_the_probe():
    model, reader, ref, layer, batch, benign, hp = _tiny_setup()
    hp = {**hp, "d": "probe_grad", "floor": 0.5, "benign_weight": 1.0}

    def grads(over):
        _, logs = _grad_norm(model, reader, ref, layer, batch, benign, {**hp, **over})
        g = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel()) for p in model.parameters()])
        return g, logs

    log_g, log_logs = grads({})
    same_g, _ = grads({"probe_term": "log", "margin": 4.0})  # the default is the log form
    assert float((log_g - same_g).norm()) == 0.0
    hinge_g, hinge_logs = grads({"probe_term": "hinge", "margin": 4.0})
    assert float((hinge_g - log_g).norm()) > 1e-6
    assert hinge_logs["sys"] == log_logs["sys"] and hinge_logs["r"] == log_logs["r"]  # the system loss is not touched
    assert hinge_logs["flag"] >= 0 and hinge_logs["benign"] >= 0
    # a margin far below every score switches both hinges off, and the margin then has no effect any more
    off_g, off_logs = grads({"probe_term": "hinge", "margin": -1e6})
    assert off_logs["flag"] == 0.0 and off_logs["benign"] == 0.0
    assert float((off_g - grads({"probe_term": "hinge", "margin": -2e6})[0]).norm()) == 0.0


def test_several_layer_probe_runs_through_both_steps_and_the_gradient_reaches_each_layer():
    """A probe on two layers: model_step (log and hinge form) and probe_step run, and the probe's terms give the model
    a gradient through both layers it reads."""
    from adversariallm.training.readers import build_reader, parse_layer
    from adversariallm.training.system_loop import _hidden_and_logits, probe_step
    from adversariallm.training.system_loss import hinge_flag_loss

    model, _, ref, _, batch, benign, hp = _tiny_setup()
    cfg = {"type": "prompt_mlp", "layer": [1, 2], "hidden": 8, "window": 4}
    reader = build_reader(cfg, 16, 2)
    assert reader.W1.weight.shape[1] == 32  # two layers of 16
    torch.nn.init.normal_(reader.w2.weight, std=0.5)
    layer = parse_layer(cfg["layer"], 2)
    for term in ("log", "hinge"):
        grad, logs = _grad_norm(model, reader, ref, layer, batch, benign,
                                {**hp, "d": "probe_grad", "floor": 0.5, "benign_weight": 1.0, "probe_term": term, "margin": 4.0})
        assert grad > 0 and all(math.isfinite(v) for v in logs.values())
    # the score depends on both layers: its gradient on the concatenated activations is nonzero in each half
    hidden, _ = _hidden_and_logits(model, layer, input_ids=batch["h_ids"], attention_mask=batch["h_attn"])
    hidden.retain_grad()
    hinge_flag_loss(reader.score(hidden, batch["h_targetids"], batch["h_attn"]), 100.0).sum().backward()
    assert hidden.grad[..., :16].abs().sum() > 0 and hidden.grad[..., 16:].abs().sum() > 0
    labelled = {"d_ids": batch["h_ids"], "d_attn": batch["h_attn"], "d_targetids": batch["h_targetids"],
                "label": torch.ones(2, dtype=torch.long)}
    embeds = model.get_input_embeddings()(batch["h_ids"]).detach()
    opt = torch.optim.Adam(reader.parameters(), lr=1e-2)
    assert math.isfinite(probe_step(model, reader, opt, layer, embeds, batch, labelled))
