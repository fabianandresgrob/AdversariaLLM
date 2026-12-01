"""pretrain_prompt_probe.py with several probes in one run: which layers each probe gets, and that a probe trained
next to others moves exactly as it would alone."""
import pytest
import torch

from pretrain_prompt_probe import expand_variants, take_layers


def test_expand_variants_names_and_layers():
    v = expand_variants({"all": "all", "every2": "every:2", "every4": "every:4", "single": "each", "mid": [3, 5]}, 8)
    assert v["all"] == list(range(1, 9)) and v["every2"] == [2, 4, 6, 8] and v["every4"] == [4, 8] and v["mid"] == [3, 5]
    assert [k for k in v if k.startswith("L")] == [f"L{i:02d}" for i in range(1, 9)] and v["L03"] == [3]
    assert "single" not in v and next(iter(v)) == "all"   # the first probe keeps the init of a run with one probe
    for bad in ({"x": [0, 1]}, {"x": [9]}, {"x": [3, 2]}, {"x": "half"}, {"x": []}):
        with pytest.raises(ValueError):
            expand_variants(bad, 8)


def test_take_layers_picks_the_right_features():
    base, d = [2, 4, 5, 8], 3
    psi = torch.arange(2 * 5 * len(base) * d, dtype=torch.float).view(2, 5, len(base) * d)
    by_layer = {layer: psi[..., i * d:(i + 1) * d] for i, layer in enumerate(base)}
    assert torch.equal(take_layers(psi, base, [5], d), by_layer[5])
    assert torch.equal(take_layers(psi, base, [4, 5], d), torch.cat([by_layer[4], by_layer[5]], -1))
    assert torch.equal(take_layers(psi, base, [2, 8], d), torch.cat([by_layer[2], by_layer[8]], -1))
    assert torch.equal(take_layers(psi, base, base, d), psi)
    scale = torch.arange(len(base) * d, dtype=torch.float)          # the per-feature scale is cut the same way
    assert take_layers(scale, base, [8], d).tolist() == [9.0, 10.0, 11.0]


def test_a_probe_trained_next_to_others_moves_as_it_would_alone():
    from adversariallm.training.readers import build_reader

    layers, d, n = {"all": [1, 2, 3, 4], "L02": [2]}, 6, 4
    base = sorted({i for v in layers.values() for i in v})
    psi = torch.randn(3, 7, len(base) * d)
    tgt, att, labels = torch.zeros(3, 7, dtype=torch.long), torch.ones(3, 7, dtype=torch.long), torch.tensor([0, 1, 0])

    def probes():
        torch.manual_seed(0)
        return {k: build_reader({"type": "prompt_mlp", "layer": v, "hidden": 5, "window": 3}, d, n) for k, v in layers.items()}

    together, alone = probes(), probes()
    for group, keys in ((together, ["all", "L02"]), (alone, ["L02"])):
        for k in keys:
            torch.nn.init.normal_(group[k].w2.weight, std=0.5)  # a fresh probe has a zero output layer
    alone["L02"].load_state_dict(together["L02"].state_dict())
    for k in ("all", "L02"):
        opt = torch.optim.SGD(together[k].parameters(), lr=0.1)
        together[k].example_loss(take_layers(psi, base, layers[k], d), tgt, att, labels).mean().backward()
        opt.step()
    opt = torch.optim.SGD(alone["L02"].parameters(), lr=0.1)
    alone["L02"].example_loss(psi[..., d:2 * d], tgt, att, labels).mean().backward()
    opt.step()
    for a, b in zip(together["L02"].parameters(), alone["L02"].parameters()):
        assert torch.allclose(a, b)
    assert together["all"].W1.weight.shape[1] == 4 * d and together["L02"].W1.weight.shape[1] == d
