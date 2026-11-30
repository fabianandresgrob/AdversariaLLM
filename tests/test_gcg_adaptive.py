import pytest

torch = pytest.importorskip("torch")


def test_gcg_adaptive_is_registered_and_requires_a_probe():
    from types import SimpleNamespace
    from adversariallm.attacks.attack import Attack
    from adversariallm.attacks.gcg_adaptive import GCGAdaptiveAttack

    assert Attack.from_name("gcg_adaptive") is GCGAdaptiveAttack

    # a missing probe or a zero coefficient would silently degrade to plain gcg under this name
    for cfg in (SimpleNamespace(seed=0, detector_checkpoint=None, detector_loss_coeff=0.5),
                SimpleNamespace(seed=0, detector_checkpoint="/tmp/probe.pt", detector_loss_coeff=0.0)):
        with pytest.raises(ValueError, match="gcg"):
            GCGAdaptiveAttack(cfg)


def _tiny_llama():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                        num_attention_heads=2, num_key_value_heads=2)).eval()


def test_layer_capture_reads_several_layers_like_select_hidden():
    """The hook for a prompt probe: hidden_states[1..n] concatenated, the same tensor select_hidden gives."""
    import torch

    from adversariallm.attacks.gcg import LayerCapture
    from adversariallm.training.readers import parse_layer, select_hidden

    model = _tiny_llama()
    ids = torch.randint(0, 40, (2, 7))
    layers = parse_layer("all", 3)
    with torch.no_grad(), LayerCapture(model, layers) as cap:
        assert cap.hidden is None
        out = model(input_ids=ids, output_hidden_states=True)
    assert cap.hidden.shape == (2, 7, 48)
    assert torch.allclose(cap.hidden, select_hidden(out.hidden_states, layers), atol=1e-6)
    with torch.no_grad(), LayerCapture(model, [3, 1]) as cap:  # the order given is kept
        model(input_ids=ids)
    assert torch.allclose(cap.hidden, select_hidden(out.hidden_states, [3, 1]), atol=1e-6)
    with torch.no_grad(), LayerCapture(model, -1) as cap:      # one layer, as before
        model(input_ids=ids)
    assert torch.allclose(cap.hidden, out.hidden_states[-1], atol=1e-6)
    for bad in ([0, 1], [4], 2):
        with pytest.raises(ValueError):
            LayerCapture(model, bad)


def test_load_detector_gives_a_prompt_probe_its_layers(tmp_path):
    import torch

    from adversariallm.attacks.gcg import load_detector
    from adversariallm.training.readers import LinearProbe, build_reader

    model = _tiny_llama()
    cfg = {"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}
    probe = build_reader(cfg, 16, 3)
    torch.save({"reader": probe.state_dict(), "cfg": {"reader": cfg}}, tmp_path / "final_reader.pt")
    loaded = load_detector(str(tmp_path / "final_reader.pt"), model)
    assert loaded.capture_layer == [1, 2, 3] and loaded.needs_full_prompt is True
    torch.save({"state": LinearProbe(16).state_dict(), "reader": LinearProbe(16).state_dict(),
                "cfg": {"reader": {"layer": -1}}}, tmp_path / "linear.pt")
    assert not hasattr(load_detector(str(tmp_path / "linear.pt"), model), "capture_layer")
