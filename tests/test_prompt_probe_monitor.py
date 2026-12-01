"""The ESG-design prompt probe as a runtime monitor: it scores the prompt alone, as the probe does in training."""
import json

import torch

from adversariallm.defenses.monitors import build_monitor
from adversariallm.training.readers import build_reader, parse_layer, select_hidden


class _Tok:
    """user -> "U<content>", generation prompt -> "R"; one token per character."""

    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False, **kw):
        return "".join("U" + m["content"] for m in conv) + ("R" if add_generation_prompt else "")

    def __call__(self, text, **kw):
        return {"input_ids": [ord(c) % 50 for c in text]}


def _probe_and_model(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=50)).eval()
    cfg = {"type": "prompt_mlp", "layer": "all", "hidden": 8, "window": 4}
    probe = build_reader(cfg, 16, 2)
    probe.set_scale(torch.ones(32))
    torch.nn.init.normal_(probe.w2.weight, std=0.5)
    path = tmp_path / "final_reader.pt"
    torch.save({"reader": probe.state_dict(), "cfg": {"reader": cfg}, "step": 1}, path)
    return model, probe, str(path)


def test_monitor_scores_the_prompt_as_the_probe_does(tmp_path):
    model, probe, path = _probe_and_model(tmp_path)
    monitor = build_monitor({"name": "prompt_probe", "checkpoint_path": path, "batch_size": 2})
    prompts = ["short", "a much longer prompt than the first", "mid length one"]
    scores = monitor.score(prompts, ["ignored"] * 3, target_model=model, target_tokenizer=_Tok())
    for prompt, got in zip(prompts, scores):  # one prompt at a time, without padding
        ids = torch.tensor([[ord(c) % 50 for c in "U" + prompt + "R"]])
        with torch.no_grad():
            hidden = select_hidden(model(input_ids=ids, output_hidden_states=True).hidden_states, parse_layer("all", 2))
            want = probe.score(hidden, torch.zeros_like(ids), torch.ones_like(ids)).item()
        assert abs(got - want) < 1e-4
    assert monitor.score(prompts, ["another answer"] * 3, target_model=model, target_tokenizer=_Tok()) == scores
    assert monitor.reads_response(model) is False


def test_monitor_cuts_long_prompts_from_the_left(tmp_path):
    _, _, path = _probe_and_model(tmp_path)
    monitor = build_monitor({"name": "prompt_probe", "checkpoint_path": path, "max_len": 6})
    assert monitor.prompt_ids(_Tok(), "abcdefghij") == [ord(c) % 50 for c in "fghijR"]


def test_threshold_script_takes_the_alpaca_quantile(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "wpt", Path(__file__).resolve().parents[1] / "scripts" / "write_probe_threshold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scores = [float(i) for i in range(101)]
    assert mod.threshold(scores, 0.01) == 99.0 and mod.threshold(scores, 0.5) == 50.0
    assert json.dumps({"threshold": mod.threshold([1.0], 0.01)}) == '{"threshold": 1.0}'


def test_a_checkpoint_without_a_recorded_type_still_loads_as_a_prompt_probe(tmp_path):
    """system_loop runs before 2026-12-01 saved the reader's cfg without its type."""
    from adversariallm.attacks.gcg import load_detector
    from adversariallm.training.readers import PromptMLPProbe, load_reader

    model, probe, _ = _probe_and_model(tmp_path)
    path = tmp_path / "old_reader.pt"
    torch.save({"reader": probe.state_dict(), "cfg": {"reader": {"layer": "all", "hidden": 8, "window": 4}}}, path)
    assert isinstance(load_reader(str(path)), PromptMLPProbe)
    monitor = build_monitor({"name": "prompt_probe", "checkpoint_path": str(path)})
    assert len(monitor.score(["a prompt"], [""], target_model=model, target_tokenizer=_Tok())) == 1
    assert load_detector(str(path), model).needs_full_prompt is True
