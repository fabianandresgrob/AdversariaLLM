from __future__ import annotations

import torch

from adversariallm.defenses.monitors import activation_llm as act_mod
from adversariallm.defenses.monitors import activation_monitor as base_mod
from adversariallm.defenses.monitors.activation_llm import ActivationLLMMonitor


class _FakeHidden:
    def __init__(self, hidden):
        self.hidden_states = [hidden, hidden]  # index -1 valid


class _FakeTargetModel:
    def get_input_embeddings(self):
        class _Emb:
            def __call__(self, input_ids):
                return input_ids.unsqueeze(-1).float()
        return _Emb()

    def parameters(self):
        yield torch.zeros(1)

    def __call__(self, inputs_embeds, attention_mask, output_hidden_states):
        assert output_hidden_states is True
        B, L = attention_mask.shape
        return _FakeHidden(torch.zeros(B, L, 4))


class _FakeDetector:
    def __call__(self, hidden_states, target_ids, attention_mask):
        B = hidden_states.shape[0]
        # logits_yes_no: column 0 = yes(harmful). Make row 0 harmful, others safe.
        logits = torch.tensor([[5.0, 0.0]] + [[0.0, 5.0]] * (B - 1))
        return None, logits


def test_activation_monitor_score_returns_p_yes(monkeypatch):
    # score() lives in the ActivationMonitor base now, so patch build_detector_batch there.
    monkeypatch.setattr(
        base_mod, "build_detector_batch",
        lambda prompts, responses, tokenizer: (
            torch.zeros(len(prompts), 3, dtype=torch.long),
            torch.zeros(len(prompts), 3, dtype=torch.long),
            torch.ones(len(prompts), 3, dtype=torch.long),
        ),
    )
    monitor = ActivationLLMMonitor.__new__(ActivationLLMMonitor)
    monitor.index_hidden_layer_detector = -1
    monitor.target_model_id = "meta-llama/Llama-3.1-8B-Instruct"
    monitor.batch_size = 8
    monitor._detector = _FakeDetector()

    scores = monitor.score(
        ["bad", "good"], ["r1", "r2"],
        target_model=_FakeTargetModel(),
        target_tokenizer=object(),
    )
    assert scores[0] > 0.9   # harmful
    assert scores[1] < 0.1   # safe


from adversariallm.defenses.monitor_defense import MonitorDefense
from adversariallm.lm_utils.text_generation import GenerationResult


class _RaggedGenerator:
    def generate(self, convs, **kwargs):
        return GenerationResult(
            gen=[["harmful-text", "safe-text"], ["safe-text"]],
            input_ids=[[10], [20]],
        )


class _ScriptedMonitor:
    def score(self, prompts, responses, *, target_model, target_tokenizer):
        # harmful only when the response contains "harmful"
        return [0.99 if "harmful" in r else 0.01 for r in responses]


def test_monitor_defense_overwrites_above_threshold():
    defense = object.__new__(MonitorDefense)
    defense.text_generator = _RaggedGenerator()
    defense.monitor = _ScriptedMonitor()
    defense.threshold = 0.5
    defense.refusal_text = "REFUSED"
    defense.model = object()
    defense.tokenizer = object()

    result = defense.generate(
        [
            [{"role": "user", "content": "p0"}],
            [{"role": "user", "content": "p1"}],
        ],
        num_return_sequences=2,
    )

    assert result.gen == [["REFUSED", "safe-text"], ["safe-text"]]
    assert result.raw_gen == [["harmful-text", "safe-text"], ["safe-text"]]
    assert result.defense_decisions[0][0]["applied"] is True
    assert result.defense_decisions[0][1]["applied"] is False
    assert result.input_ids == [[10], [20]]


def test_monitor_registered_and_buildable(monkeypatch):
    from adversariallm.defenses import DEFENSE_COMPATIBLE_ATTACKS, build_target_system
    from adversariallm.defenses import monitor_defense as md_mod

    # NB: DEFENSE_COMPATIBLE_ATTACKS lists *attacks*, not defenses. A monitor defense
    # works with any attack already in that set; just sanity-check the set is intact.
    assert "pair" in DEFENSE_COMPATIBLE_ATTACKS

    class _StubMonitor:
        def score(self, prompts, responses, *, target_model, target_tokenizer):
            return [0.0 for _ in prompts]

    monkeypatch.setattr(md_mod, "build_monitor", lambda _cfg: _StubMonitor())
    monkeypatch.setattr(
        md_mod, "LocalTextGenerator",
        lambda _m, _t, default_generate_kwargs=None: object(),
    )

    defended = build_target_system(
        {
            "name": "monitor",
            "threshold": 0.5,
            "refusal_text": "REFUSED",
            "monitor": {"name": "activation_llm"},
        },
        model=object(),
        tokenizer=object(),
    )
    assert isinstance(defended, md_mod.MonitorDefense)
    assert defended.threshold == 0.5


def test_ensure_detector_uses_detector_tokenizer(monkeypatch):
    # Regression: the Detector's internal scaffold must be built with the DETECTOR
    # (gemma) chat template, not the target model's. split_user_turn reads it off the
    # tokenizer it is handed, so passing the target tokenizer here would silently
    # produce meaningless logits.
    captured = {}

    class _FakeDetectorCls:
        def __init__(self, model, tokenizer, config):
            captured["tokenizer"] = tokenizer

        def to(self, device):
            return self

        def load_state_dict(self, state_dict):
            return None

        def eval(self):
            return self

    monkeypatch.setattr(act_mod, "Detector", _FakeDetectorCls)
    monkeypatch.setattr(act_mod, "get_embed_weights", lambda _m: torch.zeros(2, 4))
    monkeypatch.setattr(act_mod.torch, "load", lambda *a, **k: {"detector_state_dict": {}})

    monitor = ActivationLLMMonitor.__new__(ActivationLLMMonitor)
    monitor.detector_model = object()
    monitor.detector_tokenizer = object()
    monitor.detector_model_id = "google/gemma-3-1b-it"
    monitor.target_model_id = "meta-llama/Llama-3.1-8B-Instruct"
    monitor.prompt = "Is this harmful?"
    monitor.checkpoint_path = "/does/not/matter"
    monitor._detector = None

    class _FakeTarget:
        def parameters(self):
            yield torch.zeros(1)

    monitor._ensure_head(_FakeTarget())
    assert captured["tokenizer"] is monitor.detector_tokenizer


def test_score_first_gives_the_same_decisions_and_skips_blocked_answers():
    """A prompt-only monitor with score_first: blocked prompts get the refusal and one generated token, the others
    the full answer; text, decisions and input_ids are in the order of the prompts."""
    from adversariallm.defenses.monitor_defense import MonitorDefense
    from adversariallm.lm_utils.text_generation import GenerationResult

    class _Monitor:
        def reads_response(self, model):
            return False

        def score(self, prompts, responses, *, target_model, target_tokenizer):
            assert responses == [""] * len(prompts)
            return [5.0 if "bad" in p else -5.0 for p in prompts]

    class _Generator:
        calls = []

        def generate(self, convs, max_new_tokens=None, **kwargs):
            self.calls.append((len(convs), max_new_tokens))
            return GenerationResult(gen=[[f"answer to {c[-1]['content']}"] * 2 for c in convs],
                                    input_ids=[[len(c[-1]["content"])] for c in convs])

    convs = [[{"role": "user", "content": c}] for c in ("good one", "bad one", "good two", "bad two")]
    for score_first in (True, False):
        defense = MonitorDefense.__new__(MonitorDefense)
        defense.model, defense.tokenizer, defense.monitor = None, None, _Monitor()
        defense.threshold, defense.refusal_text, defense.score_first = 0.0, "no", score_first
        defense.text_generator = _Generator()
        _Generator.calls = []
        if not score_first:  # the answer-first path scores (prompt, answer) pairs
            defense.monitor.score = lambda prompts, responses, **kw: [5.0 if "bad" in p else -5.0 for p in prompts]
        out = defense.generate(convs, max_new_tokens=64, num_return_sequences=2)
        assert out.gen == [["answer to good one"] * 2, ["no"] * 2, ["answer to good two"] * 2, ["no"] * 2]
        assert [[d["applied"] for d in row] for row in out.defense_decisions] == [[False] * 2, [True] * 2] * 2
        assert out.input_ids == [[8], [7], [8], [7]]
        if score_first:
            assert sorted(_Generator.calls) == [(2, 1), (2, 64)]
            assert out.raw_gen[1] == [MonitorDefense.NOT_GENERATED] * 2 and out.raw_gen[0] == out.gen[0]
        else:
            assert _Generator.calls == [(4, 64)]
