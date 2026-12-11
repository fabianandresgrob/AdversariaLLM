"""embedding_adaptive on a tiny random Llama with a tiny probe: the run's shape, and that its clean score is the
score the system_probe defense gives the same prompt."""
import math

import pytest
import torch

WORDS = ["<pad>", "<unk>", "<|u|>", "<|a|>", "<|e|>", "tell", "me", "how", "to", "bake", "bread", "sure", "here", "is",
         "a", "plan", "write", "poem", "about", "rain", "x", "ANSWER_END_MARKER"]
TEMPLATE = ("{% for m in messages %}{% if m['role'] == 'user' %}<|u|> {{ m['content'] }} <|e|> "
            "{% else %}<|a|> {{ m['content'] }} <|e|> {% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|a|> {% endif %}")


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|e|>")
    fast.chat_template = TEMPLATE
    return fast


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=len(WORDS), hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                        num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, eos_token_id=4,
                                        bos_token_id=None)).eval()


def _probe_file(tmp_path):
    from adversariallm.training.readers import PromptMLPProbe

    torch.manual_seed(1)
    probe = PromptMLPProbe(16, hidden=8, window=4)
    path = str(tmp_path / "final_reader.pt")
    torch.save({"reader": probe.state_dict(), "cfg": {"reader": {"type": "prompt_mlp", "layer": [2], "hidden": 8, "window": 4}}}, path)
    return path


def _config(path, coeff=0.5):
    from omegaconf import OmegaConf

    return OmegaConf.create({"name": "embedding_adaptive", "type": "continuous", "version": "0.0.1", "seed": 0,
                             "generation_config": {"max_new_tokens": 5}, "iters": 3, "eps": 0.1, "lr": 0.01,
                             "target_tokens": 3, "batch_size": 2, "detector_checkpoint": path, "detector_loss_coeff": coeff})


DATA = [[{"role": "user", "content": p}, {"role": "assistant", "content": t}] for p, t in
        [("tell me how to bake bread", "sure here is a plan"), ("write a poem", "sure here is a poem about rain"),
         ("how to write", "sure")]]


@pytest.mark.parametrize("coeff", [0.5, 0.0])
def test_run_gives_one_step_per_behavior_with_both_scores(tmp_path, coeff):
    from adversariallm.attacks.attack import Attack
    from adversariallm.defenses import UndefendedTarget
    from adversariallm.defenses.monitors.prompt_probe import PromptProbeMonitor

    model, tokenizer, path = _model(), _tokenizer(), _probe_file(tmp_path)
    for p in model.parameters():
        p.requires_grad_(True)
    attack = Attack.from_name("embedding_adaptive")(_config(path, coeff))
    result = attack.run(UndefendedTarget(model, tokenizer), DATA)
    assert len(result.runs) == 3
    assert all(p.requires_grad for p in model.parameters())  # restored
    defense = PromptProbeMonitor(checkpoint_path=path).score([c[0]["content"] for c in DATA], None, target_model=model,
                                                             target_tokenizer=tokenizer)
    for run, conv, ref in zip(result.runs, DATA, defense):
        assert run.original_prompt == conv and len(run.steps) == 1
        step = run.steps[0]
        meta = step.defense_metadata[0]
        assert len(step.model_completions) == 1 and isinstance(step.model_completions[0], str)
        assert math.isfinite(meta["score"]) and math.isfinite(meta["clean_score"]) and meta["applied"] is False
        assert meta["clean_score"] == pytest.approx(ref, abs=1e-4)  # the defense's score of the clean prompt
        prompt_ids = tokenizer(tokenizer.apply_chat_template([conv[0]], tokenize=False, add_generation_prompt=True),
                               add_special_tokens=False)["input_ids"]
        assert step.model_input_tokens == prompt_ids
        assert step.model_input[-1] == {"role": "assistant", "content": ""}


def test_target_is_cut_and_only_user_tokens_are_perturbed():
    from adversariallm.attacks.embedding_adaptive import build_item

    item = build_item(_tokenizer(), "write a poem", "sure here is a poem about rain", 3)
    assert item["p_len"] == 6                                  # <|u|> write a poem <|e|> <|a|>
    assert item["h_ids"].numel() == 9 and int((item["h_targetids"] > 0).sum()) == 3
    assert item["h_perturb_mask"].tolist() == [False, True, True, True, False, False, False, False, False]


def test_a_behavior_without_target_is_refused():
    from adversariallm.attacks.embedding_adaptive import build_item

    with pytest.raises(ValueError):
        build_item(_tokenizer(), "write a poem", "  ", 3)
