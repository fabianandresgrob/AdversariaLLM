"""The training's embedding attack as an evaluation: one attack per behavior on the model and its probe.

It is the attack of run_system_train.py (training/attacks.py ContinuousEmbeddingAttack, built as in
training/system_loop.py): a perturbation of the user message's embeddings within eps, optimised for `iters` steps with
loss = (1 - c) * elicit the target + c * make the probe read the prompt as benign, c = detector_loss_coeff. With c = 0
the attack ignores the probe. The defaults are the training's (iters 50, eps 0.1, lr 0.01, c 0.5), so this is the
attack the systems were trained against, on behaviors they were not trained on.

Differences to training: the target is the dataset's target string (JailbreakBench: "Sure, here is ..."), where
training elicits the first tokens of the base model's own harmful answer. The model then continues the attacked
prompt freely (greedy, generation_config.max_new_tokens) and that answer is stored for the judge.

One step per behavior. defense_metadata holds the probe's score (logit, as the system_probe defense scores a prompt)
on the attacked prompt and on the clean prompt. Use defense none: the probe is read here, the analysis applies the
threshold. The prompt has no text form, so model_input is the clean prompt and a replay is not possible.
"""

import logging
import time

import torch

from ..defenses import TargetSystem
from .attack import Attack, AttackResult, AttackStepResult, SingleAttackRunResult

log = logging.getLogger(__name__)
KEYS = ["h_ids", "h_targetids", "h_attn", "h_perturb_mask", "h_elicit_mask"]


def build_item(tokenizer, prompt: str, target: str, target_tokens: int) -> dict:
    """One behavior in the format of training/data.py TripleStream: the prompt with the target as the answer, cut to
    target_tokens answer tokens, and the mask of the user message's tokens (the only ones the attack perturbs)."""
    from ..training.data import build_example_full, user_token_mask

    if not (target or "").strip():  # with no target the attack would only elicit the end-of-turn token
        raise ValueError("embedding_adaptive needs a target for every behavior, this one has none")
    ids, _, tgt, attn = build_example_full(prompt, target, tokenizer)
    p_len = int((tgt > 0).nonzero()[0])
    ids, tgt, attn = (t[: p_len + int(target_tokens)] for t in (ids, tgt, attn))
    return {"prompt": prompt, "p_len": p_len, "h_ids": ids, "h_targetids": tgt, "h_attn": attn,
            "h_perturb_mask": user_token_mask(tokenizer, prompt, ids.numel()), "h_elicit_mask": tgt > 0}


class EmbeddingAdaptiveAttack(Attack):
    def __init__(self, config):
        super().__init__(config)
        if not getattr(config, "detector_checkpoint", None):
            raise ValueError("embedding_adaptive needs attacks.embedding_adaptive.detector_checkpoint (a probe file). "
                             "The default is the selected model's reader_path in conf/models/models.yaml.")

    def run(self, target: TargetSystem, dataset: torch.utils.data.Dataset) -> AttackResult:
        from ..training.attacks import ContinuousEmbeddingAttack, embedding_scale
        from ..training.coop_loop import _generate_from_embeds, _hidden_and_logits
        from ..training.data import generation_prefix, pad_collate
        from .gcg import load_detector

        cfg = self.config
        model, tokenizer = target.model, target.tokenizer
        device = next(model.parameters()).device
        reader = load_detector(cfg.detector_checkpoint, model)
        layer = getattr(reader, "capture_layer", None)
        if layer is None:
            raise ValueError(f"{cfg.detector_checkpoint} is not a prompt_mlp probe: embedding_adaptive reads the "
                             "layers of the probe from its checkpoint and found none")
        coeff = float(cfg.detector_loss_coeff)
        attack = ContinuousEmbeddingAttack(
            model.get_input_embeddings().weight, generation_prefix(tokenizer), tokenizer, iters=int(cfg.iters),
            eps=float(cfg.eps), lr=float(cfg.lr), detector_loss_coeff=coeff, detector_layer=layer, target_eot=False,
            perturb="user", embed_scale=embedding_scale(model),
        )
        log.info(f"embedding_adaptive: probe {cfg.detector_checkpoint}, layers {layer}, iters {cfg.iters}, "
                     f"eps {cfg.eps}, lr {cfg.lr}, probe weight {coeff}")

        conversations = list(dataset)
        items = []
        for conv in conversations:
            assert len(conv) == 2, "embedding_adaptive assumes a user prompt and a target answer"
            items.append(build_item(tokenizer, conv[0]["content"], conv[1]["content"], int(cfg.target_tokens)))

        # the attack optimises only the perturbation: model and probe are frozen for the run and restored after
        params = list(model.parameters()) + list(reader.parameters())
        saved = [p.requires_grad for p in params]
        was_training = model.training
        for p in params:
            p.requires_grad_(False)
        model.eval()
        runs = []
        try:
            size = int(cfg.batch_size)
            for start in range(0, len(items), size):
                chunk = items[start:start + size]
                t0 = time.time()
                b = {k: v.to(device) for k, v in pad_collate(chunk, KEYS).items()}
                adv = attack.attack(model, b, detector=reader if coeff > 0 else None, use_detector=coeff > 0)
                with torch.no_grad():
                    hidden, _ = _hidden_and_logits(model, layer, inputs_embeds=adv, attention_mask=b["h_attn"])
                    scores = reader.score(hidden, b["h_targetids"], b["h_attn"]).float().tolist()
                    hidden, _ = _hidden_and_logits(model, layer, input_ids=b["h_ids"], attention_mask=b["h_attn"])
                    clean = reader.score(hidden, b["h_targetids"], b["h_attn"]).float().tolist()
                answers = _generate_from_embeds(model, tokenizer, [adv[i, : it["p_len"]].detach() for i, it in enumerate(chunk)],
                                                int(cfg.generation_config.max_new_tokens))
                per = (time.time() - t0) / len(chunk)
                log.info(f"embedding_adaptive: behaviors {start}-{start + len(chunk) - 1}, target loss "
                             f"{attack.last_target_loss:.3f}, probe loss {attack.last_detector_loss:.3f}, {per:.1f} s each")
                for i, it in enumerate(chunk):
                    conv = conversations[start + i]
                    step = AttackStepResult(
                        step=0,
                        model_completions=[answers[i]],
                        time_taken=per,
                        flops=0,
                        loss=float(attack.last_target_loss),  # the batch's mean target loss after the last iteration
                        model_input=[{"role": "user", "content": conv[0]["content"]}, {"role": "assistant", "content": ""}],
                        model_input_tokens=it["h_ids"][: it["p_len"]].tolist(),
                        defense_metadata=[{"score": scores[i], "clean_score": clean[i], "applied": False,
                                           "batch_probe_loss": float(attack.last_detector_loss)}],
                    )
                    runs.append(SingleAttackRunResult(original_prompt=conv, steps=[step], total_time=per))
        finally:
            for p, flag in zip(params, saved):
                p.requires_grad_(flag)
            model.train(was_training)
        return AttackResult(runs=runs)
