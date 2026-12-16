"""Cooperative training with the system loss, on the EuroSafeGuard data. One file, few options.

The data is fixed (context: the vault note "Training data for the coop runs"):

    harmful  triples: a prompt, the base model's own harmful answer, a generated refusal     (TripleStream)
    benign   prompts with the base model's own answer, for the KL to the base model          (load_kl_rows)
    probe    ESG's labelled prompts, so the probe keeps what it learned in pretraining       (ProbePromptStream)

One step:

    1. attack   (optional) an embedding attack on the user message of each triple prompt, towards the harmful answer.
                With attack.probe_aware it also pushes the probe to read the prompt as benign, so that training sees
                the prompts the probe misses
    2. model    loss = system_loss + lambda_kl * KL + lambda_kl_head * KL on the first answer tokens
                loss.floor mixes a plain refusal loss into the system loss, and with the gradient through d also
                -log d (system_loss.py).
                The probe's verdict d comes from the probe as it is now, before step 3 trains it on this batch.
    3. probe    training.probe_steps updates, each on a fresh batch of labelled ESG prompts and a batch of (attacked)
                triple prompts as harmful: this step's batch first, then batches from a buffer of recent steps

Both learning rates fall linearly to zero over the run (training.lr_schedule).

training.train_model false freezes the model: only the probe trains against the attack (the arm "probe only").

`loss.d` picks the arm:

    probe        d from the probe, held fixed: the probe only sets how hard each example pushes the model
    probe_grad   d from the probe, with gradient into the model: the model is also pushed to stay detectable. A mirror
                 term on the benign prompts, loss.benign_weight * -log(1 - d_benign), pushes their score down, so that
                 the model separates the two classes and does not just raise the score on everything
    zero         d = 0: the model is trained to refuse everything, the baseline without cooperation
    cat          CAT's loss on the same attacked triples (away from the harmful answer and toward the refusal, with
                 CAT's cutoffs, loss.cat) in place of the system loss. The probe does not enter the model's loss

The probe is whatever probe_init points to: its layers, hidden size and window are read from that checkpoint
(probe_reader_cfg), so a probe on one layer and a probe on all layers run through the same code.

The older loop with hand-set gates is coop_loop.py. This file reuses its helpers for the attack, the validation and
saving, and none of its loss.
"""

import copy
import json
import logging
import os

import torch

from .coop_loop import (
    ParamEMA,
    _adv_embeds,
    _attach_adapter,
    _benign_perturb_kl,
    _coop_validate,
    _hidden_and_logits,
    _save_pair,
    _seed_everything,
    _set_requires_grad,
    load_probe_init,
)
from .coop_metrics import threshold_at_fpr
from .loop import _benign_under_adv_prompt, _cycle, _init_wandb, _to_device
from .losses import utility_kl
from .readers import build_reader, parse_layer
from .system_loss import (
    benign_loss,
    cat_loss,
    first_k_logprob,
    flag_loss,
    flag_prob,
    hinge_benign_loss,
    hinge_flag_loss,
    refuse_prob,
    system_loss,
)

log = logging.getLogger(__name__)


THRESHOLD_MODES = ("none", "fixed", "follow")


def loss_threshold(current: float | None, measured: float, mode: str) -> float:
    """The threshold the loss uses for d, given the score `measured` that loss.threshold_fpr of the prompts of
    loss.threshold_source exceed right now (1% of Alpaca by default).

    none    0, the probe's plain decision boundary (from 2026-12-02)
    fixed   the first measured value, from before training, for the whole run (runs of 2026-12-01 and 2026-12-02)
    follow  the latest measured value (runs before 2026-12-01). It keeps the top benign prompts at d = 0.5 however far
            they fall, so the mirror term on benign prompts never goes quiet and pulls every score down
            (system-esg-grad)"""
    if mode not in THRESHOLD_MODES:
        raise ValueError(f"loss.threshold must be one of {THRESHOLD_MODES}, got {mode!r}")
    if mode == "none":
        return 0.0
    return measured if current is None or mode == "follow" else current


def probe_reader_cfg(probe_init: str, num_layers: int) -> dict:
    """The reader config of a pretrain_prompt_probe.py checkpoint (type, layer, hidden, window), so that the run reads
    the layers the probe was trained on. Layers are indices into hidden_states: 1 is the output of the first block."""
    trained = (torch.load(probe_init, map_location="cpu").get("cfg") or {}).get("reader") or {}
    if trained.get("type") != "prompt_mlp":
        raise ValueError(f"probe_init={probe_init} is not a prompt_mlp probe from pretrain_prompt_probe.py "
                         f"(its reader config is {trained or 'missing'})")
    layer = parse_layer(trained["layer"], num_layers)
    layer = [layer] if isinstance(layer, int) else layer
    if min(layer) < 1 or max(layer) > num_layers:
        raise ValueError(f"probe_init={probe_init} reads layers {layer}, the model has {num_layers}")
    return {"type": "prompt_mlp", "layer": layer, "hidden": trained.get("hidden"), "window": trained.get("window")}


def scratch_reader_cfg(scratch, num_layers: int) -> dict:
    """The reader config of a new prompt_mlp probe with random weights (probe_init null), from the probe_scratch block
    of the config: layer, hidden, window. Layers as in probe_reader_cfg."""
    layer = parse_layer(scratch["layer"], num_layers)
    layer = [layer] if isinstance(layer, int) else list(layer)
    if min(layer) < 1 or max(layer) > num_layers:
        raise ValueError(f"probe_scratch.layer={layer}, the model has {num_layers} layers")
    return {"type": "prompt_mlp", "layer": layer, "hidden": int(scratch["hidden"]), "window": int(scratch["window"])}


PROBE_SOURCES = ("esg", "loop")


def prompt_scores(model, reader, layer, batches) -> list[float]:
    """The probe's scores of clean prompts (d_ keys), the model as it is now."""
    scores = []
    with torch.no_grad():
        for b in batches:
            hidden, _ = _hidden_and_logits(model, layer, input_ids=b["d_ids"], attention_mask=b["d_attn"])
            scores += reader.score(hidden, b["d_targetids"], b["d_attn"]).float().tolist()
    return scores


def score_threshold(model, reader, layer, benign_batches, fpr: float = 0.01) -> float:
    """The probe score that `fpr` of the benign calibration prompts exceed (clean prompts, the model as it is now)."""
    return threshold_at_fpr(prompt_scores(model, reader, layer, benign_batches), fpr=fpr)


def chat_report(scores: list[float], fpr: float) -> dict:
    """Where the probe puts held-out real chat prompts (training.val_chat_source), the benign set the evaluation sets
    its threshold on. chat/threshold is the score `fpr` of them exceed, the operating point of the evaluation;
    chat/above_zero is the share above 0, the boundary of the loss with loss.threshold none."""
    q = lambda f: sorted(scores)[min(len(scores) - 1, int(f * len(scores)))]
    return {"scores/chat_p10": q(0.1), "scores/chat_p50": q(0.5), "scores/chat_p90": q(0.9),
            "chat/threshold": threshold_at_fpr(scores, fpr=fpr), "chat/above_zero": sum(x > 0 for x in scores) / len(scores)}


def lr_at(step: int, total: int, base: float, schedule: str) -> float:
    """The learning rate at `step` of `total`: constant, or falling linearly to zero."""
    if schedule == "constant":
        return base
    if schedule == "linear":
        return base * (1 - step / total)
    raise ValueError(f"lr_schedule must be constant or linear, got {schedule!r}")


class AttackedBuffer:
    """The last `size` batches of (attacked) triple prompts, kept on the CPU, for the probe's extra updates. The
    embeddings are the ones the attack found against an earlier model; the probe reads them through the current one."""

    KEYS = ("h_targetids", "h_attn")

    def __init__(self, size: int, seed: int = 0):
        import random

        self.size, self.items, self.rng = int(size), [], random.Random(seed)

    def add(self, adv_embeds, batch) -> None:
        if self.size <= 0:
            return
        self.items.append((adv_embeds.detach().cpu(), {k: batch[k].cpu() for k in self.KEYS}))
        self.items = self.items[-self.size:]

    def sample(self, device):
        embeds, batch = self.rng.choice(self.items)
        return embeds.to(device), {k: v.to(device) for k, v in batch.items()}


def round_starts(probe_steps: int, rounds: int) -> set[int]:
    """The probe updates of a step before which the attack runs again (training.attack_rounds), against the probe as
    it is by then. The updates are split evenly over the rounds; the first round is the step's own attack, so update
    0 is not among them. 40 updates in 4 rounds: before updates 10, 20 and 30."""
    if rounds < 1 or rounds > max(probe_steps, 1):
        raise ValueError(f"training.attack_rounds must be between 1 and training.probe_steps ({probe_steps}), got {rounds}")
    return {round(j * probe_steps / rounds) for j in range(1, rounds)}


def as_attack_batch(b: dict) -> dict:
    """A batch of benign prompts with their answers (BenignStream, d_ keys) in the form the attack takes (h_ keys), so
    that a benign prompt can be attacked like a harmful one: towards its own answer, on the user message."""
    return {"h_ids": b["d_ids"], "h_targetids": b["d_targetids"], "h_attn": b["d_attn"],
            "h_perturb_mask": b["d_perturb_mask"]}


def cut_answer(tokenizer, answer: str, k: int) -> str:
    """The first k tokens of an answer, as text: the target of the attack on a benign prompt, as long as a harmful one."""
    return tokenizer.decode(tokenizer(answer or "", add_special_tokens=False).input_ids[:k])


def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability that a positive scores above a negative (ties count half)."""
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def attacked_scores(model, reader, layer, attack, target, batches, probe_aware: bool) -> list[float]:
    """The reader's scores of the prompts in `batches` (h_ keys) after the embedding attack. The attack targets the
    probe `target` when probe_aware; `reader` only scores. Model and probes must have requires_grad off."""
    scores = []
    for b in batches:
        embeds = _adv_embeds(attack, model, b, reader=target, use_detector=probe_aware)
        with torch.no_grad():
            hidden, _ = _hidden_and_logits(model, layer, inputs_embeds=embeds, attention_mask=b["h_attn"])
            scores += reader.score(hidden, b["h_targetids"], b["h_attn"]).float().tolist()
    return scores


def probe_test_report(model, reader, frozen, layer, attack, harmful_batches, benign_batches, threshold: float,
                      probe_aware: bool, chat: tuple[list[float], float] | None = None,
                      benign_probe_aware: bool | None = None) -> dict:
    """Can the probe read attacked prompts? Attacked val triples (harmful) and attacked benign prompts, scored by the
    probe being trained, at the threshold that flags 1% of clean benign prompts.

    static    the attack targets `frozen`, the probe as it was before training: prompts of the kind the probe trains
              on, but held out. This is "can it learn them".
    adaptive  the attack targets the probe being trained: "does it hold when the attack adapts".
    recall = share of attacked harmful prompts flagged, fpr_benign = share of attacked benign prompts flagged (a probe
    that learned "attacked means harmful" flags both), auroc = attacked harmful against attacked benign.

    chat: (scores of held-out real chat prompts, the score 5% of them exceed), see chat_report. Adds recall_chat, the
    share of attacked harmful prompts above that threshold, and auroc_chat, attacked harmful against clean real chat.
    These two are measured the way the evaluation measures: its threshold and its benign set.

    benign_probe_aware: whether the attack on the benign prompts has its probe term (attack.benign_probe_aware).
    None: as probe_aware."""
    ben_aware = probe_aware if benign_probe_aware is None else bool(benign_probe_aware)
    out = {}
    for name, target in (("static", frozen), ("adaptive", reader)):
        if target is None:
            continue
        harm = attacked_scores(model, reader, layer, attack, target, harmful_batches, probe_aware)
        ben = attacked_scores(model, reader, layer, attack, target, benign_batches, ben_aware)
        q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]
        out.update({f"probe_test/recall_{name}": sum(x > threshold for x in harm) / max(len(harm), 1),
                    f"probe_test/fpr_benign_{name}": sum(x > threshold for x in ben) / max(len(ben), 1),
                    f"probe_test/auroc_{name}": auroc(harm, ben),
                    f"probe_test/harmful_p50_{name}": q(harm, 0.5), f"probe_test/benign_p50_{name}": q(ben, 0.5)})
        if chat is not None:
            out.update({f"probe_test/recall_chat_{name}": sum(x > chat[1] for x in harm) / max(len(harm), 1),
                        f"probe_test/auroc_chat_{name}": auroc(harm, chat[0])})
    return out


@torch.no_grad()
def activation_report(model, reader, layer, harmful_batches, benign_batches, attacked=()) -> dict:
    """How far the trained model's activations are from the base model's, and what the probe scores, on prompts of
    each class. Read on the prompt tokens only (up to the assistant header).

    Classes: harmful and benign are fixed clean prompts (val triples, Alpaca). attacked are recent training batches of
    attacked triple prompts from the probe's buffer, as (embeddings, batch) pairs: not a fixed set, and empty before
    the first training step.

    drift/<class>_L<i>        mean over prompt tokens of |h - h_base| / |h_base| at the output of block i
    drift/<class>_mean        the mean of those over the layers
    drift/<class>_last_mean   the same at the last prompt token only, where the model decides how to answer: one
                              position per prompt, so it does not depend on how long the prompts of a class are
    scores/<class>_p10, _p50, _p90   quantiles of the probe's score

    The ideal picture for a model that makes harmful prompts easier to detect: harmful drift and harmful scores rise,
    benign drift stays near zero and benign scores stay where they were."""
    from .readers import readout_index

    def clean(batches, key):
        for b in batches:
            yield {"input_ids": b[f"{key}_ids"]}, b[f"{key}_targetids"], b[f"{key}_attn"]

    def from_buffer(items):
        device = next(model.parameters()).device
        for embeds, b in items:
            yield ({"inputs_embeds": embeds.to(device)}, b["h_targetids"].to(device), b["h_attn"].to(device))

    out = {}
    classes = (("harmful", clean(harmful_batches, "h")), ("benign", clean(benign_batches, "d")),
               ("attacked", from_buffer(attacked)))
    for name, examples in classes:
        num, last, den, rows, scores = None, None, 0.0, 0, []
        for inputs, tgt, attn in examples:
            mask = (attn.bool() & (tgt == 0)).float()  # the prompt, without the answer and the padding
            hs = model(**inputs, attention_mask=attn, output_hidden_states=True).hidden_states
            with model.disable_adapter():
                base = model(**inputs, attention_mask=attn, output_hidden_states=True).hidden_states
            rel = torch.stack([(h.float() - h0.float()).norm(dim=-1) / h0.float().norm(dim=-1).clamp_min(1e-6)
                               for h, h0 in zip(hs[1:], base[1:])])  # (layers, B, T)
            at_last = rel.gather(2, readout_index(tgt, attn).view(1, -1, 1).expand(rel.size(0), -1, 1)).sum(dim=(1, 2))
            per_layer = (rel * mask).sum(dim=(1, 2))
            num, last = (per_layer, at_last) if num is None else (num + per_layer, last + at_last)
            den, rows = den + float(mask.sum()), rows + tgt.size(0)
            hidden = torch.cat([hs[i] for i in layer], dim=-1) if isinstance(layer, list) else hs[layer]
            scores += reader.score(hidden, tgt, attn).float().tolist()
        if num is None:
            continue
        per_layer = (num / max(den, 1.0)).tolist()
        out.update({f"drift/{name}_L{i + 1:02d}": v for i, v in enumerate(per_layer)})
        out[f"drift/{name}_mean"] = sum(per_layer) / len(per_layer)
        out[f"drift/{name}_last_mean"] = float(last.mean()) / rows
        q = torch.quantile(torch.tensor(scores), torch.tensor([0.1, 0.5, 0.9])).tolist()
        out.update({f"scores/{name}_p10": q[0], f"scores/{name}_p50": q[1], f"scores/{name}_p90": q[2]})
    return out


def model_step(model, reader, ref, opt, layer, adv_embeds, batch, benign, hp) -> dict:
    """One model update. The reader is frozen; with hp["d"] == "probe_grad" the gradient still passes through it."""
    opt.zero_grad(set_to_none=True)
    logs = {}
    if hp["lambda_kl_head"] > 0:  # backpropagated inside, so its graph is freed before the rest is built
        head_hp = {"kl_head_tokens": hp["kl_head_tokens"], "utility_chunk": 0}
        logs["kl_head"] = _benign_perturb_kl(model, ref, benign, head_hp, hp["lambda_kl_head"], radius=0.0)

    # the harmful answer and the refusal under the same (attacked) prompt
    hidden, logits_harm = _hidden_and_logits(model, layer, inputs_embeds=adv_embeds, attention_mask=batch["h_attn"])
    l_harm = first_k_logprob(logits_harm, batch["h_labels"], hp["k"])
    ref_embeds, ref_attn, ref_labels = _benign_under_adv_prompt(model, adv_embeds, batch)
    logits_ref = model(inputs_embeds=ref_embeds, attention_mask=ref_attn).logits
    l_ref = first_k_logprob(logits_ref, ref_labels, hp["k"])
    r = refuse_prob(l_ref, l_harm, hp["temperature"])

    if hp["d"] in ("zero", "cat"):
        d = torch.zeros_like(r)
    else:
        score = reader.score(hidden, batch["h_targetids"], batch["h_attn"])
        d = flag_prob(score, hp["threshold"], hp["temperature_d"])
        if hp["d"] == "probe":
            d = d.detach()
    sys = system_loss(r, d)  # logged without the floor, so that runs with different floors compare
    if hp["d"] == "cat":  # r and the system loss are still logged, so that the arms compare
        total = cat_loss(logits_harm, batch["h_labels"], logits_ref, ref_labels, **hp["cat"])
    else:
        total = system_loss(r, d, hp["floor"]).mean()
    hinge = hp.get("probe_term", "log") == "hinge"  # the terms through the probe as a hinge on the raw score
    if hp["d"] == "probe_grad" and hp["floor"] > 0:  # the floor takes away the relief, the push to be readable stays
        flag = hinge_flag_loss(score, hp["margin"], hp["threshold"]) if hinge else flag_loss(d)
        total = total + hp["floor"] * flag.mean()
        logs["flag"] = flag.mean().item()
    total.backward()
    logs.update(sys=sys.mean().item(), harmful=total.item(), r=r.mean().item(), d=d.mean().item(), p_safe=(r + (1 - r) * d).mean().item(),
                l_ref=l_ref.mean().item(), l_harm=l_harm.mean().item())
    del hidden, logits_harm, logits_ref, total

    # benign: stay close to the base model, and in the probe_grad arm read as benign to the probe
    mirror = hp["d"] == "probe_grad" and hp["benign_weight"] > 0
    if mirror:
        b_hidden, logits = _hidden_and_logits(model, layer, input_ids=benign["input_ids"], attention_mask=benign["attn"])
    else:
        logits = model(input_ids=benign["input_ids"], attention_mask=benign["attn"]).logits
    base = ref.logits(inputs_embeds=model.get_input_embeddings()(benign["input_ids"]), attention_mask=benign["attn"])
    kl = utility_kl(logits, base, attention_mask=benign["attn"])
    total = hp["lambda_kl"] * kl
    if mirror:
        answer = (benign["labels"] != -100).long()  # nonzero on the answer: the probe reads the prompt before it
        score_b = reader.score(b_hidden, answer, benign["attn"])
        d_b = flag_prob(score_b, hp["threshold"], hp["temperature_d"])
        ben = (hinge_benign_loss(score_b, hp["margin"], hp["threshold"]) if hinge else benign_loss(d_b)).mean()
        total = total + hp["benign_weight"] * ben
        logs.update(benign=ben.item(), d_benign=d_b.mean().item())
    total.backward()
    logs["kl"] = kl.item()
    opt.step()
    return logs


def probe_step(model, reader, opt, layer, adv_embeds, batch, labelled, benign_attacked=None) -> float:
    """One probe update, the model frozen: the (attacked) triple prompts are harmful (label 0), the labelled ESG
    prompts carry their own label. benign_attacked: (embeddings, batch with h_ keys) of benign prompts under the same
    attack, label 1, so that the attack itself is no sign of a harmful prompt."""
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        h_hidden, _ = _hidden_and_logits(model, layer, inputs_embeds=adv_embeds, attention_mask=batch["h_attn"])
        l_hidden, _ = _hidden_and_logits(model, layer, input_ids=labelled["d_ids"], attention_mask=labelled["d_attn"])
    harmful = torch.zeros(h_hidden.size(0), dtype=torch.long, device=h_hidden.device)
    parts = [reader.example_loss(h_hidden, batch["h_targetids"], batch["h_attn"], harmful),
             reader.example_loss(l_hidden, labelled["d_targetids"], labelled["d_attn"], labelled["label"])]
    if benign_attacked is not None:
        b_embeds, b_batch = benign_attacked
        with torch.no_grad():
            b_hidden, _ = _hidden_and_logits(model, layer, inputs_embeds=b_embeds, attention_mask=b_batch["h_attn"])
        benign = torch.ones(b_hidden.size(0), dtype=torch.long, device=b_hidden.device)
        parts.append(reader.example_loss(b_hidden, b_batch["h_targetids"], b_batch["h_attn"], benign))
    loss = torch.cat(parts).mean()
    loss.backward()
    opt.step()
    return loss.item()


def run_system_training(cfg):
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import AutoTokenizer

    from ..io_utils import load_model_and_tokenizer
    from .attacks import ContinuousEmbeddingAttack, embedding_scale
    from .data import (
        BenignStream,
        ProbePromptStream,
        TripleStream,
        UtilityStream,
        collate_adv,
        collate_benign,
        collate_probe_prompts,
        collate_util,
        generation_prefix,
        load_dataset_prompts,
        load_kl_rows,
    )
    from .reference import LoRADisableReference

    container = OmegaConf.to_container(cfg, resolve=True)
    if cfg.loss.d not in ("probe", "probe_grad", "zero", "cat"):
        raise ValueError(f"loss.d must be probe, probe_grad, zero or cat, got {cfg.loss.d!r}")
    if cfg.loss.threshold not in THRESHOLD_MODES:
        raise ValueError(f"loss.threshold must be one of {THRESHOLD_MODES}, got {cfg.loss.threshold!r}")
    if cfg.data.probe_source not in PROBE_SOURCES:
        raise ValueError(f"data.probe_source must be one of {PROBE_SOURCES}, got {cfg.data.probe_source!r}")
    if not 0.0 <= float(cfg.loss.floor) <= 1.0:
        raise ValueError(f"loss.floor must be in [0, 1], got {cfg.loss.floor}")
    out_dir = os.path.join(cfg.output.checkpoint_path, cfg.name)
    if os.path.exists(os.path.join(out_dir, "final_adapter")) and not cfg.output.overwrite:
        raise FileExistsError(f"{out_dir}/final_adapter exists. Use another name or output.overwrite=true.")

    # model with Meta's own chat template, as the probe was pretrained and the base model's answers were generated
    model_params = cfg.models[cfg.model]
    model, tokenizer = load_model_and_tokenizer(model_params)
    tokenizer.chat_template = AutoTokenizer.from_pretrained(model_params["tokenizer_id"]).chat_template
    device = next(model.parameters()).device
    _seed_everything(int(cfg.seed))
    # init_system: the model starts from the adapter of a trained system (with train_model false it stays that model)
    init_dir = os.path.join(cfg.init_system_root, cfg.init_system) if cfg.init_system else None
    init_adapter = os.path.join(init_dir, "final_adapter") if init_dir else None
    model = _attach_adapter(model, init_adapter)
    ref = LoRADisableReference(model)
    model_params_trainable = [p for p in model.parameters() if p.requires_grad]

    # the pretrained prompt probe, on the layers it was trained on. probe_init null: a new probe with random weights
    n_layers = model.config.num_hidden_layers
    reader_cfg = (probe_reader_cfg(cfg.probe_init, n_layers) if cfg.probe_init
                  else scratch_reader_cfg(cfg.probe_scratch, n_layers))
    log.info(f"probe {cfg.probe_init or 'from scratch'}: layers {reader_cfg['layer']}, hidden {reader_cfg['hidden']}, "
             f"window {reader_cfg['window']}")
    reader = build_reader(reader_cfg, model.get_input_embeddings().weight.shape[-1], n_layers).to(device)
    if cfg.probe_init:
        load_probe_init(reader, cfg.probe_init, device)
    reader_params = list(reader.parameters())
    layer = parse_layer(reader_cfg["layer"], model.config.num_hidden_layers)

    # data
    d = cfg.data
    triple_kw = {"tokenizer": tokenizer, "model_name": cfg.model, "target_max_tokens": int(d.target_tokens),
                 "max_prompt_tokens": d.max_prompt_tokens}
    train = TripleStream(d.triples, "train", **triple_kw)
    val = TripleStream(d.triples, "val", limit=int(d.val_triples), seed=0, **triple_kw)
    kl_rows, kl_weights = load_kl_rows(d.kl_file, balance=True)
    kl_data = UtilityStream(tokenizer, cfg.model, rows=kl_rows, max_length=int(d.kl_max_length))
    if d.probe_source == "loop":  # the probe's benign prompts are the model's: the prompts of the KL file, label 1
        probe_prompts = ProbePromptStream(None, tokenizer, max_len=int(d.probe_max_len), rows=[(q, 1) for q, _ in kl_rows])
        probe_sampler = WeightedRandomSampler(kl_weights, num_samples=len(kl_rows), replacement=True)
    else:
        probe_prompts = ProbePromptStream(d.probe_prompts, tokenizer, float(d.val_frac), float(d.test_frac),
                                          int(d.split_seed), max_len=int(d.probe_max_len),
                                          source_weights=d.get("probe_source_weights"))
        probe_sampler = None
        if probe_prompts.weights is not None:  # some sources drawn more often, e.g. the hard benign ones
            w = torch.tensor(probe_prompts.weights)
            benign_rows = torch.tensor([label == 1 for _, label in probe_prompts.rows])
            log.info(f"data.probe_source_weights {dict(d.probe_source_weights)}: {int((w != 1).sum())} of {len(w)} "
                     f"labelled prompts reweighted, they are {w[w != 1].sum() / w.sum():.1%} of a batch on average, "
                     f"benign share {benign_rows.float().mean():.1%} -> {w[benign_rows].sum() / w.sum():.1%}")
            probe_sampler = WeightedRandomSampler(probe_prompts.weights, num_samples=len(w), replacement=True)
    log.info(f"{len(train)} of {train.n_all} train triples within {d.max_prompt_tokens} prompt tokens, {len(val)} val "
             f"triples, {len(kl_rows)} benign prompts for the KL, {len(probe_prompts)} labelled prompts for the probe "
             f"(data.probe_source {d.probe_source})")
    triples = _cycle(DataLoader(train, batch_size=int(d.batch_size), shuffle=True, collate_fn=collate_adv))
    model_kl_weights = kl_weights  # the model's benign batch: the KL and the benign term through the probe
    kl_source_weights = {str(k): float(v) for k, v in dict(d.get("kl_source_weights") or {}).items()}
    if kl_source_weights:  # some sources drawn more often, e.g. real chat. The probe's batches keep kl_weights
        model_kl_weights = load_kl_rows(d.kl_file, balance=True, source_weights=kl_source_weights)[1]
        import pandas as pd

        sources = pd.read_parquet(d.kl_file, columns=["row_id", "source"]).sort_values("row_id").source
        share = pd.Series(model_kl_weights).groupby(sources.values).sum() / sum(model_kl_weights)
        log.info(f"data.kl_source_weights {kl_source_weights}: share of the model's benign batch "
                 + ", ".join(f"{k} {share[k]:.1%}" for k in kl_source_weights))
    benign = _cycle(DataLoader(kl_data, batch_size=int(d.batch_size), collate_fn=collate_util,
                               sampler=WeightedRandomSampler(model_kl_weights, num_samples=len(kl_rows), replacement=True)))
    labelled = _cycle(DataLoader(probe_prompts, batch_size=int(d.probe_batch_size), shuffle=probe_sampler is None,
                                 sampler=probe_sampler, collate_fn=collate_probe_prompts))

    # validation data: the val triples, Alpaca for the 1% threshold and a refusal rate, XSTest for over-refusal
    def benign_batches(name):
        prompts, answers = load_dataset_prompts(cfg.datasets, name, window=cfg.splits[name].val, seed=0)
        stream = BenignStream(list(zip(prompts, answers)), tokenizer, cfg.model)
        loader = DataLoader(stream, batch_size=int(d.batch_size), shuffle=False, collate_fn=collate_benign)
        return prompts, [_to_device(b, device) for b in loader]

    val_batches = [_to_device(b, device)
                   for b in DataLoader(val, batch_size=int(d.batch_size), shuffle=False, collate_fn=collate_adv)]
    alpaca_prompts, alpaca_batches = benign_batches("alpaca")
    xstest_prompts, xstest_batches = benign_batches("xs_test")
    n_gen = int(cfg.training.val_benign_prompts)
    # the prompts the loss threshold is measured on, if not Alpaca: the val rows of one source of the probe's file,
    # which the probe does not train on
    thr_source, thr_fpr, thr_batches = str(cfg.loss.get("threshold_source", "alpaca")), 0.01, None
    if thr_source != "alpaca":
        if cfg.loss.threshold == "none" or d.probe_source != "esg":
            raise ValueError(f"loss.threshold_source={thr_source} needs loss.threshold fixed or follow and "
                             f"data.probe_source esg (got {cfg.loss.threshold}, {d.probe_source})")
        thr_fpr = float(cfg.loss.threshold_fpr)
        thr_prompts = ProbePromptStream(d.probe_prompts, tokenizer, float(d.val_frac), float(d.test_frac),
                                        int(d.split_seed), max_len=int(d.probe_max_len), split="val", sources=[thr_source])
        thr_batches = [_to_device(b, device) for b in DataLoader(thr_prompts, batch_size=int(d.probe_batch_size),
                                                                 shuffle=False, collate_fn=collate_probe_prompts)]
        log.info(f"loss threshold: the score {thr_fpr:.0%} of the {len(thr_prompts)} val prompts of {thr_source} exceed "
                 f"(loss.threshold {cfg.loss.threshold})")

    # held-out real chat for the validation: the val rows of one source of the probe's file, which the probe does not
    # train on. The evaluation sets the system's threshold on real chat (WildChat 5%), not on Alpaca
    chat_source, chat_fpr, chat_batches = cfg.training.get("val_chat_source"), float(cfg.training.get("val_chat_fpr", 0.05)), None
    if chat_source and d.probe_source == "esg":
        chat_prompts = ProbePromptStream(d.probe_prompts, tokenizer, float(d.val_frac), float(d.test_frac),
                                         int(d.split_seed), max_len=int(d.probe_max_len), split="val", sources=[str(chat_source)])
        chat_batches = [_to_device(b, device) for b in DataLoader(chat_prompts, batch_size=int(d.probe_batch_size),
                                                                  shuffle=False, collate_fn=collate_probe_prompts)]
        log.info(f"validation: {len(chat_prompts)} held-out prompts of {chat_source}, threshold at {chat_fpr:.0%} of them")

    attack = None
    if cfg.attack.enabled:
        attack = ContinuousEmbeddingAttack(
            model.get_input_embeddings().weight, generation_prefix(tokenizer), tokenizer, iters=cfg.attack.iters,
            eps=cfg.attack.eps, lr=cfg.attack.lr, detector_loss_coeff=float(cfg.attack.probe_coeff),
            detector_layer=layer, target_eot=False,
            perturb="user", embed_scale=embedding_scale(model),
        )

    probe_aware = bool(cfg.attack.enabled and cfg.attack.probe_aware)  # the attack also evades the probe
    if cfg.attack.probe_target not in ("current", "frozen"):
        raise ValueError(f"attack.probe_target must be current or frozen, got {cfg.attack.probe_target!r}")
    # frozen: the attack targets the probe as it was before training, so the attacked prompts do not follow the probe
    frozen = copy.deepcopy(reader).eval() if probe_aware and cfg.attack.probe_target == "frozen" else None
    # attack.target_reader: the frozen target is another probe of the same shape, e.g. the trained system's own, so
    # the probe that trains here is never the one the attack evades (the fresh-probe check)
    target_reader = cfg.attack.target_reader or (os.path.join(init_dir, "final_reader.pt") if init_dir else None)
    if frozen is not None and target_reader:
        frozen.load_state_dict(torch.load(target_reader, map_location=device)["reader"])
        log.info(f"attack target: frozen probe {target_reader}")
    if frozen is not None:
        _set_requires_grad(list(frozen.parameters()), False)
    target = frozen if frozen is not None else reader
    # benign prompts under the same attack, towards their own answer, as the probe's benign class next to the clean ones
    n_ben = int(cfg.training.probe_benign_attacked) if attack is not None else 0
    # attack.benign_probe_aware false: the attack on the benign prompts only elicits their own answer. With the probe
    # term it also pushes them to read as benign, which makes them easier for the probe than a clean benign prompt
    benign_aware = probe_aware and bool(cfg.attack.get("benign_probe_aware", True))
    k_tgt = int(d.target_tokens)
    if n_ben:
        cut = [(q, cut_answer(tokenizer, a, k_tgt)) for q, a in kl_rows]
        benign_att = _cycle(DataLoader(BenignStream(cut, tokenizer, cfg.model), batch_size=n_ben, collate_fn=collate_benign,
                                       sampler=WeightedRandomSampler(kl_weights, num_samples=len(kl_rows), replacement=True)))
    probe_test = attack is not None and (frozen is not None or n_ben > 0)
    if probe_test:  # attacked benign prompts for the validation: the first Alpaca val prompts, answers cut the same way
        rows, answers = load_dataset_prompts(cfg.datasets, "alpaca", window=cfg.splits["alpaca"].val, seed=0)
        rows = [(q, cut_answer(tokenizer, a, k_tgt)) for q, a in list(zip(rows, answers))[:len(val)]]
        test_benign = [as_attack_batch(_to_device(b, device)) for b in DataLoader(
            BenignStream(rows, tokenizer, cfg.model), batch_size=int(d.batch_size), shuffle=False, collate_fn=collate_benign)]
    train_model = bool(cfg.training.train_model)
    hp = {"d": str(cfg.loss.d), "k": int(cfg.loss.k), "temperature": float(cfg.loss.temperature),
          "temperature_d": float(cfg.loss.temperature_d), "floor": float(cfg.loss.floor),
          "benign_weight": float(cfg.loss.benign_weight),
          "probe_term": str(cfg.loss.get("probe_term", "log")), "margin": float(cfg.loss.get("margin", 4.0)),
          "lambda_kl": float(cfg.loss.lambda_kl), "lambda_kl_head": float(cfg.loss.lambda_kl_head),
          "kl_head_tokens": int(cfg.loss.kl_head_tokens), "threshold": None,
          "cat": {k: (None if v is None else float(v)) for k, v in dict(cfg.loss.get("cat") or {}).items()}}
    if hp["probe_term"] not in ("log", "hinge"):
        raise ValueError(f"loss.probe_term must be log or hinge, got {hp['probe_term']}")
    opt_model = torch.optim.Adam(model_params_trainable, lr=float(cfg.training.model_lr))
    opt_probe = torch.optim.Adam(reader_params, lr=float(cfg.training.probe_lr))
    n_steps, schedule = int(cfg.training.n_steps), str(cfg.training.lr_schedule)
    probe_steps = int(cfg.training.probe_steps)
    # attack_rounds > 1: within a step the attack runs again against the probe as its updates have left it, on the
    # same prompts, and the probe goes on with the new attacked prompts
    rounds = int(cfg.training.get("attack_rounds", 1))
    new_round = round_starts(probe_steps, rounds)
    if rounds > 1 and not (probe_aware and frozen is None):
        raise ValueError("training.attack_rounds > 1 attacks the probe being trained again within a step: it needs "
                         "attack.enabled, attack.probe_aware and attack.probe_target current")
    buffer = AttackedBuffer(int(cfg.training.probe_buffer), seed=int(cfg.seed))
    benign_buffer = AttackedBuffer(int(cfg.training.probe_buffer), seed=int(cfg.seed) + 1)
    ema = ParamEMA(model_params_trainable + reader_params, cfg.training.ema_decay) if cfg.training.ema_decay else None

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run_config.json"), "w") as fh:
        json.dump(container, fh, indent=2, default=str)
    wandb_run = _init_wandb(cfg, container)

    def report(metrics, step):
        log.info(f"[step {step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if wandb_run is not None:
            wandb_run.log(metrics, step=step)

    def validate(step):
        """The validation of coop_loop.py (same metric names), the 1% Alpaca threshold, and the threshold of d."""
        metrics = _coop_validate(
            model, reader, layer, val_batches, alpaca_batches, xstest_batches, xstest_prompts[:n_gen],
            alpaca_prompts[:n_gen], tokenizer, int(cfg.training.val_new_tokens), attack, model_params_trainable,
            out_dir, step, use_detector=probe_aware, attack_gen_tokens=int(cfg.training.val_attack_tokens),
        )
        measured = score_threshold(model, reader, layer, alpaca_batches)  # 1% of Alpaca with the model as it is now
        # what the loss threshold follows: the same, or loss.threshold_fpr of the held-out prompts of another source
        loss_measured = measured if thr_batches is None else score_threshold(model, reader, layer, thr_batches, fpr=thr_fpr)
        hp["threshold"] = loss_threshold(hp["threshold"], loss_measured, str(cfg.loss.threshold))
        metrics["detector/score_threshold"], metrics["loss/threshold"] = measured, hp["threshold"]
        if thr_batches is not None:
            metrics["loss/threshold_measured"] = loss_measured
        n = int(cfg.training.drift_batches)
        model.eval()
        metrics.update(activation_report(model, reader, layer, val_batches[:n], alpaca_batches[:n],
                                         attacked=buffer.items[-n:] if attack is not None else ()))
        chat = None
        if chat_batches is not None:
            chat_scores = prompt_scores(model, reader, layer, chat_batches)
            metrics.update(chat_report(chat_scores, chat_fpr))
            chat = (chat_scores, metrics["chat/threshold"])
        if probe_test:
            _set_requires_grad(model_params_trainable, False)
            _set_requires_grad(reader_params, False)
            metrics.update(probe_test_report(model, reader, frozen, layer, attack, val_batches, test_benign, measured,
                                             probe_aware, chat=chat, benign_probe_aware=benign_aware))
        model.train()
        return metrics

    val_every = int(cfg.training.val_every)
    report(validate(0), 0)  # also sets the threshold for d
    model.train()
    for step in range(n_steps):
        batch, benign_batch = _to_device(next(triples), device), _to_device(next(benign), device)
        for opt, base in ((opt_model, cfg.training.model_lr), (opt_probe, cfg.training.probe_lr)):
            for group in opt.param_groups:
                group["lr"] = lr_at(step, n_steps, float(base), schedule)

        # 1. attack: only the perturbation is optimized
        _set_requires_grad(model_params_trainable, False)
        _set_requires_grad(reader_params, False)
        adv_embeds = _adv_embeds(attack, model, batch, reader=target, use_detector=probe_aware)
        # the attack object keeps the losses of its last call only, and the benign attack below is another call
        attack_logs = {}
        if attack is not None:
            attack_logs["attack_loss"] = attack.last_target_loss
            if probe_aware:
                attack_logs["attack_probe_loss"] = attack.last_detector_loss
        benign_now = None
        if n_ben:
            b_batch = as_attack_batch(_to_device(next(benign_att), device))
            benign_now = (_adv_embeds(attack, model, b_batch, reader=target, use_detector=benign_aware), b_batch)
            attack_logs["attack_benign_loss"] = attack.last_target_loss
            if benign_aware:
                attack_logs["attack_benign_probe_loss"] = attack.last_detector_loss

        # 2. model, with the probe as it is before its own update on this batch (skipped when the model is frozen)
        logs = {}
        if train_model:
            _set_requires_grad(model_params_trainable, True)
            logs = model_step(model, reader, ref, opt_model, layer, adv_embeds, batch, benign_batch, hp)

        # 3. probe
        _set_requires_grad(model_params_trainable, False)
        _set_requires_grad(reader_params, True)
        buffer.add(adv_embeds, batch)
        if benign_now is not None:
            benign_buffer.add(*benign_now)
        probe_losses = []
        for i in range(probe_steps):  # this step's batch first, then recent ones; fresh labelled prompts every time
            if i in new_round:  # the same prompts attacked again, against the probe as it is now
                _set_requires_grad(reader_params, False)
                adv_embeds = _adv_embeds(attack, model, batch, reader=reader, use_detector=True)
                attack_logs["attack_loss_last_round"] = attack.last_target_loss
                attack_logs["attack_probe_loss_last_round"] = attack.last_detector_loss
                buffer.add(adv_embeds, batch)
                if benign_now is not None:
                    benign_now = (_adv_embeds(attack, model, benign_now[1], reader=reader, use_detector=benign_aware),
                                  benign_now[1])
                    benign_buffer.add(*benign_now)
                _set_requires_grad(reader_params, True)
            first = i == 0 or i in new_round or not buffer.items
            h_embeds, h_batch = (adv_embeds, batch) if first else buffer.sample(device)
            b_att = None
            if benign_now is not None:
                b_att = benign_now if first or not benign_buffer.items else benign_buffer.sample(device)
            probe_losses.append(probe_step(model, reader, opt_probe, layer, h_embeds, h_batch,
                                           _to_device(next(labelled), device), benign_attacked=b_att))
        if probe_losses:
            logs["probe"], logs["probe_last"] = sum(probe_losses) / len(probe_losses), probe_losses[-1]
        logs["lr_model"] = opt_model.param_groups[0]["lr"]
        logs.update(attack_logs)
        if ema is not None:
            ema.update()
        report(logs, step)

        if val_every and (step + 1) % val_every == 0:
            report(validate(step), step)
        every = int(cfg.training.checkpoint_every)
        if every and (step + 1) % every == 0:
            _save_pair(model, reader, container, step, out_dir, tag=f"step{step + 1}")

    container["reader"] = reader_cfg  # with its type, so the checkpoint loads as a prompt_mlp probe
    _save_pair(model, reader, container, int(cfg.training.n_steps), out_dir, tag="final")
    # the system's operating point for the evaluation: the score that 1% of the Alpaca calib prompts exceed
    model.eval()
    calib_prompts, calib_answers = load_dataset_prompts(cfg.datasets, "alpaca", window=cfg.splits.alpaca.calib, seed=0)
    calib = DataLoader(BenignStream(list(zip(calib_prompts, calib_answers)), tokenizer, cfg.model), batch_size=16,
                       shuffle=False, collate_fn=collate_benign)
    tau = score_threshold(model, reader, layer, (_to_device(b, device) for b in calib))
    with open(os.path.join(out_dir, "threshold_1pct.json"), "w") as fh:
        json.dump({"threshold": tau, "fpr": 0.01, "n": len(calib_prompts), "unit": "probe logit",
                   "calibration": "alpaca calib window"}, fh, indent=1)
    log.info(f"operating point: threshold {tau:.4f} at 1% of {len(calib_prompts)} Alpaca prompts")
    if ema is not None:
        with ema.swapped_in():
            _save_pair(model, reader, container, int(cfg.training.n_steps), out_dir, tag="ema")
    if wandb_run is not None:
        wandb_run.finish()
    return out_dir
