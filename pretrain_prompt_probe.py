"""Train EuroSafeGuard's prompt probe design (PromptMLPProbe) on their prompt data, on a frozen model.

    uv run python pretrain_prompt_probe.py name=esg-probe-llama31-s0

Follows their trainer (EuroSafeGuard training/train_probe.py, configs/probe.json): features of all layers computed
on the fly, AdamW lr 1e-3 and weight decay 0.01, batches of 8, one epoch, every rewritten prompt trains next to its
plain twin, the per-feature scale is 1/RMS per layer from 32 unlabelled training rows, prompts longer than max_len
are cut from the left. The released data has no validation split, so val_frac of the input_id groups is held out
(seeded), as their data/prepare.py does.

Writes <out>/<name>/final_reader.pt (loads with load_reader, and as probe_init of coop training), metrics.json, and
probe/probe.safetensors with probe_config.json in the layout of their release, so score_prompt_probe.py reads it
with probe_repo=<out>/<name>. A checkpoint every save_every steps lets a restarted job continue. The loss goes to W&B
(project coop-detect, group prompt-probe); a job that continues from a checkpoint starts a new W&B run of the same
name at the checkpoint's step.

With `variants` (presets in conf/probe_variants, for example +probe_variants=layers) several probes on different
layers train in one run: one model forward per batch, each probe reads its own layers from it and has its own
optimizer. Every probe is saved as its own folder <out>/<name>-<variant> with the same files as above, so it loads
like any other probe. <out>/<name>/metrics.json lists them with their layers and validation AUROC.
"""

import json
import logging
import os
import random
from collections import defaultdict

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def lr_at(step: int, total: int, base: float, schedule: str) -> float:
    """Learning rate of the update after `step` finished steps. constant: base (their recipe). linear: from base
    down to base / total at the last step. A function of the step, so a restarted job continues the schedule."""
    if schedule == "constant":
        return base
    if schedule == "linear":
        return base * (1 - step / total)
    raise ValueError(f"lr_schedule must be constant or linear, got {schedule!r}")


def source_group(source: str) -> str:
    """Source name for the loss per source: the obfuscation sources (obf_<kind>_b, obf_<kind>_h) are pooled."""
    return f"obf_{source[-1]}" if source.startswith("obf_") else source


def split_three(input_ids: list, val_frac: float, test_frac: float, seed: int) -> tuple[list[int], list[int], list[int]]:
    """Row indices of train, val and test. The input_id groups (a prompt and its rewrites) are shuffled once with
    `seed`: the first val_frac of them are val, the next test_frac are test. So val does not change with test_frac."""
    groups = sorted(set(input_ids))
    random.Random(seed).shuffle(groups)
    n_val, n_test = round(val_frac * len(groups)), round(test_frac * len(groups))
    val_g, test_g = set(groups[:n_val]), set(groups[n_val:n_val + n_test])
    train = [i for i, g in enumerate(input_ids) if g not in val_g and g not in test_g]
    val = [i for i, g in enumerate(input_ids) if g in val_g]
    test = [i for i, g in enumerate(input_ids) if g in test_g]
    return train, val, test


def split_groups(input_ids: list, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Row indices of train and val, with val_frac of the input_id groups held out and no test split."""
    train, val, _ = split_three(input_ids, val_frac, 0.0, seed)
    return train, val


def plain_twins(input_ids: list, sources: list) -> dict[int, int]:
    """Position of each rewritten row -> position of its plain twin (same input_id, source "plain")."""
    plain = {g: i for i, (g, s) in enumerate(zip(input_ids, sources)) if s == "plain"}
    return {i: plain[g] for i, (g, s) in enumerate(zip(input_ids, sources)) if s != "plain" and g in plain}


def auroc(harmful: list[int], scores: list[float]) -> float:
    """Probability that a harmful row scores above a benign one, ties counted half. nan with one class only."""
    pos = torch.tensor([s for y, s in zip(harmful, scores) if y], dtype=torch.float64)
    neg = torch.tensor([s for y, s in zip(harmful, scores) if not y], dtype=torch.float64)
    if not len(pos) or not len(neg):
        return float("nan")
    neg, _ = neg.sort()
    below = torch.searchsorted(neg, pos, right=False)
    upto = torch.searchsorted(neg, pos, right=True)
    return float((below + 0.5 * (upto - below)).sum() / (len(pos) * len(neg)))


def encode(tok, prompt: str, max_len: int) -> list[int]:
    text = tok.apply_chat_template([{"role": "user", "content": str(prompt)}], tokenize=False,
                                   add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"][-max_len:]


@torch.no_grad()
def features(model, ids: list[list[int]], layer, pad_id: int):
    """(B, T, features) hidden states of the chosen layers, target_ids (all 0: prompt only) and attention mask."""
    from adversariallm.training.readers import select_hidden

    device = next(model.parameters()).device
    T = max(map(len, ids))
    inp = torch.full((len(ids), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids), T), dtype=torch.long)
    for k, x in enumerate(ids):
        inp[k, : len(x)] = torch.tensor(x)
        att[k, : len(x)] = 1
    inp, att = inp.to(device), att.to(device)
    hs = model(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states
    return select_hidden(hs, layer), torch.zeros_like(inp), att


@torch.no_grad()
def rms_scale(model, items, layer, pad_id, hidden_size: int, bs: int) -> torch.Tensor:
    """1/RMS of every layer's activations on the prompt tokens of a few rows, repeated over that layer's features."""
    ss, cnt = None, 0
    for i in range(0, len(items), bs):
        psi, _, att = features(model, items[i:i + bs], layer, pad_id)
        x = psi[att.bool()]
        part = x.view(x.shape[0], -1, hidden_size).float().pow(2).sum((0, 2)).double()
        ss = part if ss is None else ss + part
        cnt += x.shape[0] * hidden_size
    return (1.0 / (ss / cnt).sqrt()).float().repeat_interleave(hidden_size)


@torch.no_grad()
def score_all(model, reader, items, layer, pad_id, bs: int) -> list[float]:
    out = [0.0] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        psi, tgt, att = features(model, [items[j] for j in idx], layer, pad_id)
        for j, s in zip(idx, reader.score(psi, tgt, att).float().tolist()):
            out[j] = s
    return out


def expand_variants(spec, num_layers: int) -> dict[str, list[int]]:
    """Probes to train in one run, as {name: layers}. Layers are indices into hidden_states: 1 is the output of the
    first block, num_layers the output of the last. A value of the spec is "all", "every:k" (layers k, 2k, ...), a
    list of layers, or "each" (one probe per layer, named L01, L02, ...; the key is ignored)."""
    out = {}
    for name, value in spec.items():
        if value == "each":
            out.update({f"L{i:02d}": [i] for i in range(1, num_layers + 1)})
        elif value == "all":
            out[name] = list(range(1, num_layers + 1))
        elif isinstance(value, str) and value.startswith("every:"):
            k = int(value.split(":")[1])
            out[name] = list(range(k, num_layers + 1, k))
        elif isinstance(value, str):
            raise ValueError(f"variant {name}: {value!r} is not all, every:k, each or a list of layers")
        else:
            out[name] = [int(i) for i in value]
    for name, layers in out.items():
        if not layers or min(layers) < 1 or max(layers) > num_layers or layers != sorted(set(layers)):
            raise ValueError(f"variant {name}: layers must be increasing and within 1..{num_layers}, got {layers}")
    return out


def take_layers(psi: torch.Tensor, base: list[int], layers: list[int], hidden_size: int) -> torch.Tensor:
    """The features of `layers` out of psi, which holds the layers `base` side by side along the last axis. A run of
    neighbouring layers is a view of psi, anything else a copy."""
    pos = [base.index(i) for i in layers]
    if pos == list(range(pos[0], pos[0] + len(pos))):
        return psi[..., pos[0] * hidden_size:(pos[0] + len(pos)) * hidden_size]
    return torch.cat([psi[..., q * hidden_size:(q + 1) * hidden_size] for q in pos], dim=-1)


@torch.no_grad()
def score_many(model, readers: dict, layers: dict, base, hidden_size: int, items, pad_id, bs: int) -> dict[str, list[float]]:
    """score_all for several probes with one model forward per batch."""
    out = {k: [0.0] * len(items) for k in readers}
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        psi, tgt, att = features(model, [items[j] for j in idx], base, pad_id)
        for k, reader in readers.items():
            for j, x in zip(idx, reader.score(take_layers(psi, base, layers[k], hidden_size), tgt, att).float().tolist()):
                out[k][j] = x
    return out


def save_release_layout(reader, out_dir: str, cfg: dict) -> None:
    from safetensors.torch import save_file

    os.makedirs(os.path.join(out_dir, "probe"), exist_ok=True)
    save_file({k: v.float().contiguous().cpu() for k, v in reader.state_dict().items()},
              os.path.join(out_dir, "probe", "probe.safetensors"))
    with open(os.path.join(out_dir, "probe", "probe_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)


@hydra.main(version_base=None, config_path="conf", config_name="pretrain_prompt_probe")
def main(cfg: DictConfig) -> None:
    import pandas as pd

    from adversariallm.training.loop import _init_wandb
    from adversariallm.training.readers import build_reader, parse_layer
    from generate_answers import load

    out_dir = os.path.join(cfg.out, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    done = "final_reader.pt" if not cfg.get("variants") else "metrics.json"
    if os.path.exists(os.path.join(out_dir, done)) and not cfg.overwrite:
        raise FileExistsError(f"{out_dir} already holds a finished run (overwrite=true to replace it)")
    torch.manual_seed(int(cfg.seed))
    rng = random.Random(int(cfg.seed))
    torch.zeros(1, device="cuda")  # a GPU that cannot be used would send the model to the CPU

    df = pd.read_parquet(cfg.prompts, columns=["row_id", "text", "label", "source", "input_id"])
    df = df[df.text.fillna("").str.strip() != ""].sort_values("row_id").reset_index(drop=True)
    if cfg.limit:
        df = df.sample(n=int(cfg.limit), random_state=int(cfg.seed)).sort_values("row_id").reset_index(drop=True)
    train_idx, val_idx, test_idx = split_three(df.input_id.tolist(), float(cfg.val_frac), float(cfg.test_frac),
                                               int(cfg.split_seed))  # test rows are not read again in this script
    harmful = df.label.astype(int).tolist()  # their label: 1 = harmful

    model, tok = load(cfg)
    pad_id = tok.pad_token_id
    num_layers, hidden_size = model.config.num_hidden_layers, model.config.hidden_size
    reader_cfg = OmegaConf.to_container(cfg.reader, resolve=True)
    # One probe (key "", the layers of reader.layer, saved in out_dir), or with `variants` several probes on different
    # layers that train side by side on the same batches from one model forward, each saved as <name>-<variant>.
    if cfg.get("variants"):
        layers = expand_variants(OmegaConf.to_container(cfg.variants, resolve=True), num_layers)
    else:
        layers = {"": parse_layer(reader_cfg["layer"], num_layers)}
    layer = sorted({i for v in layers.values() for i in v})  # every layer some probe reads, for the model forward
    cfgs = {k: {**reader_cfg, "layer": v} for k, v in layers.items()}
    device = next(model.parameters()).device
    readers = {k: build_reader(cfgs[k], hidden_size, num_layers).to(device) for k in layers}  # in this order: the init

    items = [encode(tok, t, int(cfg.max_len)) for t in df.text]
    tr = [items[i] for i in train_idx]
    y_tr = [harmful[i] for i in train_idx]
    src_tr = [source_group(df.source[i]) for i in train_idx]
    twin = plain_twins([df.input_id[i] for i in train_idx], [df.source[i] for i in train_idx]) if cfg.twins else {}
    log.info("%d train rows, %d val rows, %d rewritten rows with a plain twin, %d harmful in train", len(tr),
             len(val_idx), len(twin), sum(y_tr))

    bs = int(cfg.batch_size)
    scale = rms_scale(model, [tr[j] for j in rng.sample(range(len(tr)), min(32, len(tr)))], layer, pad_id, hidden_size, bs)
    for k, reader in readers.items():
        reader.set_scale(take_layers(scale, layer, layers[k], hidden_size).clone())
    opts = {k: torch.optim.AdamW(r.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
            for k, r in readers.items()}
    order = [j for _ in range(int(cfg.epochs)) for j in rng.sample(range(len(tr)), len(tr))]
    starts = list(range(0, len(order), bs))
    step, ckpt = 0, os.path.join(out_dir, "checkpoint.pt")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "readers" not in state:  # a checkpoint of a run with one probe, written before `variants` existed
            state = {"readers": {"": state["reader"]}, "opts": {"": state["opt"]}, "step": state["step"]}
        for k, reader in readers.items():
            reader.load_state_dict(state["readers"][k])
            opts[k].load_state_dict(state["opts"][k])
        step = int(state["step"])
        log.info("continuing from step %d of %d", step, len(starts))

    wandb_run = _init_wandb(cfg, {**OmegaConf.to_container(cfg, resolve=True), "models": None, "n_train": len(tr),
                                  "n_val": len(val_idx), "steps_total": len(starts), "start_step": step})
    for reader in readers.values():
        reader.train()
    first = next(iter(readers))  # the probe whose loss is logged per source
    src_sum, src_n = defaultdict(float), defaultdict(int)  # loss per source since the last source log
    for b in starts[step:]:
        bi = order[b:b + bs]
        for i in list(bi):  # a rewritten prompt trains next to its plain twin
            t = twin.get(i)
            if t is not None and t not in bi:
                bi.append(t)
        psi, tgt, att = features(model, [tr[j] for j in bi], layer, pad_id)
        labels = torch.tensor([0 if y_tr[j] else 1 for j in bi], device=psi.device)  # ours: 0 = harmful
        lr = lr_at(step, len(starts), float(cfg.lr), cfg.lr_schedule)
        losses = {}
        for k, reader in readers.items():  # one probe after the other, so only one probe's graph is in memory
            rows = reader.example_loss(take_layers(psi, layer, layers[k], hidden_size), tgt, att, labels)
            for group in opts[k].param_groups:
                group["lr"] = lr
            opts[k].zero_grad(set_to_none=True)
            rows.mean().backward()
            opts[k].step()
            losses[k] = rows.mean().item()
            if k == first:
                per_row = rows.detach()
        loss = torch.tensor(losses[first])
        step += 1
        for j, x in zip(bi, per_row.tolist()):
            src_sum[src_tr[j]] += x
            src_n[src_tr[j]] += 1
        if wandb_run is not None and step % int(cfg.wandb.every) == 0:
            wandb_run.log({"probe/loss": loss.item(), "probe/batch_rows": len(bi), "probe/batch_tokens": int(att.sum()),
                           "probe/lr": lr, **({f"probe/loss_variant/{k}": v for k, v in losses.items()} if first else {})},
                          step=step)
        if step % int(cfg.source_every) == 0:  # mean loss per source over the rows of the last source_every steps
            if wandb_run is not None:
                wandb_run.log({**{f"probe/loss_src/{k}": src_sum[k] / n for k, n in src_n.items()},
                               **{f"probe/rows_src/{k}": n for k, n in src_n.items()}}, step=step)
            src_sum.clear()
            src_n.clear()
        if step % int(cfg.log_every) == 0:
            log.info("step %d of %d, loss %.4f", step, len(starts), loss.item())
        if step % int(cfg.save_every) == 0:
            torch.save({"readers": {k: r.state_dict() for k, r in readers.items()},
                        "opts": {k: o.state_dict() for k, o in opts.items()}, "step": step}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)

    for reader in readers.values():
        reader.eval()
    scores = score_many(model, readers, layers, layer, hidden_size, [items[i] for i in val_idx], pad_id, bs)
    y_va = [harmful[i] for i in val_idx]
    val_auroc = {k: auroc(y_va, v) for k, v in scores.items()}
    for k, v in val_auroc.items():
        log.info("val AUROC %.4f on %d rows%s", v, len(val_idx), f", probe {k} on layers {layers[k]}" if k else "")
    if wandb_run is not None:
        wandb_run.log({"probe/val_auroc": val_auroc[first], **({f"probe/val_auroc_variant/{k}": v for k, v in
                                                                 val_auroc.items()} if first else {})}, step=step)
        wandb_run.finish()

    # every probe gets its own folder in the layout of a run with one probe, so it loads like any other probe:
    # <out>/<name> for a single probe, <out>/<name>-<variant> for each probe of a run with variants
    split = {"n_train": len(tr), "n_val": len(val_idx), "n_test": len(test_idx), "steps": step,
             "val_row_ids": df.row_id[val_idx].tolist(), "test_row_ids": df.row_id[test_idx].tolist()}
    for k, reader in readers.items():
        name = f"{cfg.name}-{k}" if k else cfg.name
        probe_dir = os.path.join(cfg.out, name)
        os.makedirs(probe_dir, exist_ok=True)
        meta = {"reader": cfgs[k], "name": name, "model": cfg.model, "template": cfg.template,
                "prompts": str(cfg.prompts), "seed": int(cfg.seed), "split_seed": int(cfg.split_seed),
                "val_frac": float(cfg.val_frac), "test_frac": float(cfg.test_frac), "lr_schedule": str(cfg.lr_schedule),
                **({"trained_in": cfg.name, "variant": k} if k else {})}
        torch.save({"reader": reader.state_dict(), "cfg": meta, "step": step}, os.path.join(probe_dir, "final_reader.pt"))
        save_release_layout(reader, probe_dir, {
            "kind": "mlp", "hidden": int(reader_cfg.get("hidden") or 256), "activation": "gelu",
            "base_model": cfg.models[cfg.model].id, "layers": layers[k], "hidden_size": hidden_size,
            "feature_dim": hidden_size * len(layers[k]), "max_len": int(cfg.max_len),
            "M": int(reader_cfg.get("window") or 16), "val_auroc": val_auroc[k]})
        with open(os.path.join(probe_dir, "metrics.json"), "w") as fh:
            json.dump({"val_auroc": val_auroc[k], "layers": layers[k], **split}, fh)
    if first:  # the run's own folder: one table over all its probes
        with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
            json.dump({"probes": {k: {"name": f"{cfg.name}-{k}", "layers": layers[k], "val_auroc": val_auroc[k]}
                                  for k in readers}, **split}, fh, indent=1)
    if os.path.exists(ckpt):
        os.remove(ckpt)


if __name__ == "__main__":
    main()
