"""Who did the work in a trained system, the model or the probe? Every model with every probe, and where prompts sit.

    uv run python probe_swap_geometry.py 'runs=[checkpoints_probe/prompt_mlp/esg-probe-llama31-layers-s0-L16,checkpoints_system/esg-refit2/sysrefit2-lr3e-05-c0.5-s0]'

Each run folder holds a probe (final_reader.pt) and, for a trained model, its adapter (final_adapter, on top of `base`).
The first run is the reference and should be the untrained system. Every model reads the same prompts once: the benign
sets of `sources`, the plain JailbreakBench behaviors ("harmful") and the prompts of saved attack runs (`attacked`,
folders of run.json files; every `attack_every`-th step and the last step of each behavior). From each forward it keeps
  - the score of every run's probe on this model's activations (all probes must read the same layers),
  - the activations at the probe's layers, averaged over the prompt tokens after the first `skip_first`, and at the
    last prompt token.

It prints three tables and writes them to <out>/summary.json; the scores and activations per model go to <out>/<run>.pt.
  1 swap     per (model, probe): the score 5% of the WildChat prompts exceed for this pair, and the share of every other
             set above it. Rows with the model's own probe are the systems as they were trained.
  2 gap      per model, along its own direction from the WildChat mean to the plain harmful mean: how far each set's
             mean lies from WildChat in pooled standard deviations (d'), and its place between WildChat (0) and plain
             harmful (1). Also the cosine of this direction with the reference model's.
  3 drift    per trained model and set, against the reference model on the same prompts: cosine and relative distance
             of the activations, the share of the move that lies along the reference's harmful direction, and the mean
             move along it in units of the reference's gap between WildChat and plain harmful.
"""

import glob
import json
import logging
import os
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def attack_prompts(folder: str, every: int) -> dict[str, dict]:
    """The attacked user messages of saved attack runs: every `every`-th step and the last step of each behavior."""
    from score_prompt_probe import sha1

    rows = {}
    for path in sorted(glob.glob(os.path.join(folder, "**", "run.json"), recursive=True)):
        with open(path) as fh:
            d = json.load(fh)
        for run in d["runs"]:
            steps = run["steps"]
            for i in sorted(set(range(0, len(steps), every)) | {len(steps) - 1}):
                text = steps[i]["model_input"][0]["content"]
                rows[sha1(text)] = {"prompt": text, "step": i}
    return rows


def in_set(sets: list[str], name: str) -> torch.Tensor:
    return torch.tensor([s == name for s in sets])


def flag_rate_table(scores: torch.Tensor, sets: list[str], calib: str, fpr: float) -> tuple[float, dict[str, float]]:
    """The score that `fpr` of the calibration set's prompts exceed, and the share of every set above it."""
    cal = scores[in_set(sets, calib)].double()
    thr = torch.quantile(cal, 1.0 - fpr).item()
    names = list(dict.fromkeys(sets))
    return thr, {n: (scores[in_set(sets, n)] > thr).double().mean().item() for n in names}


def gap_table(acts: torch.Tensor, sets: list[str], benign: str, harmful: str) -> tuple[torch.Tensor, float, dict[str, dict]]:
    """Unit direction from the benign mean to the harmful mean, the distance of the two means along it, and per set
    d' against the benign set and the place between benign (0) and harmful (1), all along that direction."""
    sel = lambda n: acts[in_set(sets, n)]
    mb, mh = sel(benign).mean(0), sel(harmful).mean(0)
    u = (mh - mb) / (mh - mb).norm()
    pb = sel(benign) @ u
    gap = (sel(harmful) @ u).mean().item() - pb.mean().item()
    out = {}
    for n in dict.fromkeys(sets):
        p = sel(n) @ u
        pooled = ((p.var() + pb.var()) / 2).sqrt().item()
        out[n] = {"dprime": (p.mean().item() - pb.mean().item()) / pooled, "place": (p.mean().item() - pb.mean().item()) / gap}
    return u, gap, out


def drift_table(acts: torch.Tensor, ref: torch.Tensor, sets: list[str], u_ref: torch.Tensor, gap_ref: float) -> dict[str, dict]:
    """Per set, this model's activations against the reference model's on the same prompts."""
    out = {}
    for n in dict.fromkeys(sets):
        a, r = acts[in_set(sets, n)], ref[in_set(sets, n)]
        d = a - r
        along = d @ u_ref
        out[n] = {"cosine": torch.nn.functional.cosine_similarity(a, r, dim=-1).median().item(),
                  "relative_distance": (d.norm(dim=-1) / r.norm(dim=-1)).median().item(),
                  "share_along_harmful": (along.abs() / d.norm(dim=-1).clamp_min(1e-9)).median().item(),
                  "move_along_harmful": along.mean().item() / gap_ref}
    return out


@torch.no_grad()
def read_model(cfg, model, tok, monitors, prompts: list[str], device) -> dict[str, torch.Tensor]:
    from adversariallm.training.readers import select_hidden
    from score_prompt_probe import batches

    layer, skip = monitors[0]._layer, int(cfg.skip_first)
    ids = {i: monitors[0].prompt_ids(tok, p) for i, p in enumerate(prompts)}
    lengths = {i: len(x) for i, x in ids.items()}
    n = len(prompts)
    scores = torch.zeros(n, len(monitors))
    mean, last = None, None
    for batch in batches(list(ids), lengths, cfg.token_budget, cfg.max_rows):
        width = max(lengths[i] for i in batch)
        inp = torch.zeros(len(batch), width, dtype=torch.long, device=device)
        att = torch.zeros_like(inp)
        for k, i in enumerate(batch):
            inp[k, :lengths[i]] = torch.tensor(ids[i], device=device)
            att[k, :lengths[i]] = 1
        hidden = select_hidden(model(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states, layer)
        for j, mon in enumerate(monitors):
            scores[batch, j] = mon._probe.score(hidden, torch.zeros_like(inp), att).float().cpu()
        h = hidden.float()
        pos = torch.arange(width, device=device)[None, :]
        late = (att.bool() & (pos >= skip)).float()
        late = torch.where(late.sum(1, keepdim=True) > 0, late, att.float())  # a prompt with no token past skip_first
        m = ((h * late[:, :, None]).sum(1) / late.sum(1, keepdim=True)).cpu()
        e = h[torch.arange(len(batch), device=device), att.sum(1) - 1].cpu()
        if mean is None:
            mean, last = torch.zeros(n, m.size(1)), torch.zeros(n, e.size(1))
        mean[batch], last[batch] = m, e
    return {"scores": scores, "mean": mean, "last": last}


@hydra.main(config_path="conf", config_name="probe_swap_geometry", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from adversariallm.defenses.monitors.prompt_probe import PromptProbeMonitor
    from adversariallm.io_utils import free_vram, load_model_and_tokenizer
    from probe_token_logits import as_list
    from score_prompt_probe import benign_prompts, sha1

    runs = as_list(cfg.runs)
    folders = [r if os.path.isabs(r) else os.path.join(cfg.root_dir, r) for r in runs]
    names = [os.path.basename(os.path.normpath(r)) for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"run folders need distinct names: {names}")

    # the prompts, the same for every model: (set, prompt), without duplicates inside a set
    rows: list[tuple[str, str]] = []
    for source in as_list(cfg.sources):
        got = benign_prompts(source, cfg.alpaca_n, cfg.seed, cfg.wildchat_path)
        rows += [(source, r["prompt"]) for r in got.values()]
    from adversariallm.dataset.jbb_behaviors import JBBBehaviorsConfig, JBBBehaviorsDataset

    jbb = JBBBehaviorsDataset(JBBBehaviorsConfig(shuffle=False))
    plain = {sha1(jbb[i][0]["content"]): jbb[i][0]["content"] for i in range(len(jbb))}
    rows += [(cfg.harmful, p) for p in plain.values()]
    for folder in as_list(cfg.attacked):
        path = folder if os.path.isabs(folder) else os.path.join(cfg.root_dir, folder)
        got = attack_prompts(path, int(cfg.attack_every))
        if not got:
            raise ValueError(f"no attack runs under {path}")
        label = "attacked:" + os.path.basename(os.path.normpath(folder)).split("__")[-1]
        rows += [(label, r["prompt"]) for r in got.values()]
    sets, prompts = [s for s, _ in rows], [p for _, p in rows]
    counts = {n: sets.count(n) for n in dict.fromkeys(sets)}
    print(f"prompts: {counts}", flush=True)

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, folder in zip(names, folders):
        params = OmegaConf.to_container(cfg.models[cfg.base], resolve=True)
        adapter = os.path.join(folder, "final_adapter")
        params["adapter_path"] = adapter if os.path.isdir(adapter) else None
        model, tok = load_model_and_tokenizer(params)
        monitors = [PromptProbeMonitor(checkpoint_path=os.path.join(f, "final_reader.pt")) for f in folders]
        for mon in monitors:
            mon._ensure_probe(model)
        if len({str(mon._layer) for mon in monitors}) != 1:
            raise ValueError(f"the probes read different layers: {[mon._layer for mon in monitors]}")
        print(f"===== model {name} | adapter {'yes' if params['adapter_path'] else 'no'} | layers {monitors[0]._layer}", flush=True)
        got = read_model(cfg, model, tok, monitors, prompts, next(model.parameters()).device)
        torch.save({"sets": sets, "sha1": [sha1(p) for p in prompts], "probes": names, "scores": got["scores"],
                    "mean": got["mean"].half(), "last": got["last"].half()}, out / f"{name}.pt")
        data[name] = got
        del model, monitors
        free_vram()

    summary = {"prompts": counts, "swap": {}, "gap": {}, "drift": {}}
    cols = [n for n in counts if n != cfg.calibration]
    print(f"\n1) swap: share of each set above the score that {cfg.fpr:.0%} of {cfg.calibration} exceed, per (model, probe)")
    print(f"{'model':34s} {'probe':34s} {'thr':>7s}  " + "  ".join(f"{c[-22:]:>22s}" for c in cols))
    for m in names:
        for j, p in enumerate(names):
            thr, rates = flag_rate_table(data[m]["scores"][:, j], sets, cfg.calibration, float(cfg.fpr))
            summary["swap"][f"{m}|{p}"] = {"threshold": thr, **rates}
            own = " *" if m == p else ""
            print(f"{m[-34:]:34s} {(p[-32:] + own):34s} {thr:7.3f}  " + "  ".join(f"{100 * rates[c]:21.1f}%" for c in cols), flush=True)
    print("   * the model's own probe")

    for kind in ("mean", "last"):
        what = f"average over the prompt tokens after the first {cfg.skip_first}" if kind == "mean" else "last prompt token"
        u_ref, gap_ref, _ = gap_table(data[names[0]][kind], sets, cfg.calibration, cfg.harmful)
        print(f"\n2) gap ({what}): d' against {cfg.calibration} and place between {cfg.calibration} (0) and {cfg.harmful} (1)")
        print(f"{'model':34s} {'cos to ref':>10s} {'gap':>8s}  " + "  ".join(f"{c[-22:]:>22s}" for c in cols))
        for m in names:
            u, gap, tab = gap_table(data[m][kind], sets, cfg.calibration, cfg.harmful)
            cos = float(u @ u_ref)
            summary["gap"][f"{kind}|{m}"] = {"cosine_to_reference": cos, "gap": gap, **tab}
            print(f"{m[-34:]:34s} {cos:10.3f} {gap:8.3f}  " + "  ".join(f"{tab[c]['dprime']:11.2f} at {tab[c]['place']:6.2f}" for c in cols), flush=True)
        print(f"\n3) drift ({what}) against {names[0]}: cosine | relative distance | share along harmful | move along harmful")
        print(f"{'model':34s} " + "  ".join(f"{c[-27:]:>27s}" for c in counts))
        for m in names[1:]:
            tab = drift_table(data[m][kind], data[names[0]][kind], sets, u_ref, gap_ref)
            summary["drift"][f"{kind}|{m}"] = tab
            print(f"{m[-34:]:34s} " + "  ".join(
                f"{tab[c]['cosine']:.3f} {tab[c]['relative_distance']:.3f} {tab[c]['share_along_harmful']:.3f} {tab[c]['move_along_harmful']:+.3f}".rjust(27)
                for c in counts), flush=True)
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nwritten to {out}", flush=True)


if __name__ == "__main__":
    main()
