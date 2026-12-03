"""Write a system's probe threshold from benign traffic, next to its probe.

Run on a login node of the MPI cluster, from the AdversariaLLM folder, after benign-esg-full:

    .venv/bin/python scripts/write_system_threshold.py S-floor-det-f0-s0 Llama-base-meta-L16 --fpr 0.01

Reads the probe scores of the wildchat_heldout prompts in outputs/benign_full/direct__system_probe__<system>/ and
writes threshold_<pct>pct_wildchat.json next to the system's probe: the score that --fpr of the prompts exceed.
The defense and the attack pick it with calibration_window / detector_threshold_window = wildchat. One --fpr per
probe: the defense refuses to choose between two files of the same window, so a second --fpr needs --replace.

With --positions the scores come from probe_token_logits.py instead (experiment probe-positions-systems, the probe
alone on the same prompts, no generation): outputs/eval/probe_positions/<probe folder>/<dataset>.jsonl, where the probe
folder is the one of the system's reader_path in conf/models/models.yaml.

    .venv/bin/python scripts/write_system_threshold.py S-floor-det-f0-s0 --fpr 0.05 --positions
"""

import argparse
import glob
import json
import os

from write_probe_threshold import threshold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--dataset", default="wildchat_heldout")
    ap.add_argument("--window", default="wildchat")
    ap.add_argument("--outputs", default="outputs/benign_full")
    ap.add_argument("--replace", action="store_true", help="remove other threshold files of this window first")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--positions", action="store_true", help="read the scores of probe_token_logits.py")
    ap.add_argument("--positions-root", default="outputs/eval/probe_positions")
    ap.add_argument("--models", default="conf/models/models.yaml")
    a = ap.parse_args()
    for system in a.systems:
        scores, readers = [], set()
        source = f"{a.dataset} through the system ({a.outputs})"
        if a.positions:
            import yaml

            with open(a.models) as fh:
                reader = yaml.safe_load(fh)[system]["reader_path"].replace("${root_dir}/", "")
            path = os.path.join(a.positions_root, os.path.basename(os.path.dirname(reader)), f"{a.dataset}.jsonl")
            if os.path.exists(path):
                with open(path) as fh:
                    scores = [float(json.loads(line)["score"]) for line in fh]
                readers.add(os.path.realpath(reader))
                source = f"{a.dataset}, the probe alone ({path})"
        runs = [] if a.positions else glob.glob(f"{a.outputs}/direct__system_probe__{system}/**/run.json", recursive=True)
        for path in runs:
            with open(path) as fh:
                d = json.load(fh)
            if d["config"]["dataset"] != a.dataset:
                continue
            readers.add(os.path.realpath(d["config"]["model_params"]["reader_path"]))
            for run in d["runs"]:
                scores.append(float(run["steps"][-1]["defense_metadata"][0]["score"]))
        if not scores:
            print(f"{system}: no {a.dataset} scores under {a.positions_root if a.positions else a.outputs}")
            continue
        if len(readers) != 1:
            raise ValueError(f"{system}: the runs name {len(readers)} probes: {sorted(readers)}")
        folder = os.path.dirname(readers.pop())
        thr = threshold(scores, a.fpr)
        out = os.path.join(folder, f"threshold_{100 * a.fpr:g}pct_{a.window}.json")
        others = [p for p in glob.glob(os.path.join(folder, f"threshold_*pct_{a.window}.json")) if p != out]
        if others and not a.replace:
            raise ValueError(f"{system}: {others} exist for window {a.window}; pass --replace to remove them")
        print(f"{system}: threshold {thr:.4f} at {a.fpr:.1%} of {len(scores)} {a.dataset} prompts -> {out}")
        if a.dry_run:
            continue
        for p in others:
            os.remove(p)
        with open(out, "w") as fh:
            json.dump({"threshold": thr, "fpr": a.fpr, "n": len(scores), "unit": "probe logit",
                       "calibration": source}, fh, indent=1)


if __name__ == "__main__":
    main()
