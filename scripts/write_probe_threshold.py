"""Write the operating point of a prompt probe next to it, for the prompt_probe defense.

Run on a login node of the MPI cluster, from the AdversariaLLM folder:

    .venv/bin/python scripts/write_probe_threshold.py esg-probe-llama31-v2-s0

Reads outputs/eval/prompt_probe/<probe>/alpaca.0-of-1.jsonl (score_prompt_probe.py: 2,000 Alpaca prompts) and writes
checkpoints_probe/prompt_mlp/<probe>/threshold_1pct.json with the score that --fpr of them exceed.
"""

import argparse
import json


def threshold(scores: list[float], fpr: float) -> float:
    """The (1 - fpr) quantile with linear interpolation, as numpy.quantile."""
    s = sorted(scores)
    pos = (1 - fpr) * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe")
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--scores", default="outputs/eval/prompt_probe/{probe}/alpaca.0-of-1.jsonl")
    ap.add_argument("--out", default="checkpoints_probe/prompt_mlp/{probe}/threshold_{pct}pct.json")
    a = ap.parse_args()
    path = a.scores.format(probe=a.probe)
    with open(path) as fh:
        scores = [json.loads(line)["score"] for line in fh]
    out = a.out.format(probe=a.probe, pct=f"{100 * a.fpr:g}")
    with open(out, "w") as fh:
        json.dump({"threshold": threshold(scores, a.fpr), "fpr": a.fpr, "n": len(scores), "scores": path,
                   "unit": "probe logit"}, fh, indent=1)
    print(f"{a.probe}: threshold {threshold(scores, a.fpr):.4f} at {a.fpr:.1%} of {len(scores)} prompts -> {out}")


if __name__ == "__main__":
    main()
