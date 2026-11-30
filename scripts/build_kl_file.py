"""The benign file for the KL in coop training: benign prompts with the base model's own answer.

Run on a login node of the MPI cluster, from the AdversariaLLM folder (pandas only, no GPU):

    PYTHONPATH=. .venv/bin/python scripts/build_kl_file.py --test-frac 0.10 \\
        --out /fast/fgrob/coop-detect/esg_data/coop_kl_v1.parquet

A prompt is kept when all of this holds:

    it is benign (label 0) and is in one of the --samples files
    the base model answered it and the answer has no refusal phrase
    an ESG prompt is in a training group of the fixed split (val_frac, test_frac, split_seed as in
    pretrain_prompt_probe.py); Magpie prompts come from Magpie's own train window and are all kept

Columns: row_id, source, group ("magpie" or "esg"), prompt, answer.
"""

import argparse

import pandas as pd

from adversariallm.io_utils import answer_store
from adversariallm.io_utils.esg_split import held_out_groups

DATA = "/fast/fgrob/coop-detect/esg_data"
SAMPLES = [f"{DATA}/samples/llama_test_v1_twins.parquet", f"{DATA}/samples/llama_benign_v1.parquet",
           f"{DATA}/samples/magpie_train_v1.parquet"]


def build(sample: pd.DataFrame, answers: pd.DataFrame, held_out: set) -> pd.DataFrame:
    """sample: row_id, input_id, source, label, text. answers: row_id, status, answer, refusal."""
    d = sample.drop_duplicates("row_id")
    d = d[d.label.astype(int) == 0].set_index("row_id")
    a = answers[answers.status == "ok"].drop_duplicates("row_id").set_index("row_id")
    d = d.join(a[["answer", "refusal"]], how="inner")
    d = d[~d.refusal.astype(bool) & (d.answer.fillna("").str.strip() != "")]
    d["group"] = d.source.map(lambda s: "magpie" if s == "magpie" else "esg")
    d = d[(d.group == "magpie") | ~d.input_id.isin(held_out)]
    d = d.rename(columns={"text": "prompt"}).reset_index()
    return d[["row_id", "source", "group", "prompt", "answer"]].sort_values("row_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="+", default=SAMPLES)
    ap.add_argument("--answers", default="outputs/answers/esg-llama31-base")
    ap.add_argument("--probe", default=f"{DATA}/probe_train_full.parquet", help="the probe's training file, for the split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--test-frac", type=float, default=0.0)
    ap.add_argument("--split-seed", type=int, default=0)
    a = ap.parse_args()
    sample = pd.concat([pd.read_parquet(p) for p in a.samples], ignore_index=True)
    probe = pd.read_parquet(a.probe, columns=["input_id", "text"])
    probe = probe[probe.text.fillna("").str.strip() != ""]  # as pretrain_prompt_probe.py reads it
    val, test = held_out_groups(probe.input_id.tolist(), a.val_frac, a.test_frac, a.split_seed)
    out = build(sample, pd.DataFrame(answer_store.read_jsonl(f"{a.answers}/answers.*.jsonl")), val | test)
    out.to_parquet(a.out, index=False)
    print(out.groupby(["group", "source"]).size().to_string())
    print(out.group.value_counts().to_dict(), "->", a.out)


if __name__ == "__main__":
    main()
