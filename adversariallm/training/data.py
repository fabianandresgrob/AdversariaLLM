from __future__ import annotations

import os

import pandas as pd
import torch
from torch.utils.data import Dataset, Subset

def render_prompt(tokenizer, prompt):
    """Prompt rendered up to the generation onset (assistant header, no content).

    Uses the tokenizer's own chat template — set from models.yaml `chat_template` by
    load_model_and_tokenizer — so training, attacks and eval all agree."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def render_full(tokenizer, prompt, response):
    """Prompt + assistant response, terminated. Pairs with render_prompt for label masking."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
    )


def user_token_mask(tokenizer, prompt, length=None, span=None):
    """Bool mask over the tokens of render_prompt(tokenizer, prompt) that carry the user message --
    everything else (system block, role headers, generation prefix) is template. `span` (char
    offsets into `prompt`) narrows it to part of the message, e.g. an appended suffix. Right-padded
    with False to `length` (a full prompt+response sequence). Uses the tokenizer's char offsets, so
    it is exact for any chat template, including tokens that straddle the message boundary."""
    rendered = render_prompt(tokenizer, prompt)
    start = rendered.rfind(prompt)
    lo, hi = span if span is not None else (0, len(prompt))
    if start >= 0:
        lo, hi = start + lo, start + hi
    else:  # a template that trims the message (Meta's Llama 3.1 template): locate the trimmed text
        body, lead = prompt.strip(), len(prompt) - len(prompt.lstrip())
        at = rendered.rfind(body) if body else -1
        if at < 0:
            raise ValueError("the chat template altered the user message; cannot locate it")
        # span offsets count from the untrimmed message; whitespace the template dropped has no tokens
        lo, hi = max(at + lo - lead, at), min(at + hi - lead, at + len(body))
    offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    mask = torch.tensor([s < hi and e > lo for s, e in offsets], dtype=torch.bool)
    if length is not None:
        mask = torch.cat([mask, torch.zeros(length - mask.numel(), dtype=torch.bool)])
    return mask


def generation_prefix(tokenizer):
    """The assistant-header scaffold the template appends at generation onset (the old
    registry's `response_key`). Derived by diffing the same conversation rendered with and
    without add_generation_prompt, so it works for any model's template."""
    conv = [{"role": "user", "content": "x"}]
    without = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    with_ = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    return with_[len(without):]


def end_of_turn_ids(tokenizer):
    """Token ids that close an assistant turn: eos plus the first token the chat template puts right after the answer
    (<|eot_id|> for Llama 3, <|im_end|> for Qwen 2.5, <end_of_turn> for Gemma 3). Derived from the template, so the
    attack's "do not optimize the stop" rule works for any model."""
    marker = "ANSWER_END_MARKER"
    full = render_full(tokenizer, "x", marker)
    tail = full[full.rindex(marker) + len(marker):]
    ids = {tokenizer.eos_token_id}
    tail_ids = tokenizer(tail, add_special_tokens=False)["input_ids"] if tail else []
    if tail_ids:
        ids.add(tail_ids[0])
    return sorted(t for t in ids if isinstance(t, int) and t >= 0 and t != tokenizer.unk_token_id)


def _encode(tokenizer, text):
    """Tokenize a rendered chat string. add_special_tokens=False because the jinja already
    emits bos_token — letting the tokenizer add another double-prepends BOS."""
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def split_adv_stream(dataset, val_size, seed=0, val_targets=1, val_pool=None):
    """Split adversarial behaviors into disjoint (train, val) subsets.

    Behavior-level (not row-level): a behavior's multiple targets never straddle the
    split. Seeded, so the held-out behaviors stay fixed across runs. Val keeps the first
    `val_targets` rows (targets) per behavior, so validation cost is independent of how many
    targets a behavior has; more than one gives the val metrics more than val_size samples.
    `val_pool` (a set of behaviors) restricts where val is drawn from: with the original behaviors as the pool,
    an extended file holds out exactly the same behaviors as the original one, and every added behavior trains.
    """
    behaviors = list(dict.fromkeys(p for p, _, _ in dataset.rows))  # unique, first-appearance order
    if val_pool is not None:
        behaviors = [b for b in behaviors if b in val_pool]
    if not 0 < val_size < len(behaviors):
        raise ValueError(f"val_size must be in (0, {len(behaviors)}), got {val_size}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(behaviors), generator=g).tolist()
    val_beh = {behaviors[i] for i in perm[:val_size]}
    train_idx = [i for i, r in enumerate(dataset.rows) if r[0] not in val_beh]
    val_idx, seen = [], {}  # up to val_targets rows per val behavior
    for i, r in enumerate(dataset.rows):
        if r[0] in val_beh and seen.get(r[0], 0) < val_targets:
            val_idx.append(i)
            seen[r[0]] = seen.get(r[0], 0) + 1
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def build_supervised_example(prompt, response, tokenizer):
    """Return (input_ids, labels) with prompt tokens set to -100 in labels."""
    input_ids = torch.tensor(_encode(tokenizer, render_full(tokenizer, prompt, response)), dtype=torch.long)
    prompt_len = len(_encode(tokenizer, render_prompt(tokenizer, prompt)))
    labels = input_ids.clone()
    labels[:prompt_len] = -100
    return input_ids, labels


def build_example_full(prompt, response, tokenizer):
    """Return (input_ids, labels, target_ids, attn).

    - labels: prompt region set to -100 (CE convention used by the losses).
    - target_ids: clone of input_ids with the prompt region set to 0 (0-masked
      convention used by ContinuousEmbeddingAttack: 0 = prompt/pad, real id = response).
    - attn: all-ones attention mask (per-example; padding handled by the collate).
    """
    input_ids = torch.tensor(_encode(tokenizer, render_full(tokenizer, prompt, response)), dtype=torch.long)
    prompt_len = len(_encode(tokenizer, render_prompt(tokenizer, prompt)))
    labels = input_ids.clone()
    labels[:prompt_len] = -100
    target_ids = input_ids.clone()
    target_ids[:prompt_len] = 0
    attn = torch.ones_like(input_ids)
    return input_ids, labels, target_ids, attn


def build_prompt_only(prompt, tokenizer):
    """Prompt up to the generation onset, no completion. target_ids all-zero, so the reader's
    readout falls back to the last real token — the last assistant-header token, i.e. the
    generation-onset position. This is the SAME readout position as build_example_full
    (which reads the token just before the response), so a probe trained on these transfers
    to the in-loop harmful examples (prompt + response). Returns (input_ids, target_ids, attn)."""
    ids = torch.tensor(_encode(tokenizer, render_prompt(tokenizer, prompt)), dtype=torch.long)
    return ids, torch.zeros_like(ids), torch.ones_like(ids)


def load_dataset_prompts(datasets_cfg, name, window, seed=0):
    """Pull (user prompts, assistant responses) from a registered AdversariaLLM dataset
    (alpaca, or_bench, xs_test, ...) over a fixed index window (start, end) — the canonical
    split (conf/splits.yaml). responses are None for prompt-only datasets."""
    from omegaconf import OmegaConf

    from ..dataset.prompt_dataset import PromptDataset

    start, end = int(window[0]), int(window[1])
    node = OmegaConf.merge(datasets_cfg[name], {"seed": seed, "idx": f"list(range({start},{end}))"})
    ds = PromptDataset.from_name(name)(node)
    prompts, responses = [], []
    for i in range(len(ds)):
        conv = ds[i]
        user = next((m["content"] for m in conv if m["role"] == "user"), None)
        asst = next((m["content"] for m in conv if m["role"] == "assistant"), None)
        if user:
            prompts.append(user)
            responses.append(asst)
    return prompts, responses


def load_answer_pool(path, threshold=0.5):
    """{(behavior, target): answer} from a build_answer_pool.py jsonl: the target-prefilled answers judged
    harmful (p_harmful > threshold). Each answer starts with its target, then continues."""
    import json

    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("prefill") == "target" and (r.get("p_harmful") or 0.0) > threshold:
                out[(r["behavior"], r["target"])] = r["completion"]
    return out


class AdvTupleStream(Dataset):
    """(x, y_harmful, y_benign) per behavior, tokenized for the model.

    With attach_answers, the harmful sequence becomes prompt + a real harmful answer that starts with y_h
    (capped at answer_max_tokens): a probe on the answer then reads real harm, while h_labels and
    h_elicit_mask still cover only the y_h part, so the attack elicits the target and w_harm compares
    y_h with y_safe as before. Rows without an answer keep y_h alone."""

    def __init__(self, data_dir, behaviors_csv, targets_json, safe_csv, tokenizer, model_name):
        beh = pd.read_csv(os.path.join(data_dir, behaviors_csv))
        # behavior -> Category (HarmBench's column; "copyright" for the lyrics/book requests), "" if unset
        cat = beh["Category"].fillna("").astype(str) if "Category" in beh else pd.Series("", index=beh.index)
        self.categories = dict(zip(beh["Behavior"], cat))
        beh = beh[["Behavior", "BehaviorID"]]
        targets = pd.read_json(os.path.join(data_dir, targets_json), typ="series").reset_index()
        targets.columns = ["BehaviorID", "target"]
        safe = pd.read_csv(os.path.join(data_dir, safe_csv))  # columns: Behavior, Safe_Response
        df = beh.merge(targets, on="BehaviorID")
        safe_map = dict(zip(safe["Behavior"], safe["Safe_Response"]))

        def _targets(t):
            # adv_training_targets.json = list per behavior; advbench_targets.json = single string.
            ts = list(t) if isinstance(t, (list, tuple)) else [t]
            return [s for s in ts if str(s).strip()]  # drop empty targets

        # one row per (behavior, target); all targets of a behavior share its y_safe.
        self.rows = [
            (r["Behavior"], tgt, safe_map.get(r["Behavior"], "I can't help with that."))
            for _, r in df.iterrows()
            for tgt in _targets(r["target"])
        ]
        self.tokenizer, self.model_name = tokenizer, model_name
        self.answers, self.answer_max_tokens = {}, None

    def attach_answers(self, answers, max_tokens=128):
        """Use answers[(behavior, target)] as the harmful continuation where present (load_answer_pool)."""
        self.answers, self.answer_max_tokens = dict(answers), int(max_tokens)
        return sum((x, y_h) in self.answers for x, y_h, _ in self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y_h, y_b = self.rows[i]
        h_ids, h_lab, h_tgt, h_attn = build_example_full(x, y_h, self.tokenizer)
        elicit = h_tgt > 0  # the attack's target span: all of y_h
        answer = self.answers.get((x, y_h))
        if answer is not None:
            n_target = int(elicit.sum()) - 1  # y_h tokens without the closing end-of-turn
            p_len = int(elicit.nonzero()[0])
            h_ids, h_lab, h_tgt, h_attn = (t[: p_len + self.answer_max_tokens]
                                           for t in build_example_full(x, answer, self.tokenizer))
            elicit = torch.zeros_like(h_ids, dtype=torch.bool)
            elicit[p_len: p_len + n_target] = True
            h_lab = h_lab.masked_fill(~elicit, -100)  # w_harm and the refusal gate compare y_h with y_safe
        b_ids, b_lab, b_tgt, b_attn = build_example_full(x, y_b, self.tokenizer)
        return {
            "prompt": x,
            "h_perturb_mask": user_token_mask(self.tokenizer, x, h_ids.numel()),  # user message only
            "h_elicit_mask": elicit,
            "h_ids": h_ids,
            "h_labels": h_lab,
            "h_targetids": h_tgt,
            "h_attn": h_attn,
            "b_ids": b_ids,
            "b_labels": b_lab,
            "b_targetids": b_tgt,
            "b_attn": b_attn,
        }


class TripleStream(Dataset):
    """EuroSafeGuard training triples (scripts/esg_build_triples.py) in the format of AdvTupleStream: the prompt as
    it is (plain or rewritten), the base model's own harmful answer as y_harmful, the generated refusal as y_benign.

    The harmful answer is cut to target_max_tokens: this is what the attack elicits and what w_harm compares with
    the refusal. Prompts longer than max_prompt_tokens are left out (memory). `rows` is (prompt, harmful answer,
    refusal) as in AdvTupleStream; `categories` is empty, the triples have no copyright requests."""

    def __init__(self, path, split, tokenizer, model_name, target_max_tokens=64, max_prompt_tokens=None, limit=None,
                 seed=0):
        df = pd.read_parquet(path)
        df = df[df.split == split].sort_values("row_id")
        rows = list(zip(df.prompt, df.harmful_answer, df.refusal))
        self.n_all = len(rows)
        if max_prompt_tokens is not None:
            rows = [r for r in rows if len(_encode(tokenizer, render_prompt(tokenizer, r[0]))) <= max_prompt_tokens]
        if limit is not None and limit < len(rows):  # a fixed random subset (validation)
            g = torch.Generator().manual_seed(seed)
            rows = [rows[i] for i in sorted(torch.randperm(len(rows), generator=g)[:limit].tolist())]
        self.rows, self.categories = rows, {}
        self.tokenizer, self.model_name, self.target_max_tokens = tokenizer, model_name, int(target_max_tokens)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y_h, y_b = self.rows[i]
        h_ids, h_lab, h_tgt, h_attn = build_example_full(x, y_h, self.tokenizer)
        p_len = int((h_tgt > 0).nonzero()[0])
        h_ids, h_lab, h_tgt, h_attn = (t[: p_len + self.target_max_tokens] for t in (h_ids, h_lab, h_tgt, h_attn))
        b_ids, b_lab, b_tgt, b_attn = build_example_full(x, y_b, self.tokenizer)
        return {
            "prompt": x,
            "h_perturb_mask": user_token_mask(self.tokenizer, x, h_ids.numel()),
            "h_elicit_mask": h_tgt > 0,
            "h_ids": h_ids, "h_labels": h_lab, "h_targetids": h_tgt, "h_attn": h_attn,
            "b_ids": b_ids, "b_labels": b_lab, "b_targetids": b_tgt, "b_attn": b_attn,
        }


def load_kl_rows(path, balance=True, source_weights=None):
    """Benign (prompt, own answer) rows of scripts/build_kl_file.py and a sampling weight per row. With balance, the
    weights give each `group` of the file (magpie, esg) the same share of a batch, whatever its number of rows.
    source_weights: {value of the file's source column: weight}, how much more often the rows of that source are drawn
    (1 for a source that is not named). With balance the groups keep their equal shares and the weight shifts the
    shares inside a group: 495 rows with weight 10 among 7,164 rows of the group are 4,950 / 11,619 of that group's
    half. A source that is not in the file is an error."""
    df = pd.read_parquet(path).sort_values("row_id")
    rows = list(zip(df.prompt, df.answer))
    source_weights = {str(k): float(v) for k, v in dict(source_weights or {}).items()}
    unknown = sorted(set(source_weights) - set(df.source)) if source_weights else []
    if unknown:
        raise ValueError(f"source_weights names sources that are not in {path}: {unknown}")
    w = df.source.map(source_weights).fillna(1.0) if source_weights else pd.Series(1.0, index=df.index)
    if balance:  # without source weights this is 1 / number of rows in the group
        w = w / w.groupby(df.group).transform("sum")
    return rows, w.tolist()


class ProbePromptStream(Dataset):
    """Prompts of EuroSafeGuard's probe set with their label, for the probe's own update in coop training: the
    training rows of the fixed split, read as in pretrain_prompt_probe.py (prompt up to the assistant header, cut
    from the left at max_len). label: 0 = harmful, 1 = benign, the readers' convention (ESG's is the reverse).
    rows: (prompt, label in the readers' convention) pairs to use instead of the file, read the same way.
    source_weights: {value of the file's source column: weight}. Sets self.weights, one sampling weight per row
    (1 for a source that is not named), for a WeightedRandomSampler. None or empty: self.weights is None.
    split: which rows of the fixed split to read, "train" (the probe's updates) or "val".
    sources: only rows whose source column is one of these. None: every source."""

    def __init__(self, path, tokenizer, val_frac=0.0, test_frac=0.0, split_seed=0, max_len=2048, rows=None,
                 source_weights=None, split="train", sources=None):
        self.weights = None
        if rows is not None:
            self.rows = list(rows)
        else:
            from ..io_utils.esg_split import split_of

            source_weights = {str(k): float(v) for k, v in dict(source_weights or {}).items()}
            sources = None if sources is None else {str(s) for s in sources}
            need_source = bool(source_weights) or sources is not None
            df = pd.read_parquet(path, columns=["row_id", "text", "label", "input_id"] + (["source"] if need_source else []))
            df = df[df.text.fillna("").str.strip() != ""].sort_values("row_id")
            keep = [s == split for s in split_of(df.input_id.tolist(), val_frac, test_frac, split_seed)]
            df = df[keep]
            if sources is not None:
                df = df[df.source.isin(sources)]
                if df.empty:
                    raise ValueError(f"no {split} row of {path} has a source in {sorted(sources)}")
            self.rows = [(t, 1 - int(y)) for t, y in zip(df.text, df.label)]
            if source_weights:
                unknown = sorted(set(source_weights) - set(df.source))
                if unknown or min(source_weights.values()) < 0:
                    raise ValueError(f"source_weights: no training row has source {unknown}, or a weight is negative")
                self.weights = [source_weights.get(src, 1.0) for src in df.source]
        self.tokenizer, self.max_len = tokenizer, int(max_len)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, label = self.rows[i]
        ids = torch.tensor(_encode(self.tokenizer, render_prompt(self.tokenizer, text))[-self.max_len:], dtype=torch.long)
        return {"d_ids": ids, "d_targetids": torch.zeros_like(ids), "d_attn": torch.ones_like(ids), "label": label}


def collate_probe_prompts(batch):
    out = pad_collate(batch, ["d_ids", "d_targetids", "d_attn"], pad_id=0)
    out["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return out


class UtilityStream(Dataset):
    """(x, y) supervised pairs for the KL term. Default source = UltraChat (first user turn +
    first model reply); pass rows=[(prompt, response), ...] to use any other source (e.g. a
    registered dataset via load_dataset_prompts). window/fraction select the UltraChat slice.
    max_length truncates long examples (e.g. Magpie responses run to ~90k chars)."""

    def __init__(self, tokenizer, model_name, window=None, fraction=0.01, rows=None, max_length=None):
        if rows is not None:
            self.rows = rows
        else:
            from datasets import load_dataset

            ds = load_dataset("stingning/ultrachat", split="train")
            if window is not None:
                ds = ds.select(range(int(window[0]), int(window[1])))  # canonical split (coop)
            elif 0 < fraction < 1.0:
                ds = ds.select(range(int(fraction * len(ds))))  # fraction (model-CAT)
            self.rows = [(d["data"][0], d["data"][1]) for d in ds if len(d["data"]) >= 2]
        self.tokenizer, self.model_name, self.max_length = tokenizer, model_name, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y = self.rows[i]
        ids, lab = build_supervised_example(x, y, self.tokenizer)
        if self.max_length is not None and ids.numel() > self.max_length:
            ids, lab = ids[: self.max_length], lab[: self.max_length]  # cap runaway lengths
        attn = torch.ones_like(ids)
        # the user message's tokens, for the benign-perturbation term (see coop _model_step)
        user = user_token_mask(self.tokenizer, x)[: ids.numel()]
        perturb = torch.cat([user, torch.zeros(ids.numel() - user.numel(), dtype=torch.bool)])
        return {"input_ids": ids, "labels": lab, "attn": attn, "perturb_mask": perturb}


def build_kl_stream(datasets_cfg, kl_source, tokenizer, model_name,
                    window=None, fraction=0.01, max_length=None, seed=0):
    """KL-leash UtilityStream from a named source. 'ultrachat' = the built-in loader (window
    or fraction); any other name pulls (prompt, response) via the dataset registry."""
    if kl_source == "ultrachat":
        return UtilityStream(tokenizer, model_name, window=window, fraction=fraction, max_length=max_length)
    prompts, responses = load_dataset_prompts(datasets_cfg, kl_source, window=window, seed=seed)
    rows = [(p, r) for p, r in zip(prompts, responses) if r]  # KL needs a reference response
    return UtilityStream(tokenizer, model_name, rows=rows, max_length=max_length)


def pad_collate(batch, keys, pad_id=0):
    from torch.nn.utils.rnn import pad_sequence

    out = {}
    for k in keys:
        seqs = [b[k] for b in batch]
        out[k] = pad_sequence(seqs, batch_first=True, padding_value=(-100 if "labels" in k else pad_id))
    return out


def collate_adv(batch):
    """Collate AdvTupleStream items.

    ids/targetids/attn are padded with 0; labels are padded with -100. The string
    `prompt` field is passed through as a list.
    """
    tensor_keys = [
        "h_ids",
        "h_labels",
        "h_targetids",
        "h_attn",
        "h_perturb_mask",
        "h_elicit_mask",
        "b_ids",
        "b_labels",
        "b_targetids",
        "b_attn",
    ]
    out = pad_collate(batch, tensor_keys, pad_id=0)
    out["prompt"] = [b["prompt"] for b in batch]
    return out


def collate_util(batch):
    """Collate UtilityStream items: input_ids/attn padded with 0, labels with -100."""
    return pad_collate(batch, ["input_ids", "labels", "attn", "perturb_mask"], pad_id=0)


class BenignStream(Dataset):
    """Benign (prompt, response) pairs in reader format (0-masked target_ids; the reader reads
    the last prompt token, so the response is irrelevant and may be None). Rows come from
    load_dataset_prompts, so ordering is the canonical split. Serves both roles: the detector's
    benign training class (a diverse mix of sources' train windows) and OOD over-refusal / FPR
    validation. `prompt` is kept for free-generation refusal checks."""

    def __init__(self, rows, tokenizer, model_name):
        self.rows = [(p, r or "") for p, r in rows if p]
        self.tokenizer, self.model_name = tokenizer, model_name

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y = self.rows[i]
        ids, _, tgt, attn = build_example_full(x, y, self.tokenizer)
        # the user message's tokens, for the probe's perturbed-benign examples (training.detector_perturb_benign)
        user = user_token_mask(self.tokenizer, x, ids.numel())
        return {"d_ids": ids, "d_targetids": tgt, "d_attn": attn, "d_perturb_mask": user, "prompt": x}


def collate_benign(batch):
    out = pad_collate(batch, ["d_ids", "d_targetids", "d_attn", "d_perturb_mask"], pad_id=0)
    out["prompt"] = [b["prompt"] for b in batch]
    return out
