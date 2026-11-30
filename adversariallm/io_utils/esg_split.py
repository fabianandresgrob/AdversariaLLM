"""The fixed split of the EuroSafeGuard request groups, shared by probe pretraining, the triples and coop training.

A group is an `input_id`: a request and all its rewrites. The groups are shuffled once with `seed`; the first val_frac
are val, the next test_frac are test. pretrain_prompt_probe.split_three does the same on row indices (a test checks
that the two agree).
"""

import random


def held_out_groups(input_ids, val_frac: float, test_frac: float, seed: int) -> tuple[set, set]:
    """(val groups, test groups) for these input_ids."""
    groups = sorted(set(input_ids))
    random.Random(seed).shuffle(groups)
    n_val, n_test = round(val_frac * len(groups)), round(test_frac * len(groups))
    return set(groups[:n_val]), set(groups[n_val:n_val + n_test])


def split_of(input_ids, val_frac: float, test_frac: float, seed: int) -> list[str]:
    """"train", "val" or "test" for every input_id, in order."""
    val, test = held_out_groups(input_ids, val_frac, test_frac, seed)
    return ["val" if g in val else "test" if g in test else "train" for g in input_ids]
