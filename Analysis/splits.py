"""Rebuild the five rotations and profile permutations from resolved identities.

Only the five named metadata arrays are read. No labels or scores enter a split.
The order of the native cell and drug axes is part of the input contract.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

SEED = "native-cold-connectivity-20261123-v001"
SETTINGS = (
    "unseen_cell_seen_drugs",
    "unseen_drug_1_new_drugs",
    "unseen_drug_2_new_drugs",
    "unseen_both_1_new_drugs",
    "unseen_both_2_new_drugs",
)


def digest(key):
    return hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()


def assignments(groups, axis):
    """Assign the same fold to identical nonempty group identifiers."""
    keys = sorted(set(groups) - {""}, key=lambda g: digest(f"{axis}|{g}"))
    lookup = {group: i % 5 for i, group in enumerate(keys)}
    return np.array([lookup.get(g, -1) for g in groups], dtype=np.int64)


def index_column(data, name, size):
    idx = np.asarray(data[name])
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or not len(idx)
        or idx.min() < 0
        or idx.max() >= size
    ):
        raise ValueError(f"{name} must be a nonempty vector of valid integer indices")
    return idx


def rotations(data):
    drug_groups, cell_groups = data["drug_groups"], data["cell_groups"]
    for groups in (drug_groups, cell_groups):
        if groups.ndim != 1 or groups.dtype.kind != "U":
            raise ValueError("Group axes must be vectors of Unicode IDs, '' for unresolved.")
    a, b = [index_column(data, k, len(drug_groups)) for k in ("da", "db")]
    c = index_column(data, "ci", len(cell_groups))
    if a.shape != b.shape or a.shape != c.shape:
        raise ValueError("The da, db and ci arrays must use the same record axis.")
    df = assignments(drug_groups, "drug")
    cf = assignments(cell_groups, "cell")[c]
    eligible = (df[a] >= 0) & (df[b] >= 0) & (cf >= 0) & (drug_groups[a] != drug_groups[b])
    for k in range(5):
        novel = (df[a] == k).astype(int) + (df[b] == k).astype(int)
        fit = eligible & (cf != k) & (cf != (k + 1) % 5) & (novel == 0)
        seen = np.isin(drug_groups, drug_groups[np.r_[a[fit], b[fit]]])
        valid = eligible & (seen[a] | (df[a] == k)) & (seen[b] | (df[b] == k))
        cal = valid & (cf == (k + 1) % 5) & (novel == 0)
        familiar = np.isin(c, np.unique(c[fit]))
        masks = {"fit": fit, "cal": cal, SETTINGS[0]: valid & (cf == k) & (novel == 0)}
        for count in (1, 2):
            masks[SETTINGS[count]] = valid & familiar & (novel == count)
            masks[SETTINGS[count + 2]] = valid & (cf == k) & (novel == count)
        held = np.logical_or.reduce([masks[key] for key in SETTINGS])
        masks.update(held=held, excluded=~(fit | cal | held))
        arrays = {role: np.flatnonzero(mask) for role, mask in masks.items()}
        # Rotate a deterministic ordering within each full role, before subsetting.
        mapping = np.arange(len(cell_groups))
        pools = {
            "fit": np.unique(c[fit]),
            "cal": np.unique(c[cal]),
            "held_new": np.setdiff1d(np.unique(c[held]), np.unique(c[fit | cal])),
        }
        for role, pool in pools.items():
            if len(pool) < 2:
                raise ValueError(
                    f"Fold {k}, {role}: at least two lines required to reassign profiles."
                )
            ordered = sorted(pool.tolist(), key=lambda i: digest(f"perm|{k}|{role}|{i}"))
            mapping[ordered] = np.roll(ordered, 1)
        arrays["profile_permutation"] = mapping
        yield arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path, help="New directory for cold_0.npz to cold_4.npz")
    args = parser.parse_args()
    with np.load(args.metadata, allow_pickle=False) as data:
        splits = list(rotations(data))
    args.output.mkdir(parents=True, exist_ok=False)
    for k, split in enumerate(splits):
        np.savez_compressed(args.output / f"cold_{k}.npz", **split)
        print(k, {name: len(split[name]) for name in ("fit", "cal", *SETTINGS)})


if __name__ == "__main__":
    main()
