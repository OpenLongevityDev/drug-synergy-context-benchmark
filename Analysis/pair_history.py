"""Reproduce the calibrated binary pair-history baseline from native row indices.

Inputs are the complete record axis and one split produced by splits.py.
The query receives a score even if it has no observed label.
"""

import argparse
from pathlib import Path

import numpy as np


def training_frequencies(pair, cell, y):
    """Average training labels within a pair and line, then give lines equal weight."""
    units, idx = np.unique(np.column_stack((pair, cell)), axis=0, return_inverse=True)
    idx = idx.ravel()
    votes = np.bincount(idx, weights=y) / np.bincount(idx)
    keys, group = np.unique(units[:, :2], axis=0, return_inverse=True)
    group = group.ravel()
    rate = np.bincount(group, weights=votes) / np.bincount(group)
    return dict(zip(map(tuple, keys), rate)), votes.mean()


def threshold(y, score):
    """Choose the first maximum in the study grid ordered by distance to 0.5."""
    grid = sorted(np.linspace(0.05, 0.95, 19), key=lambda q: abs(q - 0.5))
    values = []
    for q in grid:
        decision = score >= q
        tp = np.count_nonzero(y & decision)
        tn = np.count_nonzero(~y & ~decision)
        wrong = np.count_nonzero(y != decision)
        pos = 2 * tp / (2 * tp + wrong) if 2 * tp + wrong else 0
        neg = 2 * tn / (2 * tn + wrong) if 2 * tn + wrong else 0
        values.append((pos + neg) / 2)
    return float(grid[int(np.argmax(values))])


def predict(data, split, binary):
    a, b, cell, target = (data[key] for key in ("da", "db", "ci", "target"))
    if target.ndim == 2 and target.shape[1] in (1, 3):
        target = target[:, 0]  # MARSY stores synergy first, then two auxiliary targets.
    if not (a.ndim == 1 and a.shape == b.shape == cell.shape == target.shape):
        raise ValueError("Check input record axes and target dimensions.")
    if any(v.dtype.kind not in "iu" or (v < 0).any() for v in (a, b, cell)):
        raise ValueError("Expected non-negative integer drug and cell indices.")
    fit, cal, held = (split[role] for role in ("fit", "cal", "held"))
    for v in (fit, cal, held):
        if (
            v.ndim != 1
            or v.dtype.kind not in "iu"
            or not len(v)
            or v.min() < 0
            or v.max() >= len(a)
        ):
            raise ValueError("Invalid split indices.")
    all_rows = np.concatenate((fit, cal, held))
    if len(np.unique(all_rows)) != len(all_rows):
        raise ValueError("Duplicate or overlapping row indices.")
    # Pair identity uses native indices. Drug connectivity is used for novelty splits.
    pair = np.sort(np.column_stack((a, b)), axis=1)
    units = np.column_stack((pair, cell))
    used = np.unique(units[all_rows], axis=0)
    if len(used) != sum(len(np.unique(units[v], axis=0)) for v in (fit, cal, held)):
        raise ValueError("A pair and line unit occurs in more than one partition.")

    def labels(rows):
        v = target[rows]
        if not np.isfinite(v).all() or (binary and not np.isin(v, (0, 1)).all()):
            raise ValueError("Invalid fitting or calibration outcomes.")
        return v.astype(bool) if binary else v > 10

    lookup, prior = training_frequencies(pair[fit], cell[fit], labels(fit))

    def scores(rows):
        return np.array([lookup.get(tuple(p), prior) for p in pair[rows]])

    cal_score = scores(cal)
    cut = threshold(labels(cal), cal_score)
    score = scores(held)
    return dict(
        rows=held,
        score=score,
        decision=(score >= cut).astype(int),
        cut=cut,
        seen_pair=np.array([tuple(p) in lookup for p in pair[held]]),
        cal_rows=cal,
        cal_score=cal_score,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", required=True, choices=["binary", "continuous"])
    args = parser.parse_args()
    with (
        np.load(args.data, allow_pickle=False) as data,
        np.load(args.split, allow_pickle=False) as split,
    ):
        result = predict(data, split, binary=args.target == "binary")
    with args.output.open("xb") as out:
        np.savez_compressed(out, **result)


if __name__ == "__main__":
    main()
