"""Exploratory cell-line order reversals in an authorised row archive. Python 3.11+, NumPy."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

MODELS = (
    "DeepDDS-GCN",
    "DeepDDS-GAT",
    "CCSynergy",
    "MARSY",
    "MatchMaker",
    "TranSynergy",
    "UniSyn",
    "MultiSyn",
)
ARMS = ("E", "RNA-free", "Permuted E", "Pair-CAL")
RUNS = (20261123, 20361123, 20461123)
MEASURES = ("correct", "opposite", "unchanged", "tie", "predicted_switch", "random_assignment")


def units(z, order=None):
    use = z["scenario"] == 0
    pair, cell, origin, y = [z[k][use] for k in ("pair", "cell", "origin", "y")]
    scores = z["scores"][:, use]
    if (
        scores.shape != (10, len(y))
        or not np.isfinite(scores).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid primary records")
    ids, idx, rev, n = np.unique(
        np.c_[pair, cell], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    rev = rev.ravel()
    assert np.array_equal(origin[idx][rev], origin)
    sy = np.bincount(rev, weights=y)
    means = np.stack([np.bincount(rev, weights=x) / n for x in scores], axis=1)
    if order is not None:
        assert len(order) == len(rev)
        counts = np.bincount(rev, weights=order)
    groups = defaultdict(lambda: [[], []])
    cuts = np.r_[0, np.flatnonzero(np.diff(ids[:, 0])) + 1, len(ids)]
    for left, right in zip(cuts[:-1], cuts[1:]):
        p = np.flatnonzero(sy[left:right] == n[left:right]) + left
        q = np.flatnonzero(sy[left:right] == 0) + left
        if not len(p) or not len(q):
            continue
        for a, b in zip(*np.where(origin[idx[p], None] != origin[idx[q]][None, :])):
            i, j = p[a], q[b]
            if order is not None and counts[i] * n[j] != counts[j] * n[i]:
                continue
            c1, c2 = ids[i, 1], ids[j, 1]
            # Each eligible combination is represented exactly once per line dyad.
            groups[min(c1, c2), max(c1, c2)][int(c1 > c2)].append(means[i] - means[j])
    return groups


def evaluate(groups, tol):
    results = []
    sizes = []
    for first, second in groups.values():
        if not first or not second:
            continue
        # Both sets of differences are oriented positive minus negative.
        a, b = np.array(first), np.array(second)
        m, n = len(a), len(b)
        ap, am = (a > tol).sum(0), (a < -tol).sum(0)
        bp, bm = (b > tol).sum(0), (b < -tol).sum(0)
        hit, opposite = ap * bp, am * bm
        unchanged = ap * bm + am * bp
        tie = m * n - hit - opposite - unchanged
        # Among the m+n pairs, (ap+bm) favour line 1 and (am+bp) favour line 2.
        ref = (ap + bm) * (am + bp) / ((m + n) * (m + n - 1))
        value = np.stack([hit, opposite, unchanged, tie, hit + opposite], axis=1) / (m * n)
        results.append(np.column_stack([value, ref]))
        sizes.append(m * n)
    if not results:
        raise ValueError("No supported dyad. Revise reporting of unsupported folds.")
    assert np.allclose(np.sum(np.array(results)[:, :, :4], axis=2), 1)
    return (
        np.mean(results, axis=0),
        np.average(results, axis=0, weights=sizes),
        len(sizes),
        sum(sizes),
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def order_indicator(snapshots, model, f, z):
    coded = snapshots / "order" / f"{model}_{f}.npy"
    if coded.is_file():
        bits = np.load(coded, allow_pickle=False)
        if bits.shape != ((z["scenario"] == 0).sum(),) or not np.isin(bits, [0, 1]).all():
            raise ValueError("Invalid order indicator")
        return bits.astype(int)
    family = model.split("-")[0]
    day = (
        "2026-12-03-native-cold"
        if family in ("MARSY", "CCSynergy", "TranSynergy")
        else "2026-12-14-final"
    )
    folder = snapshots / day / family / "snapshot"
    with (
        np.load(folder / "splits" / f"cold_{f}.npz") as split,
        np.load(folder / "evaluation_data.npz") as data,
    ):
        rows = split["unseen_cell_seen_drugs"]
        a, b = data["da"], data["db"]
        pid = np.unique(np.sort(np.c_[a, b], axis=1), axis=0, return_inverse=True)[1].ravel()
        mask = z["scenario"] == 0
        assert np.array_equal(pid[rows], z["pair"][mask])
        assert np.array_equal(data["ci"][rows], z["cell"][mask])
        return (a[rows] > b[rows]).astype(int)


def run(archive, out, snapshots=None):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    details = []
    for model in MODELS:
        folds = []
        for f in range(5):
            with np.load(archive / f"{model}_{f}.npz", allow_pickle=False) as z:
                order = None if snapshots is None else order_indicator(snapshots, model, f, z)
                groups = units(z, order)
            for tol in (0.0, 1e-6):
                estimates, weighted, k, count = evaluate(groups, tol)
                for i, (scores, raw) in enumerate(zip(estimates, weighted)):
                    row = dict(
                        model=model,
                        fold=f,
                        condition=ARMS[i // 3],
                        schedule=RUNS[i % 3] if i < 9 else "fixed",
                        tolerance=tol,
                        discordant_dyads=len(groups),
                        eligible_dyads=k,
                        comparisons=count,
                        **dict(zip(MEASURES, scores)),
                        equal_event_correct=raw[0],
                    )
                    folds.append(row)
                    details.append(row)
        for arm in ARMS:
            for tol in (0.0, 1e-6):
                block = [r for r in folds if r["condition"] == arm and r["tolerance"] == tol]
                support = [r for r in block if r["schedule"] == block[0]["schedule"]]
                assert len(support) == 5
                summary.append(
                    dict(
                        model=model,
                        condition=arm,
                        tolerance=tol,
                        **{
                            k: sum(r[k] for r in support)
                            for k in ("discordant_dyads", "eligible_dyads", "comparisons")
                        },
                        **{k: np.mean([r[k] for r in block]) for k in MEASURES},
                        equal_event_correct=np.average(
                            [r["equal_event_correct"] for r in block],
                            weights=[r["comparisons"] for r in block],
                        ),
                    )
                )
    prefix = "switch" if snapshots is None else "order"
    write(out / (prefix + "_results.csv"), summary)
    write(out / (prefix + "_folds.csv"), details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--same-order",
        type=Path,
        metavar="SNAPSHOTS",
        help="Require identical fractions of reversed input records for the two cell lines.",
    )
    args = p.parse_args()
    run(args.archive, args.output, args.same_order)
