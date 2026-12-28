"""Reversal sensitivity. Remove an entire cluster in all folds and arms, then rebuild support."""

from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
from reversals import MODELS, order_indicator, write
from within import units, REGRESSORS


def vector(t):
    m, n = t[..., 0:1], t[..., 1:2]
    ok = m * n > 0
    hits = t[..., 2:11] * t[..., 11:20] / np.maximum(1, m * n)
    ref = t[..., 20:23] * t[..., 23:26] / np.maximum(1, (m + n) * (m + n - 1))
    v = np.concatenate(
        [hits.reshape(*hits.shape[:-1], 3, 3).mean(-1), ref.mean(-1, keepdims=True)], -1
    )
    return np.where(ok, v, 0), ok[..., 0]


def influence(dyads):
    estimates = []
    shifts = defaultdict(list)
    for f, groups in enumerate(dyads):
        total = np.zeros(4)
        count = 0
        delta = defaultdict(lambda: np.zeros(5))
        for (c1, c2, o1, o2), entries in groups.items():
            pos, drug1, drug2, pair, diff, nrep = zip(*entries)
            good = np.asarray(pos, dtype=int)
            if good.min() == good.max():
                continue
            fav = np.array(diff)[:, :9]
            t = np.column_stack(
                [
                    good,
                    1 - good,
                    (fav > 0) * good[:, None],
                    (fav < 0) * (1 - good[:, None]),
                    fav[:, :3] > 0,
                    fav[:, :3] < 0,
                ]
            )
            sums = t.sum(0)
            base, _ = vector(sums)
            total += base
            count += 1
            invalid = np.r_[-base, -1]
            for key in (("origin", o1), ("origin", o2), ("dyad", (f, c1, c2))):
                delta[key] += invalid
            for kind, idx in [
                ("compound", np.column_stack([drug1, drug2]).ravel()),
                ("pair", pair),
            ]:
                if kind == "compound":
                    assert np.all(np.array(drug1) != drug2)
                    keys, ix = np.unique(idx, return_inverse=True)
                    removed = np.zeros((len(keys), t.shape[1]), int)
                    np.add.at(removed, ix.ravel(), np.repeat(t, 2, axis=0))
                else:
                    keys, removed = idx, t
                vals, ok = vector(sums - removed)
                for key, d in zip(keys, np.column_stack([vals - base, ok.astype(int) - 1])):
                    delta[kind, key] += d
        assert count
        estimates.append(total / count)
        for k, d in delta.items():
            shifts[k].append(
                (total + d[:4]) / (count + d[4]) - total / count
                if count + d[4] > 0
                else np.full(4, np.nan)
            )
    full = np.mean(estimates, axis=0)
    diffs = full[0] - full[1:]
    result = []
    for kind in ["origin", "compound", "pair", "dyad"]:
        rem = np.array(
            [
                full + np.sum(ch, axis=0) / len(dyads)
                for (cat, k), ch in shifts.items()
                if cat == kind
            ]
        )
        impacts = rem[:, 0, None] - rem[:, 1:]
        for j, key in enumerate(["RNA-free", "Reassigned", "Orientation expectation"]):
            result.append(
                dict(
                    removed=kind,
                    comparator=key,
                    full_difference=diffs[j],
                    clusters=len(rem),
                    supported=int(np.isfinite(impacts[:, j]).sum()),
                    minimum=np.nanmin(impacts[:, j]),
                    maximum=np.nanmax(impacts[:, j]),
                    positive=int((impacts[:, j] > 0).sum()),
                )
            )
    return full, result


def collect(archive, snapshots, m, f):
    p, o, d, y, t, s = units(archive, m, f)
    with np.load(archive / f"{m}_{f}.npz") as z:
        use = z["scenario"] == 0
        pair, cell = (z[k][use] for k in ("pair", "cell"))
        order = order_indicator(snapshots, m, f, z)
        allscores = z["scores"][3:6, use].T
    ids, inv, n = np.unique(np.c_[pair, cell], axis=0, return_inverse=True, return_counts=True)
    c = ids[:, 1]
    assert np.array_equal(ids[:, 0], p)
    order_id, ix = np.unique(np.c_[pair, order], axis=0, return_inverse=True)
    ix = ix.ravel()
    inv = inv.ravel()
    span = []
    ids2 = np.lexsort((cell, ix))
    for k in np.split(ids2, np.flatnonzero(np.diff(ix[ids2])) + 1):
        if cell[k[0]] != cell[k[-1]]:
            span.extend(np.ptp(allscores[k], axis=0))
    collapsed = np.array(
        [np.bincount(ix, weights=col) / np.bincount(ix) for col in allscores.T]
    ).T
    collapsed = np.array([np.bincount(inv, weights=col) / n for col in collapsed[ix].T]).T
    groups = defaultdict(list)
    low = high = cross = 0
    bounds = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    for l, r in zip(bounds, bounds[1:]):
        if m in REGRESSORS:
            i, j = np.triu_indices(r - l, 1)
            i += l
            j += l
            val = (t[i] != t[j]) & (o[i] != o[j])
            low += np.sum(val & (t[i] <= 10) & (t[j] <= 10))
            high += np.sum(val & (t[i] > 10) & (t[j] > 10))
            cross += np.sum(val & ((t[i] > 10) != (t[j] > 10)))
        a, b = np.where(
            (y[l:r, None] == 1) & (y[None, l:r] == 0) & (o[l:r, None] != o[None, l:r])
        )
        for i, j in zip(a + l, b + l):
            if c[i] > c[j]:
                i, j = j, i
            groups[c[i], c[j], o[i], o[j]].append(
                (
                    int(y[i]),
                    *d[i],
                    p[i],
                    np.r_[s[i] - s[j], collapsed[i] - collapsed[j]],
                    n[i] > 1 or n[j] > 1,
                )
            )
    return groups, span, (low, high, cross), int((n > 1).sum())


def diagnostic(groups, filter_repeat=False, minside=1):
    values = []
    counts = []
    crossings = 0
    orig = set()
    for block in groups:
        rows = []
        for key, entries in block.items():
            data = [x for x in entries if not filter_repeat or not x[-1]]
            if not data:
                continue
            pos = np.array([e[0] for e in data], bool)
            s = np.array([e[4] for e in data])
            if min(pos.sum(), (~pos).sum()) < minside:
                continue
            orig.update(key[2:])
            crossings += pos.sum() * (~pos).sum()
            hit = (s[pos] > 0).mean(0) * (s[~pos] < 0).mean(0)
            ref = (s[:, :3] > 0).sum(0) * (s[:, :3] < 0).sum(0) / (len(s) * (len(s) - 1))
            rows.append(np.r_[hit.reshape(4, 3).mean(1), ref.mean()])
        counts.append(len(rows))
        if rows:
            values.append(np.mean(rows, axis=0))
    out = np.mean(values, axis=0) if len(values) == 5 else [None] * 5
    return dict(
        supported_folds=len(values),
        eligible_dyads=sum(counts),
        origins=len(orig),
        crossings=crossings,
        **dict(
            zip(
                ["E", "free", "reassigned", "free_collapsed_ordered", "orientation_expectation"],
                out,
            )
        ),
    )


def run(archive, snapshots, out):
    summaries = []
    sens = []
    deletions = []
    for m in MODELS:
        states = [collect(archive, snapshots, m, f) for f in range(5)]
        groups = [x[0] for x in states]
        ranges = np.concatenate([x[1] for x in states])
        low, high, cross = np.sum([x[2] for x in states], axis=0)
        summaries.append(
            dict(
                model=m,
                repeated_units=sum(x[3] for x in states),
                ordered_groups=len(ranges),
                varying=int((ranges > 0).sum()),
                above_1e_6=int((ranges > 1e-6).sum()),
                above_0_01=int((ranges > 0.01).sum()),
                max_range=max(ranges),
                both_at_or_below_10=low if m in REGRESSORS else None,
                both_above_10=high if m in REGRESSORS else None,
                opposite_sides=cross if m in REGRESSORS else None,
            )
        )
        for name, repeat, k in [
            ("original", False, 1),
            ("single_record", True, 1),
            ("two_each_way", False, 2),
        ]:
            sens.append(dict(model=m, rule=name, **diagnostic(groups, repeat, k)))
        full, records = influence(groups)
        np.testing.assert_allclose(
            full,
            [sens[-3][k] for k in ["E", "free", "reassigned", "orientation_expectation"]],
            atol=2e-12,
        )
        deletions.extend(dict(model=m, **r) for r in records)
        print(m, full, flush=True)
    for name, rows in [("variation", summaries), ("robustness", sens), ("deletions", deletions)]:
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "snapshots", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.archive, a.snapshots, a.out)
