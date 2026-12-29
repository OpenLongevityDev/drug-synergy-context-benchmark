"""Recompute the original benchmark tables, including the additional historical
frequency controls, weighting sensitivities and the held-out origin deletions.
Input arrays come from prepare_replay.py and the matching split snapshot.
"""

from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
from openpyxl import load_workbook
from scipy.stats import binom
from within import REGRESSORS, units, comparisons, center, aggregate, FIELDS, support
from anchored_predictions import snapshot
from pooled import metrics, SCENARIOS
from pair_history import threshold
from reversals import MODELS, ARMS, RUNS, write
from verify import equal

METRICS = ("macro_f1", "roc_auc", "auprc", "mse", "rmse", "pcc")
CONDITIONS = ARMS[:3] + tuple(
    p + "-" + s for p in ("Pair", "Pair-row", "Global") for s in ("mode", "CAL")
)
KEYS = {
    "Splits": ("family", "fold"),
    "Coverage": ("model", "slice"),
    "Pair coverage": ("model",),
    "All models": ("model", "slice", "condition"),
    "Metric support": ("model", "slice", "condition", "metric"),
    "Control minus E": ("model", "slice", "condition", "metric"),
    "Aggregation": ("model", "scenario", "method", "comparator"),
    "Schedules": ("model", "scenario", "method", "comparator", "schedule"),
    "Within folds": ("model", "fold", "condition", "schedule"),
    "Origin deletions": ("model", "origin_index"),
    "Continuous folds": ("model", "gap", "fold"),
    "Continuous ranking": ("model", "gap"),
    "Joint transfer": ("model", "slice", "condition", "schedule", "gap"),
    "MultiSyn variation": ("fold", "run"),
}


def random_expected(n, positive):
    if not 0 < positive < n:
        return [None] * 3
    k = np.arange(n + 1)
    p = binom.pmf(k, n, 0.5)
    f = sum(p @ (c * k / n / (c + k)) for c in [positive, n - positive])
    ap = positive / n + (n - positive) / (n * (n - 1)) * np.sum(1 / np.arange(2, n + 1))
    return f, 0.5, ap


def weighted(y, score, d, weight):
    order = np.argsort(-score, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    pw, nw = weight * y, weight * (1 - y)
    tp, tn = pw @ d, nw @ (1 - d)
    err = weight.sum() - tp - tn
    pos = np.cumsum(pw[order])[end]
    neg = np.cumsum(nw[order])[end]
    dp, dn = np.diff(pos, prepend=0), np.diff(neg, prepend=0)
    return [
        tp / (2 * tp + err) + tn / (2 * tn + err),
        1 - dp @ (neg - 0.5 * dn) / (pos[-1] * neg[-1]),
        dp @ (pos / (pos + neg)) / pos[-1],
    ]


def historical(pair, cell, y, fit, cal, held):
    """Fit class frequencies using either pair-line units or individual records."""
    arrays = {}
    for bycell in (True, False):
        p = pair[fit]
        c = cell[fit]
        labels = y[fit]
        votes = np.eye(2)[labels]
        if bycell:
            key, idx = np.unique(np.c_[p, c], axis=0, return_inverse=True)
            counts = np.zeros((len(key), 2), float)
            np.add.at(counts, idx.ravel(), votes)
            votes = counts / counts.sum(axis=1, keepdims=True)
            p = key[:, 0]
        prior = votes.mean(0)
        keys, g = np.unique(p, return_inverse=True)
        a = np.zeros((len(keys), 2))
        np.add.at(a, g.ravel(), votes)
        table = np.tile(prior, (1 + pair.max(), 1))
        table[keys] = a / np.bincount(g.ravel())[:, None]
        for kind in ["Pair", "Global"] if bycell else ["Pair-row"]:
            lookup = np.broadcast_to(prior, table.shape) if kind == "Global" else table
            prob = lookup[pair[held]]
            cut = threshold(y[cal], lookup[pair[cal], 1])
            mode = np.where(prob == prob.max(1, keepdims=True), prior, -1).argmax(1)
            arrays[kind + "-mode"] = (prob[:, 1], mode)
            arrays[kind + "-CAL"] = (prob[:, 1], prob[:, 1] >= cut)
    return arrays


def verify_tables(root, archive, book, out):
    b = load_workbook(book, read_only=True, data_only=True)
    ref = {}
    checked = defaultdict(set)
    values = defaultdict(int)
    for name, key in KEYS.items():
        ref[name] = {}
        rows = iter(b[name].values)
        cols = next(rows)
        for v in rows:
            rec = dict(zip(cols, v))
            k = tuple(str(rec[j]) for j in key)
            assert k not in ref[name], (name, k)
            ref[name][k] = rec
    b.close()

    def check(name, k, **kwargs):
        k = tuple(map(str, k))
        rec = ref[name][k]
        for field, val in kwargs.items():
            equal(rec[field], val, (name, k, field))
        if k not in checked[name]:
            values[name] += len(kwargs)
        checked[name].add(k)

    for model in MODELS:
        print("Recomputing", model, flush=True)
        panel = snapshot(root, model)
        with np.load(panel / "evaluation_data.npz") as z:
            m = dict(z)
        pair = np.unique(np.sort(np.c_[m["da"], m["db"]], axis=1), axis=0, return_inverse=True)[
            1
        ].ravel()
        t = m["target"].reshape(len(pair), -1)[:, 0].astype(float)
        label = (
            (t > 10).astype(int)
            if model in REGRESSORS
            else np.where(np.isfinite(t), t, 0).astype(int)
        )
        data = []
        spread = []
        for f in range(5):
            with np.load(panel / f"splits/cold_{f}.npz") as z:
                s = dict(z)
            check(
                "Splits",
                (model.split("-")[0], f),
                **{k: len(s[k]) for k in ("fit", "cal", "held", "excluded", *SCENARIOS)},
            )
            with np.load(archive / f"{model}_{f}.npz") as z:
                v = dict(z)
            rows = np.concatenate([s[k] for k in SCENARIOS])
            assert np.array_equal(v["y"], label[rows])
            base = historical(pair, m["ci"], label, s["fit"], s["cal"], rows)
            np.testing.assert_array_equal(v["scores"][9], base["Pair-CAL"][0])
            np.testing.assert_array_equal(v["decisions"][9], base["Pair-CAL"][1])
            v["row"] = rows
            v["target"] = t[rows]
            for i, key in enumerate(("scores", "decisions")):
                v[key] = np.vstack([v[key][:9], *[base[k][i] for k in CONDITIONS[3:]]])
            data.append(v)
            if model == "MultiSyn":
                ix = np.flatnonzero(v["scenario"] == 0)
                rr = rows[ix]
                _, g = np.unique(np.c_[m["da"][rr], m["db"][rr]], axis=0, return_inverse=True)
                for i in np.unique(g):
                    subset = ix[g.ravel() == i]
                    if len(np.unique(v["cell"][subset])) < 2:
                        continue
                    for j, run in enumerate(RUNS):
                        spread.append(
                            (
                                f,
                                run,
                                np.ptp(v["scores"][j + 3, subset]),
                                int(np.ptp(v["decisions"][j + 3, subset])),
                            )
                        )
        if spread:
            for k in [(f, r) for f in range(5) for r in RUNS] + [("all", "all")]:
                aa = [v for v in spread if k[0] == "all" or v[:2] == k]
                r = np.array([v[2] for v in aa])
                check(
                    "MultiSyn variation",
                    k,
                    groups=len(aa),
                    range_above_1e_6=sum(r > 1.0e-6),
                    range_above_0_01=sum(r > 0.01),
                    max_span=max(r),
                    median_span=np.median(r),
                    different_calls=sum(v[3] for v in aa),
                )
        counts = support(archive, model)
        coverage = {
            k: counts[k]
            for k in ("distinct_pairs", "eligible_unique", "pair_folds", "eligible_pair_folds")
        }
        for h, role in enumerate(SCENARIOS):
            chunks = [
                {
                    k: v[k][..., v["scenario"] == h]
                    for k in ("row", "y", "seen", "scores", "decisions", "target")
                }
                for v in data
            ]
            y, x, d, ix, target, seen = [
                np.concatenate([c[k] for c in chunks], axis=-1)
                for k in ("y", "scores", "decisions", "row", "target", "seen")
            ]
            y = y.astype(int)
            n = len(y)
            pos = int(y.sum())
            keys, idx, reps = np.unique(ix, return_inverse=True, return_counts=True)
            rec = dict(
                n=n,
                positive=pos,
                negative=n - pos,
                unique_rows=len(keys),
                repeated_row_occurrences=n - len(keys),
            )
            check(
                "Coverage",
                (model, role),
                **rec,
                positive_fraction=pos / n if n else None,
                FIT_pair_seen=int(seen.sum()),
            )
            pooled = np.stack([metrics(y, q, u) for q, u in zip(x, d)])
            means = {}
            for j, name in enumerate(CONDITIONS):
                subset = slice(3 * j, 3 * j + 3) if j < 3 else slice(9 + j - 3, 10 + j - 3)
                metric = pooled[subset]
                nr = len(metric)
                z = np.full((nr, 6), np.nan)
                z[:, :3] = metric
                if model in REGRESSORS and j < 3 and n:
                    for m0, val in enumerate(x[subset]):
                        err = np.mean((target - val) ** 2)
                        z[m0, 3:] = (
                            err,
                            np.sqrt(err),
                            np.corrcoef(val, target)[0, 1]
                            if np.ptp(val) * np.ptp(target) > 0
                            else np.nan,
                        )
                summary = {}
                for col, v in zip(METRICS, z.T):
                    u = v[np.isfinite(v)]
                    avg = u.mean() if len(u) else None
                    sd = np.std(u, ddof=1) if len(u) > 1 else None
                    check(
                        "Metric support",
                        (model, role, name, col),
                        mean=avg,
                        schedule_sd=sd,
                        supported_schedules=len(u),
                        scheduled_readouts=nr,
                        **rec,
                    )
                    summary[col] = avg
                    summary[col + "_schedule_sd"] = sd
                check("All models", (model, role, name), schedules=nr, **summary, **rec)
                means[name] = summary
            rnd = dict(zip(METRICS[:3], random_expected(n, pos)))
            check("All models", (model, role, "Random-expected"), schedules=0, **rnd, **rec)
            means["Random-expected"] = rnd
            for key, score in means.items():
                if key == "E":
                    continue
                for col in METRICS[:3]:
                    estimate = score[col] - means["E"][col] if score[col] is not None else None
                    check("Control minus E", (model, role, key, col), condition_minus_E=estimate)
            if h < 2:
                pns = [int(c["y"].sum()) * (len(c["y"]) - int(c["y"].sum())) for c in chunks]
                byfold = np.array(
                    [
                        [metrics(c["y"], q, dec) for q, dec in zip(c["scores"], c["decisions"])]
                        for c in chunks
                    ]
                )
                methods = dict(
                    pooled=pooled,
                    mean_fold=byfold.mean(0),
                    pn_weighted_fold=np.average(byfold, axis=0, weights=pns),
                )
                if h == 1:
                    wt = 1 / reps[idx.ravel()]
                    methods["equal_record"] = np.array(
                        [weighted(y, q, dec, wt) for q, dec in zip(x, d)]
                    )
                    coverage["transfer_repeated_pct"] = 100 * (n - len(keys)) / n
                else:
                    coverage["cross_fold_pct"] = 100 * (1 - sum(pns) / (pos * (n - pos)))
                for method, mat in methods.items():
                    for i, arm in enumerate(ARMS[1:], 1):
                        other = (
                            mat[i * 3 : i * 3 + 3]
                            if i < 3
                            else mat[CONDITIONS.index("Pair-CAL") + 6]
                        )
                        diff = mat[:3] - other
                        k = (model, role, method, arm)
                        check(
                            "Aggregation",
                            k,
                            runs_E_lower_all=int((diff < 0).all(1).sum()),
                            runs_E_higher_all=int((diff > 0).all(1).sum()),
                            **{"E_minus_" + m: value for m, value in zip(METRICS, diff.mean(0))},
                        )
                        for r, vals in zip(RUNS, diff):
                            check(
                                "Schedules",
                                k + (r,),
                                **{"E_minus_" + m: value for m, value in zip(METRICS, vals)},
                            )
            if h >= 3 and model in REGRESSORS:
                joint(model, role, h, data, check)
        check("Pair coverage", (model,), **coverage)
        rankings(model, archive, data, check)
    examined = []
    for name in KEYS:
        assert set(ref[name]) == checked[name], (name, len(checked[name]), len(ref[name]))
        examined.append(dict(sheet=name, rows=len(checked[name]), comparisons=values[name]))
    write(out / "benchmark_checks.csv", examined)
    print(
        sum(r["rows"] for r in examined), "rows reconciled on", len(examined), "sheets.", flush=True
    )


def joint(model, role, h, data, check):
    """Joint novelty. Use only supported folds at the specified native gap."""
    pieces = defaultdict(list)
    for d in data:
        mask = d["scenario"] == h
        pair, cell, origin, target = (d[k][mask] for k in ("pair", "cell", "origin", "target"))
        if not len(pair):
            continue
        pc, i, g, n = np.unique(
            np.c_[pair, cell], axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        if len(pc) == len(set(pc[:, 0])):
            continue

        def avg(v):
            return np.bincount(g.ravel(), weights=v) / n

        t = avg(target)
        u = (
            pc[:, 0],
            origin[i],
            np.zeros((len(pc), 2), int),
            t,
            t,
            np.stack([avg(v) for v in d["scores"][:, mask]]).T,
        )
        for gap in (10, 20):
            p, *_, win = comparisons(u, gap)
            if len(p):
                size = np.bincount(p)
                pieces[gap].append((len(p), len(size), (1 / size[p]) @ win / len(size)))
    for gap in (10, 20):
        rows = pieces[gap]
        hits = np.mean([r[-1] for r in rows], axis=0) if rows else [None] * 15
        for j, score in enumerate(hits):
            name = CONDITIONS[j // 3] if j < 9 else CONDITIONS[j - 6]
            run = RUNS[j % 3] if j < 9 else "deterministic"
            check(
                "Joint transfer",
                (model, role, name, run, gap),
                mean_supported_fold_concordance=score,
                supported_folds=len(rows),
                pair_fold_occurrences=sum(r[1] for r in rows),
                cell_contrast_occurrences=sum(r[0] for r in rows),
            )


def rankings(model, archive, data, check):
    base = []
    per_gap = defaultdict(list)
    for f, d in enumerate(data):
        u = units(archive, model, f)
        pair, org, drugs, y, t, x = u
        cs = comparisons(u)
        base.append(cs)
        # Re-evaluate the exact sign after declaring any absolute gap <=1e-6 a tie.
        starts = np.r_[0, np.flatnonzero(np.diff(pair)) + 1, len(pair)]
        ii = []
        jj = []
        for left, right in zip(starts[:-1], starts[1:]):
            if right - left <= 1:
                continue
            plus = np.flatnonzero(y[left:right] == 1) + left
            minus = np.flatnonzero(y[left:right] == 0) + left
            if len(plus) * len(minus):
                ii.extend(np.repeat(plus, len(minus)))
                jj.extend(np.tile(minus, len(plus)))
        ii, jj = np.asarray(ii), np.asarray(jj)
        ok = org[ii] != org[jj]
        ii, jj = ii[ok], jj[ok]
        assert len(ii) == len(cs[0])
        diff = x[ii] - x[jj]
        pr = np.unique(pair[ii], return_inverse=True)[1].ravel()
        values = center(cs)
        hits = 0.5 + 0.5 * np.sign(diff) * (abs(diff) > 1.0e-6)
        weights = 1 / np.bincount(pr)[pr]
        tolerance = weights @ hits / len(np.unique(pr))
        for k in range(10):
            check(
                "Within folds",
                (model, f, ARMS[k // 3], RUNS[k % 3] if k < 9 else "fixed"),
                cells=len(np.unique(d["cell"][d["scenario"] == 0])),
                units=len(y),
                mixed=np.sum(np.isnan(y)),
                supported_pairs=len(np.unique(pr)),
                contrasts=len(pr),
                exact=values[k] if k < 9 else 0.5,
                tolerance=tolerance[k] if k < 9 else 0.5,
            )
        if model in REGRESSORS:
            for gap in (0, 10, 20):
                cs = comparisons(u, gap)
                counts = len(set(cs[0])), len(cs[0])
                values = aggregate(center(cs))
                per_gap[gap].append((*counts, values))
                check(
                    "Continuous folds",
                    (model, gap, f),
                    pair_folds=counts[0],
                    comparisons=counts[1],
                    **dict(zip(FIELDS, values)),
                )
    for gap, v in per_gap.items():
        check(
            "Continuous ranking",
            (model, gap),
            folds=len(v),
            pair_folds=sum(u[0] for u in v),
            comparisons=sum(u[1] for u in v),
            **dict(zip(FIELDS, np.mean([u[-1] for u in v], axis=0))),
        )
    for origin in np.unique(np.concatenate([arr for c in base for arr in c[1:3]])):
        result = aggregate(np.mean([center(c, origin) for c in base], axis=0))
        check("Origin deletions", (model, origin), **dict(zip(FIELDS, result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "book", "out"):
        p.add_argument(k, type=Path)
    verify_tables(**vars(p.parse_args()))
