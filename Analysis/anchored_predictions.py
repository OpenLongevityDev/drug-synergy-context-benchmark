"""Exploratory controls for familiar drugs and unseen cell lines.

Use only fitting records to estimate pair means and the common expression effect.
Use calibration records to select the scalar and decision threshold. Score the
fixed evaluation rows once. Each score is a function of one query, with no need
for other test profiles. Calibration is shared with the original model selection.
"""

import argparse
from pathlib import Path
import numpy as np
from reversals import MODELS, RUNS, ARMS, write
from within import REGRESSORS, comparisons
from pooled import metrics
from score_components import summarise


def snapshot(root, model):
    fam = model.split("-")[0]
    day = (
        "2026-12-03-native-cold"
        if fam in {"MARSY", "CCSynergy", "TranSynergy"}
        else "2026-12-14-final"
    )
    return root / day / fam / "snapshot"


def indices(values):
    return np.unique(values, axis=0, return_inverse=True)[1].ravel()


def pair_fit(pair, cell, target, fit):
    """Mean of the observed means per fitting line, with a global fallback."""
    units, g = np.unique(np.c_[pair[fit], cell[fit]], axis=0, return_inverse=True)
    g = g.ravel()
    y = np.bincount(g, weights=target[fit]) / np.bincount(g)
    a, c = units.T
    count = np.bincount(a, minlength=1 + int(pair.max()))
    mu = np.full(len(count), y.mean())
    ok = count > 0
    mu[ok] = np.bincount(a, weights=y, minlength=len(count))[ok] / count[ok]
    train_lines = np.unique(c)
    dev = np.bincount(c, weights=y - mu[a])[train_lines] / np.bincount(c)[train_lines]
    return mu[pair], train_lines, dev


def ridge_effect(x, train, residual):
    """One linear kernel, one fixed unit ridge penalty, zero intercept."""
    x = np.asarray(x, float)
    sd = x[train].std(axis=0)
    active = sd > 1e-10
    if not active.any():
        return np.zeros(len(x))
    z = (x[:, active] - x[train][:, active].mean(axis=0)) / sd[active]
    kernel = z @ z[train].T / active.sum()
    return kernel @ np.linalg.solve(kernel[train] + np.eye(len(train)), residual)


def calibrated_weight(anchor, candidate, observed):
    change = candidate - anchor
    if not np.any(change):
        return 0.0
    return float(np.clip(np.dot(change, observed - anchor) / np.dot(change, change), 0.0, 1.0))


def cutoff(model, y, score):
    if model in REGRESSORS:
        grid = sorted(range(-30, 81), key=lambda k: (abs(k - 10), k))
        inclusive = False
    elif model.startswith("DeepDDS"):
        grid = sorted(np.linspace(0.05, 0.95, 19), key=lambda k: abs(k - 0.5))
        inclusive = True
    else:
        assert model == "MultiSyn"
        grid = sorted(np.linspace(0, 1, 101), key=lambda k: abs(k - 0.5))
        inclusive = False
    side = "left" if inclusive else "right"
    a, b = np.sort(score[y]), np.sort(score[~y])
    tp = len(a) - np.searchsorted(a, grid, side)
    tn = np.searchsorted(b, grid, side)
    err = len(y) - tp - tn

    def f1(n):
        return np.divide(2 * n, 2 * n + err, out=np.zeros(len(n)), where=2 * n + err > 0)

    return float(grid[int(np.argmax(f1(tp) + f1(tn)))]), inclusive


def rank_averages(pair, cell, origin, label, target, score, continuous):
    pc, ix, r, n = np.unique(
        np.c_[pair, cell], axis=0, return_index=True, return_counts=True, return_inverse=True
    )
    r = r.ravel()

    def avg(v):
        return np.bincount(r, weights=v) / n

    sy = avg(label)
    y = np.where((sy == 0) | (sy == 1), sy, np.nan)
    u = (
        pc[:, 0],
        origin[ix],
        np.zeros((len(ix), 2), int),
        y,
        avg(target),
        np.column_stack([avg(v) for v in score.T]),
    )

    def result(gap):
        p, *_, win = comparisons(u, gap)
        return (1.0 / np.bincount(p)[p]) @ win / len(np.unique(p))

    return result(None), result(0) if continuous else np.full(score.shape[1], np.nan)


def load_neural(root, model, fold, cal, held, schedule):
    prefix = (
        ""
        if model in ["MARSY", "CCSynergy", "TranSynergy"]
        else (model.partition("-")[2] or "native") + "_"
    )
    predictions = []
    decisions = []
    for arm in ARMS[:3]:
        fn = root / "predictions" / f"{prefix}{arm}_{schedule}_{fold}.npz"
        with np.load(fn) as a:
            ids = a["rows"]
            order = np.argsort(ids)
            loc = order[np.searchsorted(ids[order], held)]
            assert np.array_equal(ids[loc], held) and np.array_equal(a["cal_rows"], cal)
            predictions.append(np.r_[a["cal_score"].ravel(), a["score"].ravel()[loc]].astype(float))
            decisions.append(a["decision"].ravel()[loc])
    return predictions, decisions


def describe_inputs(data, x, split, model, f):
    c = data["ci"]
    seen = np.unique(c[split["fit"]])
    cal = np.unique(c[split["cal"]])
    query = np.unique(c[split["unseen_cell_seen_drugs"]])
    unseen = np.setdiff1d(np.unique(c[split["held"]]), np.union1d(seen, cal))
    m = split["profile_permutation"]
    import hashlib

    for role, ix in [("fit", seen), ("cal", cal), ("held_new", unseen)]:
        keys = sorted(
            ix.tolist(),
            key=lambda i: hashlib.sha256(
                f"native-cold-connectivity-20261123-v001|perm|{f}|{role}|{i}".encode()
            ).hexdigest(),
        )
        assert np.array_equal(m[keys], np.roll(keys, 1))
    records = []
    for role, ix in [("Fit", seen), ("Calibration", cal), ("Held new", unseen), ("Primary", query)]:
        mapped = m[ix]
        if role != "Primary":
            assert np.array_equal(np.sort(mapped), ix)
        assert not np.any(mapped == ix)
        records.append(
            dict(
                model=model,
                fold=f,
                role=role,
                lines=len(ix),
                origins=len(np.unique(data["cell_groups"][ix])),
                profiles=len(np.unique(x[ix], axis=0)),
                zero_rows=int(np.sum(~x[ix].any(axis=1))),
                index_fixed=int((ix == mapped).sum()),
                vector_fixed=int(np.sum((x[ix] == x[mapped]).all(1))),
                same_origin=int(np.sum(data["cell_groups"][ix] == data["cell_groups"][mapped])),
            )
        )
    return records


def make_candidates(mu, g, g_perm, observed, neural):
    """The first len(observed) rows are CAL. No test outcomes enter here."""
    cal = slice(None, len(observed))
    candidates = {}

    def add(name, v, w=1.0):
        candidates[name] = (v, w)

    def mix(name, a, b):
        w = calibrated_weight(a[cal], b[cal], observed)
        add(name, a + w * (b - a), w)

    add("Pair mean", mu)
    add("Pair + g(E)", mu + g)
    add("Pair + g(reassigned)", mu + g_perm)
    mix("Scaled g(E)", mu, mu + g)
    mix("Scaled g(reassigned)", mu, mu + g_perm)
    for name, pred in zip(["E", "RNA-free", "Reassigned"], neural):
        add(name, pred)
        mix("Pair to " + name, mu, pred)
    mix("RNA-free to E", neural[1], neural[0])
    mix("RNA-free to Reassigned", neural[1], neural[2])
    return candidates


def run(root, profiles, out, models, cache=None):
    out.mkdir(exist_ok=True, parents=True)
    if cache:
        cache.mkdir(exist_ok=True, parents=True)
    results = []
    folds = []
    exposure = []
    for model in models:
        folder = snapshot(root, model)
        with np.load(folder / "evaluation_data.npz") as z:
            data = dict(z)
        with np.load(profiles / (model.split("-")[0] + ".npz")) as z:
            assert np.array_equal(data["cell_names"], z["cell_names"])
            x = z["expression"].astype(float)
        assert np.isfinite(x).all()
        pair = indices(np.sort(np.c_[data["da"], data["db"]], axis=1))
        cell = data["ci"]
        origin = indices(data["cell_groups"])[cell]
        reg = model in REGRESSORS
        t = data["target"].astype(float)
        t = t if t.ndim == 1 else t[:, 0]
        y = t > 10 if reg else t.astype(bool)
        pool = {k: [] for k in RUNS}
        for f in range(5):
            with np.load(folder / f"splits/cold_{f}.npz") as z:
                split = dict(z)
            exposure.extend(describe_inputs(data, x, split, model, f))
            fit, cal, query = [split[k] for k in ("fit", "cal", "unseen_cell_seen_drugs")]
            rows = np.r_[cal, query]
            n = len(cal)
            for a, b in ((fit, cal), (fit, query), (cal, query)):
                assert not np.intersect1d(origin[a], origin[b]).size
            mu, training, residual = pair_fit(pair, cell, t, fit)
            g = ridge_effect(x, training, residual)[cell[rows]]
            g_perm = ridge_effect(x[split["profile_permutation"]], training, residual)[cell[rows]]
            for sd in RUNS:
                neural, native_dec = load_neural(folder, model, f, cal, query, sd)
                cand = make_candidates(mu[rows], g, g_perm, t[cal], neural)
                names = list(cand)
                vals = np.column_stack([v for v, w in cand.values()])
                pred = vals[n:]
                decisions = []
                cuts = []
                for name, (v, w) in cand.items():
                    c, inc = cutoff(model, y[cal], v[:n])
                    d = v[n:] >= c if inc else v[n:] > c
                    decisions.append(d)
                    cuts.append(c)
                    if name in ["E", "RNA-free", "Reassigned"]:
                        k = ["E", "RNA-free", "Reassigned"].index(name)
                        assert np.array_equal(d, native_dec[k]), (model, f, sd, name, c)
                decisions = np.column_stack(decisions)
                # A pair-constant predictor ties mathematically, even for unequal repeat counts.
                ranking = pred.copy()
                # g is identical across pairs. Remove the offset analytically.
                ranking[:, 1] = g[n:]
                ranking[:, 2] = g_perm[n:]
                binary, cont = rank_averages(
                    pair[query], cell[query], origin[query], y[query], t[query], ranking, reg
                )
                binary[0] = 0.5
                if reg:
                    cont[0] = 0.5
                for j, name in enumerate(names):
                    w = cand[name][1]
                    # A strictly positive coefficient preserves the order within each pair.
                    # Work on the unscaled scores to avoid making ties by cancellation.
                    if name.startswith(("Pair to ", "Scaled g(")):
                        base = (
                            name.removeprefix("Pair to ")
                            if name.startswith("Pair to ")
                            else name.replace("Scaled ", "Pair + ")
                        )
                        k = names.index(base)
                        binary[j] = binary[k] if w > 0 else 0.5
                        if reg:
                            cont[j] = cont[k] if w > 0 else 0.5
                    folds.append(
                        dict(
                            model=model,
                            fold=f,
                            schedule=sd,
                            method=name,
                            alpha=w,
                            cutoff=cuts[j],
                            binary=binary[j],
                            continuous=cont[j] if reg else "",
                            n_cal=n,
                            n_test=len(query),
                        )
                    )
                pool[sd].append((t[query], y[query], pred, decisions))
                if cache:
                    np.savez_compressed(
                        cache / f"{model}_{f}_{sd}.npz",
                        rows=query,
                        names=names,
                        pred=pred,
                        decisions=decisions,
                    )
        for sd in RUNS:
            target, label, score, decision = map(np.concatenate, zip(*pool[sd]))
            for i, name in enumerate(names):
                entries = [
                    x
                    for x in folds
                    if x["model"] == model and x["schedule"] == sd and x["method"] == name
                ]
                assert len(entries) == 5
                f1, auc, ap = metrics(label.astype(int), score[:, i], decision[:, i].astype(int))
                results.append(
                    dict(
                        model=model,
                        schedule=sd,
                        method=name,
                        n=len(label),
                        alpha=np.mean([v["alpha"] for v in entries]),
                        zero_folds=sum(v["alpha"] == 0 for v in entries),
                        mse=np.mean((target - score[:, i]) ** 2),
                        rmse=np.sqrt(np.mean((target - score[:, i]) ** 2)),
                        mae=np.mean(np.abs(target - score[:, i])),
                        macro_f1=f1,
                        roc_auc=auc,
                        AP=ap,
                        binary=np.mean([v["binary"] for v in entries]),
                        continuous=np.mean([v["continuous"] for v in entries]) if reg else np.nan,
                    )
                )
        print(model, "verified and evaluated", flush=True)
    write(out / "anchor_folds.csv", folds)
    write(out / "profiles.csv", exposure)
    write(out / "anchor_schedules.csv", results)
    write(out / "anchors.csv", summarise(results, ("model", "method", "n"), list(results[0])[4:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshots", "profiles", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--cache", type=Path, help="Optional private predictions directory")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a = p.parse_args()
    run(a.snapshots, a.profiles, a.out, a.models, a.cache)
