"""Use calibration origins as the reference for a network's pair-specific level.

No test outcomes or other test profiles enter a prediction. On calibration rows
the entire origin is left out of the reference value. The original weights and
all earlier ceilings, splits and thresholds are held to their stated protocols.
"""

from pathlib import Path
import argparse
import numpy as np
from anchored_predictions import pair_fit, load_neural, indices, snapshot, calibrated_weight, cutoff
from within import REGRESSORS, SEED
from anchor_intervals import draws
from pooled import metrics
from reversals import MODELS, RUNS, write
from score_components import summarise, ARMS


def centred(pair, origin, score, n):
    """First n scores form the reference panel. No matching origin across panels."""
    assert n > 0 and n < len(pair) and not np.intersect1d(origin[:n], origin[n:]).size
    size = 1 + int(pair.max())
    groups, ix, num = np.unique(
        np.c_[pair[:n], origin[:n]], axis=0, return_inverse=True, return_counts=True
    )
    ix = ix.ravel()
    anchor = np.zeros(size, float)
    pairs, first = np.unique(pair[:n], return_index=True)
    anchor[pairs] = score[first]
    offset = score - anchor[pair]
    ms = np.bincount(ix, weights=offset[:n]) / num
    total = np.bincount(groups[:, 0], weights=ms, minlength=size)
    count = np.bincount(groups[:, 0], minlength=size)
    sums = total[pair]
    available = count[pair]
    sums[:n] -= ms[ix]
    available[:n] -= 1
    change = np.zeros(len(pair), float)
    k = available > 0
    change[k] = offset[k] - sums[k] / available[k]
    return change, available


def correct(model, pair, origin, score, anchor, y_cal):
    n = len(y_cal)
    delta, count = centred(pair, origin, score, n)
    alpha = calibrated_weight(anchor[:n], anchor[:n] + delta[:n], y_cal)
    value = anchor + alpha * delta
    actual = value if model in REGRESSORS else np.clip(value, 0.0, 1.0)
    label = y_cal > 10 if model in REGRESSORS else y_cal.astype(bool)
    cut, incl = cutoff(model, label, actual[:n])
    decision = actual[n:] >= cut if incl else actual[n:] > cut
    return (
        actual[n:],
        decision,
        dict(
            weight=alpha,
            threshold=cut,
            cal_available=int(np.sum(count[:n] > 0)),
            available=int(np.sum(count[n:] > 0)),
            clipped=int(np.sum(value[n:] != actual[n:])),
        ),
    )


def run(root, cache, out, B=5000):
    out.mkdir(exist_ok=True, parents=True)
    summaries = []
    schedules = []
    intervals = []
    byfold = []
    for h, model in enumerate(MODELS):
        folder = snapshot(root, model)
        with np.load(folder / "evaluation_data.npz") as z:
            d = dict(z)
        pair = indices(np.sort(np.c_[d["da"], d["db"]], axis=1))
        cell = d["ci"]
        t = d["target"].reshape(len(cell), -1)[:, 0].astype(float)
        y = t > 10 if model in REGRESSORS else t.astype(bool)
        o = indices(d["cell_groups"])[cell]
        group = indices(d["drug_groups"])
        pool = {s: [] for s in RUNS}
        methods = list(ARMS) + ["Pair mean", "Original E", "Pair to E"]
        for f in range(5):
            with np.load(folder / f"splits/cold_{f}.npz") as z:
                fit, cal, held = [z[k] for k in ("fit", "cal", "unseen_cell_seen_drugs")]
            rows = np.r_[cal, held]
            n = len(cal)
            mu = pair_fit(pair, cell, t, fit)[0][rows]
            assert not np.intersect1d(o[fit], o[rows]).size
            for s in RUNS:
                scores, _ = load_neural(folder, model, f, cal, held, s)
                vals = []
                decisions = []
                for name, signal in zip(ARMS, scores):
                    a, b, info = correct(model, pair[rows], o[rows], signal, mu, t[cal])
                    vals.append(a)
                    decisions.append(b)
                    byfold.append(
                        dict(
                            model=model,
                            arm=name,
                            schedule=s,
                            fold=f,
                            cal_rows=n,
                            rows=len(held),
                            **info,
                        )
                    )
                with np.load(cache / f"{model}_{f}_{s}.npz") as z:
                    assert np.array_equal(held, z["rows"])
                    cols = [z["names"].tolist().index(k) for k in ("Pair mean", "E", "Pair to E")]
                    vals.extend(z["pred"][:, cols].T)
                    decisions.extend(z["decisions"][:, cols].T)
                    np.testing.assert_array_equal(vals[3], mu[n:])
                    np.testing.assert_array_equal(vals[4], scores[0][n:])
                pool[s].append((held, np.column_stack(vals), np.column_stack(decisions)))
        errors = []
        for s in RUNS:
            rows, score, dec = map(np.concatenate, zip(*pool[s]))
            assert len(np.unique(rows)) == len(rows)
            loss = (score - t[rows, None]) ** 2
            errors.append(loss)
            for i, name in enumerate(methods):
                a = [
                    r
                    for r in byfold
                    if r["model"] == model and r["schedule"] == s and r["arm"] == name
                ]
                f1, auc, ap = metrics(y[rows].astype(int), score[:, i], dec[:, i].astype(int))
                if not a:
                    continue
                schedules.append(
                    dict(
                        model=model,
                        arm=name,
                        schedule=s,
                        rows=len(rows),
                        available=sum(r["available"] for r in a),
                        weight=np.mean([r["weight"] for r in a]),
                        zero_folds=sum(r["weight"] == 0 for r in a),
                        clipped=sum(r["clipped"] for r in a),
                        mse=loss[:, i].mean(),
                        rmse=np.sqrt(loss[:, i].mean()),
                        macro_f1=f1,
                        roc_auc=auc,
                        AP=ap,
                    )
                )
        loss = np.mean(errors, axis=0)
        diff = loss[:, [0]] - loss[:, 1:]
        seed = SEED + (0 if h == 1 else h)
        sample = draws(diff, o[rows], group[d["da"][rows]], group[d["db"][rows]], B, seed)
        lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
        for k, name in enumerate(methods[1:]):
            intervals.append(
                dict(
                    model=model,
                    comparison=name,
                    rows=len(rows),
                    mse_difference=diff[:, k].mean(),
                    p025=lo[k],
                    p975=hi[k],
                    draws=B,
                    seed=seed,
                )
            )
        print(model, flush=True)
    write(out / "centred_folds.csv", byfold)
    write(out / "centred_schedules.csv", schedules)
    summaries = summarise(schedules, ("model", "arm", "rows", "available"), list(schedules[0])[5:])
    write(out / "centred.csv", summaries)
    write(out / "centred_intervals.csv", intervals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--draws", dest="B", type=int, default=5000)
    run(**vars(p.parse_args()))
