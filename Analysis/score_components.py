"""Audit pooled squared loss and score dispersion on the fixed primary panels.

Inputs use the archive layout produced by prepare_replay.py. Equal weight per
record within a training schedule. The mean-prediction diagnostic sees other
queries for the pair and is not a prospective or deployable prediction rule.
"""

import argparse
from pathlib import Path
import numpy as np
from reversals import MODELS, RUNS, write
from within import REGRESSORS
from pooled import metrics

ARMS = ("E", "RNA-free", "Reassigned")


def groupmeans(idx, a):
    n = np.bincount(idx)
    return (np.bincount(idx, weights=a) / n)[idx]


def components(target, score, idx):
    target = target.astype(float)
    score = score.astype(float)
    target0 = groupmeans(idx, target)
    score0 = groupmeans(idx, score)
    dy = target - target0
    ds = score - score0
    mean_loss = np.mean((target0 - score0) ** 2)
    spread = np.mean(ds**2)
    alignment = 2 * np.mean(ds * dy)
    fluct = np.mean(dy**2)
    err = np.mean((target - score) ** 2)
    within = np.mean((dy - ds) ** 2)
    np.testing.assert_allclose(mean_loss + within, err, rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_allclose(within, fluct + spread - alignment, rtol=1.0e-10, atol=1.0e-12)
    corr = np.corrcoef(score, target)[0, 1] if np.ptp(score) > 0 else np.nan
    return dict(
        mse=err,
        rmse=np.sqrt(err),
        pearson=corr,
        pair_mean_mse=mean_loss,
        within_mse=within,
        target_variance=fluct,
        score_variance=spread,
        twice_covariance=alignment,
        net_dispersion_cost=spread - alignment,
        mae=np.abs(target - score).mean(),
    )


def summarise(records, group, fields):
    combos = {}
    for r in records:
        combos.setdefault(tuple(r[f] for f in group), []).append(r)
    return [
        dict(**dict(zip(group, k)), **{f: np.mean([q[f] for q in values]) for f in fields})
        for k, values in combos.items()
    ]


def analyse(archive, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    effects = []
    for model in MODELS:
        folds = []
        for f in range(5):
            name = f"{model}_{f}.npz"
            with np.load(archive / name) as a, np.load(archive / "enrichment" / name) as e:
                primary = a["scenario"] == 0
                t = e["target"].ravel()
                y = a["y"][primary]
                assert np.array_equal(t > 10 if model in REGRESSORS else t, y)
                p = a["pair"][primary]
                o = a["origin"][primary]
                use = np.bincount(np.unique(np.c_[p, o], axis=0)[:, 0])[p] > 1
                folds.append((np.full(len(p), f), p, t, y, a["scores"][:9, primary].T, use))
        f, p, t, y, s, multi = map(np.concatenate, zip(*folds))
        for sub in ("All", "Multiple origins"):
            mask = np.ones(len(p), bool) if sub == "All" else multi
            idx = np.unique(np.c_[f[mask], p[mask]], axis=0, return_inverse=True)[1].ravel()
            target = t[mask]
            label = y[mask]
            for j, run in enumerate(RUNS):
                current = []
                for b, arm in enumerate(ARMS):
                    score = s[mask, b * 3 + j]
                    fields = components(target, score, idx)
                    null = np.zeros(len(label), bool)
                    auc, ap = metrics(label, score, null)[1:]
                    flat = groupmeans(idx, score)
                    auc0, ap0 = metrics(label, flat, null)[1:]
                    fields.update(
                        auc=auc,
                        ap=ap,
                        flat_auc=auc0,
                        flat_ap=ap0,
                        flat_minus_observed_auc=auc0 - auc,
                        flat_minus_observed_ap=ap0 - ap,
                    )
                    current.append(fields)
                    records.append(
                        dict(
                            model=model,
                            panel=sub,
                            arm=arm,
                            schedule=run,
                            n=len(idx),
                            pair_folds=idx.max() + 1,
                            **fields,
                        )
                    )
                for i in [1, 2]:
                    delta = {k: current[0][k] - current[i][k] for k in fields}
                    effects.append(
                        dict(
                            model=model,
                            panel=sub,
                            contrast="E minus " + ARMS[i],
                            schedule=run,
                            **delta,
                        )
                    )
    write(out / "loss_schedules.csv", records)
    write(
        out / "loss_parts.csv",
        summarise(records, ("model", "panel", "arm", "n", "pair_folds"), list(fields)),
    )
    write(
        out / "loss_differences.csv",
        summarise(effects, ("model", "panel", "contrast"), list(fields)),
    )
    write(out / "loss_differences_schedules.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyse(a.archive, a.out)
