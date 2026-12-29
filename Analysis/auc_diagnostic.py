"""Decompose *observed* AUROC and AP changes into changes in pair-fold means
and changes in deviations. Average the two orders of replacing components.

This uses all queries for a given pair/fold and is a retrospective diagnostic.
Hybrid scores may fall outside [0,1] and are used for ranking only.
"""

import argparse
from pathlib import Path
import numpy as np
from pooled import metrics
from reversals import MODELS, RUNS, write
from score_components import summarise, groupmeans


def change(label, e, f, idx):
    # f -> e. Endpoints are always the untouched original arrays.
    e_bar = groupmeans(idx, e)
    f_bar = groupmeans(idx, f)

    def values(x):
        return metrics(label, x, np.zeros(len(x), bool))[1:]

    old = values(f)
    new = values(e)
    ef = values(e_bar + (f - f_bar))
    fe = values(f_bar + (e - e_bar))
    # Swap the pair means first or second. Symmetric calculation for deviations.
    pair = 0.5 * ((ef - old) + (new - fe))
    dev = 0.5 * ((fe - old) + (new - ef))
    np.testing.assert_allclose(pair + dev, new - old, atol=1.0e-12)
    return [
        dict(
            metric=metric,
            original=old[i],
            matched=new[i],
            difference=new[i] - old[i],
            swap_mean_first=ef[i] - old[i],
            swap_mean_last=new[i] - fe[i],
            pair_part=pair[i],
            swap_deviation_first=fe[i] - old[i],
            swap_deviation_last=new[i] - ef[i],
            deviation_part=dev[i],
        )
        for i, metric in enumerate(["ROC-AUC", "AP"])
    ]


def rescale(x):
    """Use unit variance without centring. Subtracting a mean can merge tiny probabilities."""
    x = np.asarray(x, dtype=float)
    values, ix, counts = np.unique(x, return_counts=True, return_inverse=True)
    mid = np.cumsum(counts) - 0.5 * (counts - 1)
    if len(values) == 1:
        return x, mid[ix.ravel()]
    scaled = values / x.std()
    if not np.all(np.diff(scaled) > 0):
        raise ValueError("Scaling introduced new ties")
    return scaled[ix.ravel()], mid[ix.ravel()]


def scale_checks(y, matched, comparator, index):
    output = change(y, matched, comparator, index)
    for prefix, e, r in zip(
        ("unit_sd", "midrank"), rescale(matched), rescale(comparator), strict=True
    ):
        for base, alt in zip(output, change(y, e, r, index), strict=True):
            for k in ("original", "matched", "difference"):
                np.testing.assert_allclose(base[k], alt[k], rtol=0, atol=1e-14)
            for k in ("pair_part", "deviation_part"):
                base[prefix + "_" + k] = alt[k]
    return output


def run(archive, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    local = []
    for model in MODELS:
        folds = []
        for f in range(5):
            with np.load(archive / f"{model}_{f}.npz") as z:
                m = z["scenario"] == 0
                folds.append(
                    (
                        np.full(m.sum(), f),
                        z["pair"][m],
                        z["y"][m],
                        z["scores"][:9, m].T.astype(float),
                    )
                )
        f, p, y, s = map(np.concatenate, zip(*folds))
        index = np.unique(np.c_[f, p], axis=0, return_inverse=True)[1].ravel()
        for i, arm in enumerate(["RNA-free", "Reassigned"], 1):
            for j, schedule in enumerate(RUNS):
                for fold in range(5):
                    m = f == fold
                    groups = np.unique(p[m], return_inverse=True)[1].ravel()
                    for record in change(y[m], s[m, j], s[m, 3 * i + j], groups):
                        local.append(
                            dict(model=model, reference=arm, schedule=schedule, fold=fold, **record)
                        )
                for record in scale_checks(y, s[:, j], s[:, 3 * i + j], index):
                    records.append(dict(model=model, reference=arm, schedule=schedule, **record))
    write(out / "rank_by_fold.csv", local)
    write(
        out / "rank_fold_mean.csv",
        summarise(local, ("model", "reference", "metric"), list(local[0])[5:]),
    )
    write(out / "rank_loss_schedule.csv", records)
    write(
        out / "rank_loss.csv",
        summarise(records, ("model", "reference", "metric"), list(records[0])[4:]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
