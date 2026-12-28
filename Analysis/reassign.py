"""Randomise score profiles coherently where every origin has the same exposure panel."""

from pathlib import Path
from itertools import permutations
import sys
import numpy as np
from within import units, center, comparisons
from reversals import MODELS, write as save


def panel(u):
    p, o, _, y, _, s = u
    origins = np.unique(o)
    pairs = np.unique(p)
    n = len(origins)
    if (
        len(p) != len(pairs) * n
        or len(np.unique(np.c_[p, o], axis=0)) != len(p)
        or not np.isfinite(y).all()
    ):
        return None
    order = np.lexsort((o, p))
    return y[order].reshape(-1, n), s[order, :3].reshape(-1, n, 3)


def lookup(y, s):
    # Enumerate small fold-specific permutations. Row zero is always the identity.
    assert y.shape[1] <= 8
    perms = np.array(list(permutations(range(y.shape[1]))))
    k, i, j = np.where(y[:, :, None] > y[:, None, :])
    count = np.bincount(k)
    w = 1 / (count[k] * np.count_nonzero(count))
    v = []
    for perm in perms:
        win = 0.5 + 0.5 * np.sign(s[k, perm[i]] - s[k, perm[j]])
        v.append(w @ win.mean(1))
    return np.array(v)


def run(archive, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    grids = {}
    for m in MODELS:
        grids[m] = [panel(units(archive, m, f)) for f in range(5)]
        records.append(dict(model=m, complete_folds=sum(a is not None for a in grids[m])))
    save(out / "permutation_support.csv", records)
    assert [r["model"] for r in records if r["complete_folds"] == 5] == ["CCSynergy"]
    seq = [lookup(*g) for g in grids["CCSynergy"]]
    reference = np.mean(
        [center(comparisons(units(archive, "CCSynergy", f)))[:3].mean() for f in range(5)]
    )
    seed = 20261221
    rng = np.random.default_rng(seed)
    n = 9999
    means = np.mean([v[rng.integers(len(v), size=n)] for v in seq], axis=0)
    obs = np.mean([v[0] for v in seq])
    assert abs(reference - obs) < 1e-12
    extreme = (means >= obs - 1.0e-12).sum()
    lo, median, hi = np.quantile(means, [0.025, 0.5, 0.975])
    result = dict(
        model="CCSynergy",
        seed=seed,
        draws=n,
        observed=obs,
        reference_p025=lo,
        reference_median=median,
        reference_p975=hi,
        at_least_observed=extreme,
        upper_tail_plus_one=(extreme + 1) / (n + 1),
    )
    save(out / "fixed_score_reassignment.csv", [result])
    print(result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
