"""Conditional test-panel sensitivity. Never resample training schedules as patients."""

import argparse
from pathlib import Path
import numpy as np
from reversals import MODELS, write

REGRESSORS = {"CCSynergy", "MARSY", "MatchMaker", "TranSynergy", "UniSyn"}

FIELDS = ["E", "free", "reassigned", "E_minus_free", "E_minus_reassigned"]
B = 5000
SEED = 20261221


def units(archive, model, f):
    name = f"{model}_{f}.npz"
    with np.load(archive / name) as z, np.load(archive / "enrichment" / name) as extra:
        m = z["scenario"] == 0
        pair, cell, origin, y = (z[k][m] for k in ("pair", "cell", "origin", "y"))
        scores = z["scores"][:9, m]
        t, drug = extra["target"], extra["drugs"]
    assert np.array_equal(t > 10 if model in REGRESSORS else t, y)
    pc, ix, r, n = np.unique(
        np.c_[pair, cell], axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    r = r.ravel()
    assert np.array_equal(origin[ix][r], origin) and np.array_equal(drug[ix][r], drug)

    def mean(v):
        return np.bincount(r, weights=v) / n

    prob = mean(y)
    return (
        pc[:, 0],
        origin[ix],
        drug[ix],
        np.where((prob == 0) | (prob == 1), prob, np.nan),
        mean(t),
        np.stack([mean(v) for v in scores], axis=1),
    )


def comparisons(u, gap=None):
    """Orient every contrast from higher to lower observed response."""
    pair, origin, drug, label, target, score = u
    y = label if gap is None else target
    starts = np.r_[0, np.flatnonzero(np.diff(pair)) + 1, len(pair)]
    # Only allocate the upper triangle of each pair block.
    sizes = starts[1:] - starts[:-1]
    ix = []
    jx = []
    for n in np.unique(sizes[sizes > 1]):
        start = starts[:-1][sizes == n, None]
        i, j = np.triu_indices(n, 1)
        ix.append((start + i).ravel())
        jx.append((start + j).ravel())
    i, j = np.concatenate(ix), np.concatenate(jx)
    diff = y[i] - y[j]
    take = (origin[i] != origin[j]) & (np.abs(diff) > 0) & (np.abs(diff) >= (gap or 0))
    i, j, d = i[take], j[take], diff[take]
    assert np.array_equal(drug[i], drug[j])
    p = np.unique(pair[i], return_inverse=True)[1].ravel()
    win = 0.5 + 0.5 * np.sign(d)[:, None] * np.sign(score[i] - score[j])
    return p, origin[i], origin[j], drug[i, 0], drug[i, 1], win


def center(c, omit=None):
    p, i, j, _, _, w = c
    ok = slice(None) if omit is None else ((i != omit) & (j != omit))
    group = p[ok]
    if not len(group):
        return np.full(9, np.nan)
    count = np.bincount(group)
    return (1 / count[group]) @ w[ok] / np.count_nonzero(count)


def contrasts(a):
    return np.concatenate([a, a[..., 0:1] - a[..., 1:3]], axis=-1)


def aggregate(a):
    return contrasts(a.reshape(*a.shape[:-1], 3, 3).mean(-1))


def multipliers(cs, B, seed):
    """Draw once per distinct node per replicate. Reuse across folds, arms and positions."""
    rng = np.random.default_rng(seed)
    no = 1 + max(max(c[1].max(), c[2].max()) for c in cs)
    nd = 1 + max(max(c[3].max(), c[4].max()) for c in cs)
    O = rng.exponential(size=(no, B))
    D = rng.exponential(size=(nd, B))
    estimates = np.zeros((B, 3))
    for p, i, j, a, b, w in cs:
        base = 1 / np.bincount(p)[p]
        wins = np.ascontiguousarray(w.reshape(-1, 3, 3).mean(-1))
        # One column per draw. Batch to bound peak memory for large panels.
        same = a == b
        for start in range(0, B, 48):
            s = slice(start, start + 48)
            weight = O[i, s] * O[j, s]
            weight *= D[a, s]
            weight *= D[b, s] if not same.any() else np.where(same[:, None], 1, D[b, s])
            weight *= base[:, None]
            estimates[s] += (weight.T @ wins) / weight.sum(0)[:, None] / len(cs)
    return contrasts(estimates)


def support(archive, model):
    pairs = []
    eligible = []
    n = seen = 0
    for fold in range(5):
        with np.load(archive / f"{model}_{fold}.npz") as z:
            primary = z["scenario"] == 0
            n += int(primary.sum())
            seen += int(z["seen"][primary].sum())
        pair, origin, drug, label, _, _ = units(archive, model, fold)
        pos = {}
        neg = {}
        for p, g, v in zip(pair, origin, label):
            if np.isfinite(v):
                (pos if v else neg).setdefault(p, set()).add(g)
        pairs.append(set(pair))
        eligible.append({p for p in pos.keys() & neg.keys() if len(pos[p] | neg[p]) > 1})
    return dict(
        model=model,
        n=n,
        seen=seen,
        eligible_unique=len(set.union(*eligible)),
        distinct_pairs=len(set.union(*pairs)),
        eligible_pair_folds=sum(map(len, eligible)),
        pair_folds=sum(map(len, pairs)),
    )


def run(archive, out, draws, models):
    out.mkdir(exist_ok=True, parents=True)
    table = []
    intervals = []
    for model in models:
        block = [units(archive, model, f) for f in range(5)]
        for gap in [None, 0, 10, 20] if model in REGRESSORS else [None]:
            cs = [comparisons(u, gap) for u in block]
            assert all(len(c[0]) for c in cs)
            point = aggregate(np.mean([center(c) for c in cs], axis=0))
            count = sum(len(c[0]) for c in cs)
            if gap is None:
                coverage = support(archive, model)
                assert coverage["eligible_pair_folds"] == sum(len(set(c[0])) for c in cs)
                table.append(
                    dict(**coverage, contrasts=count, **dict(zip(FIELDS[:3], point[:3])))
                )
            if draws:
                h = MODELS.index(model)
                seed = SEED + (0 if h == 1 else h)
                lo, hi = np.quantile(multipliers(cs, draws, seed), [0.025, 0.975], axis=0)
                for k, field in enumerate(FIELDS):
                    intervals.append(
                        dict(
                            model=model,
                            gap="binary" if gap is None else gap,
                            measure=field,
                            estimate=point[k],
                            p025=lo[k],
                            p975=hi[k],
                            draws=draws,
                            seed=seed,
                            comparisons=count,
                            pair_folds=sum(len(set(c[0])) for c in cs),
                        )
                    )
        print(model, flush=True)
    write(out / "table2.csv", table)
    if draws:
        write(out / "intervals.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument(
        "--draws", type=int, default=0, help="Specify 5000 to reproduce the interval worksheets."
    )
    opts = parser.parse_args()
    run(opts.archive, opts.output, opts.draws, [opts.model] if opts.model else MODELS)
