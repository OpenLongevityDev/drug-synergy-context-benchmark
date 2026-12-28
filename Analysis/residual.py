"""One fixed correction on two pre-existing Common panels. No model selection."""

from pathlib import Path
import argparse
import numpy as np
from scipy.sparse import csr_matrix
from reversals import write as save


def evaluate(fit, held, K, fold, perms=999):
    pair, train = np.unique(fit[:, 0], return_inverse=True)
    train = train.ravel()
    n = np.bincount(train)
    means = np.bincount(train, weights=fit[:, 2]) / n
    A = csr_matrix(
        ((fit[:, 2] - means[train]) / n[train], (train, fit[:, 1].astype(int))),
        shape=(len(n), len(K)),
    )
    h = held[np.isin(held[:, 0], pair)]
    p = np.searchsorted(pair, h[:, 0])
    q = h[:, 1].astype(int)
    y = h[:, 2]
    base = means[p]
    # Build eligible comparisons once. A pair receives the same total weight as any other pair.
    starts = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    ii = []
    jj = []
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < 2:
            continue
        i, j = np.triu_indices(b - a, 1)
        ii.extend(a + i)
        jj.extend(a + j)
    i, j = np.array(ii), np.array(jj)
    ok = y[i] != y[j]
    i, j = i[ok], j[ok]
    assert np.all((q[i] != q[j]) & (p[i] == p[j]))
    d = np.sign(y[i] - y[j])
    freq = np.bincount(p[i])
    weights = 0.5 * d / freq[p[i]] / np.count_nonzero(freq)

    def score(correction):
        error = (base - y) + correction
        return float(np.sqrt(np.mean(error**2))), float(
            0.5 + weights @ np.sign(correction[i] - correction[j])
        )

    def correction(kernel):
        return (A @ kernel)[p, q]

    rm0, c0 = score(np.zeros_like(y))
    rm, c = score(correction(K))
    rng = np.random.default_rng(20261221 + fold)
    null = np.array(
        [
            score(correction(K[np.ix_(rng.permutation(len(K)), rng.permutation(K.shape[1]))]))
            for _ in range(perms)
        ]
    )
    result = dict(
        fold=fold,
        fit_origins=K.shape[0],
        held_origins=K.shape[1],
        all_units=len(held),
        seen_units=len(h),
        eligible_pairs=np.count_nonzero(freq),
        comparisons=len(i),
        fit_singleton_units=int((n[p] == 1).sum()),
        permutations=perms,
        seed=20261221 + fold,
    )
    for k, j, b, v in [("rmse", 0, rm0, rm), ("ordering", 1, c0, c)]:
        lo, mid, hi = np.quantile(null[:, j], [0.025, 0.5, 0.975])
        result.update(
            {
                k + "_prior": b,
                k + "_matched": v,
                k + "_p025": lo,
                k + "_median": mid,
                k + "_p975": hi,
                k + "_as_good": int(np.sum(null[:, j] <= v if j == 0 else null[:, j] >= v)),
            }
        )
    result.update(
        mae_prior=float(np.mean(abs(base - y))),
        mae_matched=float(np.mean(abs(base + correction(K) - y))),
    )
    return result, null


def run(folder, out):
    rows = []
    draws = []
    sensitivity = []
    out.mkdir(exist_ok=True, parents=True)
    for f in (0, 2):
        with np.load(folder / f"residual_{f}.npz") as z:
            fit, held, K = z["fit"], z["held"], z["similarity"]
            r, null = evaluate(fit, held, K, f)
            # Post hoc influence check. Drop only the single extreme unit from either panel.
            a, b = fit[abs(fit[:, 2]) < 20000], held[abs(held[:, 2]) < 20000]
            assert len(a) + len(b) == len(fit) + len(held) - 1
            r2, _ = evaluate(a, b, K, f, perms=1)
            sensitivity.append(
                dict(
                    fold=f,
                    excluded_from="fit" if len(a) < len(fit) else "held",
                    **{
                        k: r2[k]
                        for k in (
                            "seen_units",
                            "eligible_pairs",
                            "rmse_prior",
                            "rmse_matched",
                            "mae_prior",
                            "mae_matched",
                            "ordering_prior",
                            "ordering_matched",
                        )
                    },
                )
            )
        rows.append(r)
        print(r, flush=True)
        draws.extend(
            dict(fold=f, draw=i + 1, rmse=x, ordering=y) for i, (x, y) in enumerate(null)
        )
    save(out / "residual_pilot.csv", rows)
    save(out / "residual_influence.csv", sensitivity)
    save(out / "residual_reassignments.csv", draws)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("common", type=Path, help="Directory holding the two residual input archives")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.common, args.output)
