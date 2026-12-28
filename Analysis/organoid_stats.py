"""Exploratory transfer. Keep all records from one donor together in each draw."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def sets(Y):
    out = []
    for col in Y:
        a, b = np.where(col[:, None] > col[None, :])
        assert len(a) > 0
        out.append((a, b))
    return out


def calc(Y, S, boot=20000, reps=49999):
    # S: condition × pair × donor
    ix = sets(Y)
    n = Y.shape[1]
    narm, ngroup, _ = S.shape
    correct = [(np.sign(S[:, i, l] - S[:, i, r]) + 1) / 2 for i, (l, r) in enumerate(ix)]
    point = np.stack([v.mean(1) for v in correct], axis=1)

    def rep(W):
        terms = []
        for v, (l, r) in zip(correct, ix):
            pairs = W[:, l] * W[:, r]
            total = pairs.sum(1)
            terms.append(pairs @ v.T / np.where(total > 0, total, np.nan)[:, None])
        return np.mean(terms, axis=0)

    omit = rep(1 - np.eye(n))
    rng = np.random.default_rng(20261219)
    B = rng.multinomial(n, np.full(n, 1.0 / n), size=boot)
    U = np.concatenate([rep(b) for b in np.array_split(B, max(boot // 1000, 1))])
    U = U[np.isfinite(U).all(1)]
    groups = np.unique(np.isfinite(Y).T, axis=0, return_inverse=True)[1].ravel()
    rng = np.random.default_rng(20261220)
    null = []
    for off in range(0, reps, 2000):
        b = min(2000, reps - off)
        Q = np.tile(np.arange(n), (b, 1))
        for g in np.unique(groups):
            sel = np.where(groups == g)[0]
            Q[:, sel] = sel[np.argsort(rng.random((b, len(sel))), axis=1)]
        assert np.all(groups[Q] == groups)
        null.append(
            np.mean(
                [
                    0.5 + 0.5 * np.sign(S[0, i, Q[:, l]] - S[0, i, Q[:, r]]).mean(1)
                    for i, (l, r) in enumerate(ix)
                ],
                axis=0,
            )
        )
    null = np.concatenate(null)

    def ci(z):
        return np.quantile(z, [0.025, 0.975]).tolist()

    obs = point.mean(1)
    low = (1 + np.sum(null <= obs[0] + 1e-12)) / (reps + 1)
    high = (1 + np.sum(null >= obs[0] - 1e-12)) / (reps + 1)
    return {
        "by_pair": point.tolist(),
        "contrasts_per_pair": [len(a) for a, b in ix],
        "macro": obs.tolist(),
        "CI_by_arm": [ci(u) for u in U.T],
        "delta_vs_free": float(obs[0] - obs[1]),
        "CI_vs_free": ci(U[:, 0] - U[:, 1]),
        "delta_vs_permuted": float(obs[0] - obs[2]),
        "CI_vs_permuted": ci(U[:, 0] - U[:, 2]),
        "boot_valid": len(U),
        "boot_total": boot,
        "leave_one_out_E_range": [float(omit[:, 0].min()), float(omit[:, 0].max())],
        "permutations": len(null),
        "strata_sizes": np.bincount(groups).tolist(),
        "null_mean": float(null.mean()),
        "permutation_p_two_sided": float(min(1, 2 * min(low, high))),
    }


def read_panel(path):
    partners = ("BI-2865", "MRTX1133", "Sotorasib")
    arms = ("E_score", "RNA-free_score", "E__permuted_score")
    y = np.full((3, 21), np.nan)
    scores = np.zeros((3, 3, 21))
    with path.open(newline="", encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            i, j = partners.index(r["partner"]), int(r["donor"])
            if not 0 <= j < 21 or np.isfinite(y[i, j]):
                raise ValueError("Check donor indices or duplicate rows.")
            y[i, j] = float(r["Bliss_window"])
            scores[:, i, j] = [float(r[k]) for k in arms]
            if not np.isfinite(y[i, j]) or not np.isfinite(scores[:, i, j]).all():
                raise ValueError("Non-finite measurement or score")
    if not np.isfinite(y).any(0).all() or not (np.isfinite(y).sum(1) == 13).all():
        raise ValueError("Expected 21 donors, 13 observed per combination.")
    return y, scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    args = ap.parse_args()
    print(json.dumps(calc(*read_panel(args.table)), allow_nan=False, indent=2))
