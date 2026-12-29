"""Reassign held-out profiles in matched MatchMaker fits without retraining.

An assignment is a uniform random derangement of the complete set of held-out
lines in a fold. It is shared across every combination and all three schedules.
The evaluation panel never changes. Reference quantiles are descriptive only.
"""

import argparse, json
from pathlib import Path
import numpy as np
from reversals import RUNS, write
from order_audit import read_fold, tri
from anchored_predictions import snapshot


def mappings(n, draws, rng):
    # Rejection sampling from uniform permutations. First row is the identity.
    ids = np.arange(n)
    result = [ids]
    while len(result) <= draws:
        proposed = rng.permutation(n)
        if np.all(proposed != ids):
            result.append(proposed)
    return np.array(result)


def evaluate(u, profiles, lookup, maps):
    """Use a table indexed by line dyad and substitute profiles for each dyad."""
    pi = u["p"]
    a, b = tri(pi)
    use = u["o"][a] != u["o"][b]
    a, b = a[use], b[use]
    n = len(profiles)
    i, j = np.searchsorted(profiles, u["c"][a]), np.searchsorted(profiles, u["c"][b])
    assert np.all(i < j)
    observed = np.c_[np.sign(u["t"][a] - u["t"][b]), u["y"][a] - u["y"][b]]
    enabled = np.isfinite(observed) & (observed != 0)
    # First two columns store the true pair-normalised win weights of each comparison.
    w = np.zeros_like(observed)
    for k in range(2):
        p = pi[a[enabled[:, k]]]
        freq = np.bincount(p)
        w[enabled[:, k], k] = observed[enabled[:, k], k] / (np.count_nonzero(freq) * freq[p])
    assert np.allclose(abs(w).sum(0), 1)
    orig = np.column_stack([i, j])
    dyads, indices = np.unique(orig, axis=0, return_inverse=True)
    order = np.argsort(indices.ravel())
    starts = np.r_[0, np.flatnonzero(np.diff(indices.ravel()[order])) + 1, len(i)]
    s, t = np.triu_indices(n, 1)
    # 3 separate score columns = same schedules for every permutation.
    assert np.isfinite(lookup[np.unique(pi)]).all()
    diff = np.sign(np.nan_to_num(lookup[:, s, :] - lookup[:, t, :])).astype(np.int8)
    total = np.zeros((len(maps), 4))
    den = 0
    for (p, q), l, r in zip(dyads, starts[:-1], starts[1:]):
        ix = order[l:r]
        assert np.all((i[ix] == p) & (j[ix] == q))
        values = diff[pi[a[ix]]]
        table = np.zeros((n, n, 4))
        hit_weight = values.mean(axis=2).T @ w[ix]
        table[s, t, :2] = hit_weight
        table[t, s, :2] = -hit_weight
        group = observed[ix, 1]
        a1 = values[group == 1]
        b1 = values[group == -1]
        if len(a1) and len(b1):
            den += 1
            ap = (a1 == 1).sum(axis=0)
            am = (a1 == -1).sum(axis=0)
            bp = (b1 == 1).sum(axis=0)
            bm = (b1 == -1).sum(axis=0)
            size = len(a1) + len(b1)
            table[s, t, 2] = (ap * bm).mean(axis=1) / (len(a1) * len(b1))
            table[t, s, 2] = (am * bp).mean(axis=1) / (len(a1) * len(b1))
            table[s, t, 3] = table[t, s, 3] = ((ap + bp) * (am + bm)).mean(axis=1) / (
                size * (size - 1)
            )
        total += table[maps[:, p], maps[:, q]]
    assert den
    total[:, :2] = 0.5 + 0.5 * total[:, :2]
    total[:, 2:] /= den
    return np.c_[total, total[:, 2] - total[:, 3]]


def run(root, archive, grid, out, draws=9999):
    folder = snapshot(root, "MatchMaker")
    with np.load(folder / "evaluation_data.npz") as z:
        d = dict(z)
    global_pairs = np.unique(np.sort(np.c_[d["da"], d["db"]], axis=1), axis=0)
    jobs = json.loads((folder / "gate.json").read_text())["jobs"]
    rng = np.random.default_rng(20261228)
    scores = []
    checks = []
    for f in range(5):
        u = read_fold(archive, "MatchMaker", f)
        profiles = np.unique(u["c"])
        assert len(profiles) == len(np.unique(u["o"]))
        covers = np.unique(u["p"])
        lookup = np.full((int(covers.max()) + 1, len(profiles), 3), np.nan)
        for k, sd in enumerate(RUNS):
            (entry,) = [
                e
                for e in jobs
                if e["job"]["condition"] == "E"
                and e["job"]["schedule"] == sd
                and e["job"]["fold"] == f
            ]
            with np.load(grid / (entry["job"]["request_id"] + ".npz")) as z:
                assert str(z["sha"]) == entry["model_sha256"]
                assert np.array_equal(profiles, z["cells"]) and np.array_equal(
                    global_pairs[covers], z["pairs"]
                )
                lookup[covers, :, k] = z["scores"]
        identity = lookup[u["p"], np.searchsorted(profiles, u["c"])]
        error = np.abs(identity - u["s"][:, :3]).max()
        np.testing.assert_allclose(identity, u["s"][:, :3], rtol=2.0e-5, atol=2.0e-4)
        perms = mappings(len(profiles), draws, rng)
        result = evaluate(u, profiles, lookup, perms)
        scores.append(result)
        checks.append(
            dict(
                fold=f,
                lines=len(profiles),
                pairs=len(covers),
                units=len(u["c"]),
                max_replay_error=error,
                **dict(
                    zip(["continuous", "binary", "recovery", "expectation", "excess"], result[0])
                ),
            )
        )
        print(f, error, result[0], flush=True)
    a = np.mean(scores, axis=0)
    records = []
    for k, label in enumerate(["continuous", "binary", "recovery", "expectation", "excess"]):
        obs = a[0, k]
        v = a[1:, k]
        l, m, h = np.quantile(v, [0.025, 0.5, 0.975])
        records.append(
            dict(
                metric=label,
                seed=20261228,
                draws=draws,
                observed=obs,
                mean=v.mean(),
                p025=l,
                median=m,
                p975=h,
                at_least_observed=int((v >= obs).sum()),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "assignment_folds.csv", checks)
    write(out / "held_assignments.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "grid", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--draws", type=int, default=9999)
    run(**vars(p.parse_args()))
