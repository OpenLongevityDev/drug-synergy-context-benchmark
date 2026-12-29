"""Fixed-prediction squared-loss differences. The same cluster weight applies
to a record in every method and schedule. Weight by record across all folds.
"""

from pathlib import Path
import argparse
import numpy as np
from anchored_predictions import snapshot, indices
from reversals import MODELS, RUNS, write
from within import SEED


def draws(errors, o, a, b, B, seed):
    rng = np.random.default_rng(seed)
    n = 1 + int(o.max())
    m = 1 + int(max(a.max(), b.max()))
    ow = rng.exponential(size=(n, B))
    dw = rng.exponential(size=(m, B))
    assert np.all(a != b)
    res = np.empty((B, errors.shape[1]))
    for start in range(0, B, 48):
        h = slice(start, start + 48)
        weight = ow[o, h] * dw[a, h] * dw[b, h]
        res[h] = weight.T @ errors / weight.sum(axis=0)[:, None]
    return res


def run(root, cache, out, B=5000):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for h, model in enumerate(MODELS):
        folder = snapshot(root, model)
        with np.load(folder / "evaluation_data.npz") as z:
            d = dict(z)
        pair = indices(np.sort(np.c_[d["da"], d["db"]], axis=1))
        x = indices(d["drug_groups"])
        o = indices(d["cell_groups"])[d["ci"]]
        rows = []
        errors = []
        unknown = []
        for f in range(5):
            with np.load(folder / f"splits/cold_{f}.npz") as z:
                test = z["unseen_cell_seen_drugs"]
                fit = z["fit"]
                known = np.isin(pair[test], pair[fit])
            row = []
            for sd in RUNS:
                with np.load(cache / f"{model}_{f}_{sd}.npz") as z:
                    assert np.array_equal(test, z["rows"])
                    names = z["names"].tolist()
                    pred = z["pred"]
                    t = d["target"].reshape(len(o), -1)[test, 0].astype(float)
                    row.append((t[:, None] - pred) ** 2)
            rows.extend(test)
            errors.append(np.mean(row, axis=0))
            unknown.extend(~known)
        assert len(rows) == len(set(rows))
        rows = np.array(rows)
        unknown = np.asarray(unknown)
        q = names.index("Pair to E")
        controls = [
            "E",
            "RNA-free",
            "Pair mean",
            "Pair to RNA-free",
            "Pair to Reassigned",
            "Pair + g(E)",
        ]
        loss = np.concatenate(errors)
        diff = loss[:, [q]] - loss[:, [names.index(a) for a in controls]]
        seed = SEED + (0 if h == 1 else h)
        sample = draws(diff, o[rows], x[d["da"][rows]], x[d["db"][rows]], B, seed)
        lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
        for k, ref in enumerate(controls):
            records.append(
                dict(
                    model=model,
                    comparison=ref,
                    n=len(rows),
                    unseen=int(unknown.sum()),
                    mse_difference=diff[:, k].mean(),
                    p025=lo[k],
                    p975=hi[k],
                    known_pairs=diff[~unknown, k].mean(),
                    draws=B,
                    seed=seed,
                )
            )
        print(model, flush=True)
    write(out / "anchor_intervals.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--draws", dest="B", type=int, default=5000)
    run(**vars(p.parse_args()))
