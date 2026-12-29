"""Create a strictly local, reduced input for the paired and reversal audit.

Only derived contributions are kept. Group indices and rare counts can still
link observations. This is NOT a licence, anonymity guarantee or release.
"""
import argparse
import os
from pathlib import Path
import numpy as np


def encode(block):
    p, i, j, a, b, win = block
    n = np.bincount(p)[p]
    # The actual winner, drug identities and profile identifiers are unnecessary.
    ends = np.c_[np.minimum(i, j), np.maximum(i, j), np.minimum(a, b), np.maximum(a, b), n]
    # Each condition stores total half-wins over the three training schedules.
    credit = 2 * win.reshape(len(p), -1, 3).sum(2)
    assert np.isin(credit, range(7)).all()
    result = np.column_stack((ends, credit))
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() < 2**31
    # Sorting by cluster tuples removes the original order of pairs.
    return result[np.lexsort(ends.T[::-1])].astype('<i4')


def crossing(groups, tolerance):
    # No dyad, pair, drug or outcome keys are retained in these histograms.
    records = []
    for first, second in groups.values():
        if not first or not second:
            continue
        row = []
        for vals in (first, second):
            a = np.array(vals)
            row.extend([np.repeat(len(a), 10), (a > tolerance).sum(0), (a < -tolerance).sum(0)])
        records.append(np.stack(row, 1))
    arr = np.stack(records)
    return arr[np.lexsort(arr.reshape(len(arr), -1).T)].astype('<i4')


def main(data, archive, out):
    import reversals, within
    from order_audit import read_fold
    from panel_checks import grid, common_scores
    if not __debug__:
        raise ValueError("Keep assertions enabled.")
    arrays = {}
    for model in reversals.MODELS:
        for fold in range(5):
            k = f"{model}_{fold}"
            u = read_fold(archive, model, fold)
            scores = u["s"]
            if model in ("CCSynergy", "MatchMaker"):
                g, ix = grid(model, fold, u, data)
                scores = np.column_stack([scores, *common_scores(g, ix)])
            units = u["p"], u["o"], u["d"], u["y"], u["t"], scores
            arrays[k+"_B"] = encode(within.comparisons(units))
            if model in within.REGRESSORS:
                arrays[k+"_C"] = encode(within.comparisons(units, 0))
            with np.load(archive / (k+".npz"), allow_pickle=False) as rec:
                groups = reversals.units(rec)
            for name, tol in [("_R", 0), ("_T", 1e-6)]:
                arrays[k+name] = crossing(groups, tol)
    assert len(arrays) == 145
    out.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with out.open("xb") as f:
        os.chmod(out, 0o600)
        np.savez_compressed(f, **arrays)
    print(len(arrays), "numeric arrays,", out.stat().st_size, "compressed bytes.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "archive", "out"):
        cli.add_argument(k, type=Path)
    main(**vars(cli.parse_args()))
