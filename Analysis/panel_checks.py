"""Fixed-prediction diagnostics on the primary panels and metric totals for all settings.

The common ranking uses predictions over the complete grid, never test responses.
The omission ranges have no nominal confidence coverage. No models are fitted.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from order_audit import read_fold
from reversals import MODELS, RUNS, ARMS, write
from within import aggregate, center, comparisons, multipliers, SEED
from pooled import metrics, SCENARIOS


def grid(model, fold, u, directory):
    """Check the rectangular line-by-combination grid for each schedule and fold."""
    from anchored_predictions import snapshot
    from reversals import RUNS

    cells, j = np.unique(u["c"], return_inverse=True)
    pairs, i = np.unique(u["p"], return_inverse=True)
    i, j = i.ravel(), j.ravel()
    assert len(cells) == len(np.unique(u["o"]))
    scores = np.full((len(pairs), len(cells), 3), np.nan)
    if model == "CCSynergy":
        assert len(i) == len(cells) * len(pairs)
        scores[i, j] = u["s"][:, :3]
    else:
        assert model == "MatchMaker"
        root = snapshot(directory / "panels", model)
        with np.load(root / "evaluation_data.npz") as d:
            native = np.unique(np.sort(np.c_[d["da"], d["db"]], axis=1), axis=0)
        jobs = json.loads((root / "gate.json").read_text())["jobs"]
        for k, run in enumerate(RUNS):
            job, = [a for a in jobs if a["job"]["condition"] == "E"
                    and a["job"]["schedule"] == run and a["job"]["fold"] == fold]
            with np.load(directory / "grid" / (job["job"]["request_id"] + ".npz")) as z:
                assert str(z["sha"]) == job["model_sha256"]
                assert np.array_equal(cells, z["cells"]) and np.array_equal(native[pairs], z["pairs"])
                scores[:, :, k] = z["scores"]
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores[i, j], u["s"][:, :3], rtol=2e-5, atol=2e-4)
    return scores, j


def common_scores(g, j):
    """Two frozen scores for each line. Equal pair weights, including the query pair."""
    # The sign sum is affine in the midrank. Accumulate in integers to retain ties.
    rank = sum(np.sign(g - g[:, k:k + 1, :]).sum(axis=0, dtype=np.int64)
               for k in range(g.shape[1]))
    return g.mean(axis=0)[j], rank[j]


def rank_check(model, directory, archive):
    tables = []
    for fold in range(5):
        u = read_fold(archive, model, fold)
        g, j = grid(model, fold, u, directory)
        level, rank = common_scores(g, j)
        cols = np.column_stack((u["s"][:, :3], level, rank))
        tables.append((u["p"], u["o"], u["d"], u["y"], u["t"], cols))
    for gap in (None, 0):
        cs = [comparisons(t, gap) for t in tables]
        folds = np.stack([aggregate(center(c)) for c in cs])
        seed = SEED + MODELS.index(model)
        bounds = np.quantile(multipliers(cs, 5000, seed), [.025, .975], axis=0)
        for k, name in enumerate(("Full", "Line mean", "Line rank", "Full minus mean", "Full minus rank")):
            yield dict(model=model, outcome="Binary" if gap is None else "Continuous",
                       measure=name, contrasts=sum(len(c[0]) for c in cs),
                       estimate=folds[:, k].mean(), p025=bounds[0,k], p975=bounds[1,k],
                       **{f"fold_{f}": folds[f,k] for f in range(5)}, draws=5000, seed=seed)


def deletions(y, score, pred, drop):
    """Sort score blocks once, then recompute every denominator after each omission."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    _, index, n = np.unique(-score, return_inverse=True, return_counts=True)
    index = index.ravel()
    hits = np.bincount(index, y)
    tp, positive_pred = int(y @ pred), int(pred.sum())
    values = []
    for ids in drop:
        counts = n - np.bincount(index[ids], minlength=len(n))
        pos = hits - np.bincount(index[ids], y[ids], minlength=len(n))
        keep = pos > 0
        cumulative = np.cumsum(counts)[keep]
        success = np.cumsum(pos)[keep]
        p = success[-1]
        total = len(y) - len(ids)
        assert 0 < p < total
        ap = np.sum(pos[keep] * success / cumulative) / p
        incorrect = cumulative - success - .5 * (counts[keep] - pos[keep])
        auc = 1 - np.sum(pos[keep] * incorrect) / (p * (total - p))
        a = tp - y[ids] @ pred[ids]
        b = p + positive_pred - pred[ids].sum()
        f1 = a / b + (total - b + a) / (2 * total - b)
        values.append([f1, auc, ap])
    return np.array(values)


def metric_counts(y, score, pred):
    """Aggregate threshold counts and ranking numerators. One score block per exact tie."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    _, inv, sizes = np.unique(-score, return_inverse=True, return_counts=True)
    positives = np.bincount(inv.ravel(), weights=y).astype(np.int64)
    negatives = sizes - positives
    # Positives strictly above a negative contribute 2 units, equal scores 1.
    twice_wins = int(negatives @ (2 * np.cumsum(positives) - positives))
    precision_sum = float(positives @ (np.cumsum(positives) / np.cumsum(sizes)))
    tp = int(y @ pred)
    fp, fn = int(pred.sum()) - tp, int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, twice_wins=twice_wins,
                precision_sum=precision_sum)


def panel(model, archive, counts, omissions):
    folds, drugs = [], []
    for f in range(5):
        path = f"{model}_{f}.npz"
        with np.load(archive / path) as z, np.load(archive / "enrichment" / path) as e:
            folds.append([z[k] for k in ("y", "scores", "decisions", "origin", "scenario")])
            drugs.append(e["drugs"].T)
    y, scores, decisions, origin, scenario = [np.concatenate(a, axis=-1) for a in zip(*folds)]
    for s, label in enumerate(SCENARIOS):
        use = scenario == s
        for k in range(10):
            counts.append(dict(model=model, scenario=label, condition=ARMS[k//3],
                               schedule=RUNS[k%3] if k < 9 else "fixed",
                               **metric_counts(y[use], scores[k,use], decisions[k,use])))
    use = scenario == 0
    y, scores, decisions = y[use], scores[:,use], decisions[:,use]
    for label, groups in (("Origin", origin[None, use]), ("Compound", np.concatenate(drugs, axis=1))):
        assert groups.shape[1] == len(y)
        keys = np.unique(groups)
        drop = [np.array([], dtype=int)] + [np.flatnonzero((groups == k).any(0)) for k in keys]
        results = []
        arms = (0, 1, 2, 3, 4, 5, 9)
        for k in arms:
            a = deletions(y, scores[k], decisions[k], drop)
            np.testing.assert_allclose(a[0], metrics(y, scores[k], decisions[k]), rtol=0, atol=1e-12)
            results.append(a)
        results = np.stack(results)
        for control, base in (("RNA-free", results[3:6]), ("Pair frequency", results[6:])):
            delta = results[:3].mean(axis=0) - base.mean(axis=0)
            omitted = delta[1:]
            for l, metric in enumerate(("macro_f1", "roc_auc", "AP")):
                v = omitted[:, l]
                omissions.append(dict(model=model, omitted=label, comparator=control, metric=metric,
                                      groups=len(v), original=delta[0,l], minimum=v.min(),
                                      maximum=v.max(), positive=int((v>0).sum()), zero=int((v==0).sum())))
            # Check every exception against a direct recomputation on the subset.
            for idx in np.flatnonzero((omitted > 0).any(1)):
                keep = (groups != keys[idx]).all(0)
                direct = [metrics(y[keep], scores[k,keep], decisions[k,keep]) for k in arms]
                np.testing.assert_allclose(direct, results[:,idx+1], atol=1e-12, rtol=0)


def run(data, archive, output):
    output.mkdir(exist_ok=True, parents=True)
    lines = [r for m in ("CCSynergy", "MatchMaker") for r in rank_check(m, data, archive)]
    write(output / "line_preference.csv", lines)
    counts, omissions = [], []
    for model in MODELS:
        panel(model, archive, counts, omissions)
        print(model, "panel checks complete", flush=True)
    assert (len(lines), len(counts), len(omissions)) == (20, 400, 96)
    write(output / "metric_counts.csv", counts)
    write(output / "pooled_omissions.csv", omissions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "output"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
