"""Reproduce the pooled scores for all settings and decompose ROC-AUC in the primary panel."""

from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
from reversals import MODELS, ARMS, RUNS, write
from evaluate import decompose

SCENARIOS = [
    "unseen_cell_seen_drugs",
    "unseen_drug_1_new_drugs",
    "unseen_drug_2_new_drugs",
    "unseen_both_1_new_drugs",
    "unseen_both_2_new_drugs",
]


def metrics(y, x, d):
    """F1, ROC area and non-interpolated AP. Aggregate score ties before accumulating."""
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    if not pos or not neg:
        return np.full(3, np.nan)
    tp = int((y * d).sum())
    fp = int(d.sum()) - tp
    f1 = tp / (tp + fp + pos) + (neg - fp) / (neg - fp + neg + pos - tp)
    order = np.argsort(-x, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(x[order]) != 0), n - 1]
    cum_pos = np.cumsum(y[order], dtype="i8")[ends]
    cum_neg = ends + 1 - cum_pos
    mass = np.diff(cum_pos, prepend=0)
    ap = np.sum(mass * cum_pos / (ends + 1)) / pos
    auc = 1 - np.sum(mass * (cum_neg - 0.5 * np.diff(cum_neg, prepend=0))) / (pos * neg)
    return np.array([f1, auc, ap])


def run(archive, out):
    pooled = []
    components = []
    schedules = []
    for model in MODELS:
        chunks = []
        for f in range(5):
            with np.load(archive / f"{model}_{f}.npz", allow_pickle=False) as z:
                chunks.append({k: z[k] for k in ("scenario", "y", "decisions", "scores", "pair")})
        records = {k: np.concatenate([block[k] for block in chunks], axis=-1) for k in chunks[0]}
        for scenario, label in enumerate(SCENARIOS):
            sel = records["scenario"] == scenario
            y = records["y"][sel]
            x = records["scores"][:, sel]
            decisions = records["decisions"][:, sel]
            assert x.shape == decisions.shape == (10, len(y)) and np.isfinite(x).all()
            assert set(np.unique(y)) == {0, 1} and np.isin(decisions, [0, 1]).all()
            if scenario == 0:
                by_pair = defaultdict(list)
                for j, p in enumerate(records["pair"][sel]):
                    by_pair[p].append(j)
            for i, arm in enumerate(ARMS):
                part = slice(3 * i, 3 * i + 3)
                results = np.array([metrics(y, v, d) for v, d in zip(x[part], decisions[part])])
                names = ("macro_f1", "roc_auc", "auprc")
                for schedule, r in zip(RUNS if i < 3 else ["fixed"], results, strict=True):
                    schedules.append(
                        dict(
                            model=model,
                            scenario=label,
                            condition=arm,
                            schedule=schedule,
                            **dict(zip(names, r)),
                        )
                    )
                avg = results.mean(0)
                pooled.append(
                    dict(model=model, scenario=label, condition=arm, **dict(zip(names, avg)))
                )
                if scenario == 0:
                    v = np.mean([decompose(y, s, by_pair.values()) for s in x[part]], axis=0)
                    np.testing.assert_allclose([v[0], v[4] + v[5]], avg[1], rtol=0, atol=1e-12)
                    keys = (
                        "pooled_auc",
                        "w",
                        "same_auc",
                        "between_auc",
                        "same_contribution",
                        "between_contribution",
                    )
                    components.append(dict(model=model, condition=arm, **dict(zip(keys, v))))
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [("pooled", pooled), ("schedules", schedules), ("auc", components)]:
        write(out / (name + ".csv"), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)
