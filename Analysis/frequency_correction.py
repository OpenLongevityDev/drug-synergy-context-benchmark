"""Binary-target sensitivity. Add a calibrated deviation to the training
frequency of synergy. Retain all three neural conditions and an unaltered anchor.
"""

from pathlib import Path
import numpy as np
import argparse
from anchored_predictions import pair_fit, load_neural, indices, snapshot
from pair_history import threshold
from within import REGRESSORS
from pooled import metrics
from reversals import MODELS, RUNS, write
from score_components import summarise, ARMS


def slope(offset, x, y, binary):
    denom = x @ x
    if not denom:
        return 0.0
    beta = float(max(0, x @ (y - offset) / denom))
    return min(1.0, beta) if binary else beta


def run(root, archive, out):
    out.mkdir(exist_ok=True, parents=True)
    stats = []
    detail = []
    for model in MODELS:
        path = snapshot(root, model)
        with np.load(path / "evaluation_data.npz") as z:
            d = dict(z)
        pair = indices(np.sort(np.c_[d["da"], d["db"]], axis=1))
        cell = d["ci"]
        t = d["target"].reshape(len(cell), -1)[:, 0].astype(float)
        binary = model not in REGRESSORS
        y = t.astype(bool) if binary else t > 10
        pooled = {s: [] for s in RUNS}
        for f in range(5):
            with np.load(path / f"splits/cold_{f}.npz") as z:
                fit, cal, held = [z[k] for k in ("fit", "cal", "unseen_cell_seen_drugs")]
            rows = np.r_[cal, held]
            n = len(cal)
            mu = pair_fit(pair, cell, t, fit)[0][rows]
            base = pair_fit(pair, cell, y, fit)[0][rows]
            with np.load(archive / f"{model}_{f}.npz") as z:
                m = z["scenario"] == 0
                np.testing.assert_array_equal(z["y"][m], y[held])
                np.testing.assert_allclose(z["scores"][9, m], base[n:], rtol=0, atol=1.0e-12)
                original = z["decisions"][9, m]
            for s in RUNS:
                scores, _ = load_neural(path, model, f, cal, held, s)
                obs = []
                decisions = []
                for name, score in zip(("Pair frequency",) + ARMS, [mu] + scores):
                    delta = score - mu
                    b = slope(base[:n], delta[:n], y[cal], binary)
                    raw = base + b * delta
                    pred = np.clip(raw, 0.0, 1.0)
                    cut = threshold(y[cal], pred[:n])
                    obs.append(pred[n:])
                    decisions.append(pred[n:] >= cut)
                    if name == "Pair frequency":
                        assert b == 0 and np.array_equal(decisions[-1], original)
                    detail.append(
                        dict(
                            model=model,
                            fold=f,
                            schedule=s,
                            arm=name,
                            beta=b,
                            cut=cut,
                            held=len(held),
                            clipped=int((raw[n:] != pred[n:]).sum()),
                        )
                    )
                pooled[s].append((y[held], np.array(obs).T, np.array(decisions).T))
        for s in RUNS:
            label, pred, dec = map(np.concatenate, zip(*pooled[s]))
            for k, name in enumerate(("Pair frequency",) + ARMS):
                rec = [
                    r
                    for r in detail
                    if r["model"] == model and r["schedule"] == s and r["arm"] == name
                ]
                f1, auc, ap = metrics(label.astype(int), pred[:, k], dec[:, k].astype(int))
                stats.append(
                    dict(
                        model=model,
                        arm=name,
                        schedule=s,
                        rows=len(label),
                        mean_beta=np.mean([r["beta"] for r in rec]),
                        zero_folds=sum(r["beta"] == 0 for r in rec),
                        clipped=sum(r["clipped"] for r in rec) / len(label),
                        brier=np.mean((pred[:, k] - label) ** 2),
                        macro_f1=f1,
                        roc_auc=auc,
                        AP=ap,
                    )
                )
    write(out / "frequency_folds.csv", detail)
    write(out / "frequency_schedule.csv", stats)
    write(out / "frequency.csv", summarise(stats, ("model", "arm", "rows"), list(stats[0])[4:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
