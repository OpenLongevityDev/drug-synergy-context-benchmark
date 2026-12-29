"""Reanalyse the separately fitted MultiSyn cell-only holdouts. One schedule."""

import argparse, csv, json
from anchored_predictions import cutoff
from pathlib import Path
import numpy as np
from order_audit import unit_table, dyads, evaluate_panel
from reversals import write
from within import comparisons
from pooled import metrics


def run(root, out, forward=None):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(root / "prepared/dataset.npz") as z:
        a, b, c = z["inputs"].T
        y = z["target"].ravel().astype(int)
        origins = z["groups"]
        assert np.array_equal(origins, z["patient_ids"][c])
        assert all(str(v) for v in origins) and set(y) == {0, 1}
        o = np.unique(origins, return_inverse=True)[1].ravel()
    drug = np.sort(np.c_[a, b], axis=1)
    pair = np.unique(drug, axis=0, return_inverse=True)[1].ravel()
    results = root / "fits/schedule_20261207"
    names = sorted(
        path.name for path in (results / "cell_0").iterdir() if (path / "predictions.npz").is_file()
    )
    arms = [k for k in names if k != "RNA-free" and not k.endswith("__permuted")]
    assert len(arms) == 15 and set(names) == set(
        arms + ["RNA-free"] + [k + "__permuted" for k in arms]
    )
    with (root / "analysis/pooled.csv").open() as f:
        ref = {r["condition"]: r for r in csv.DictReader(f)}
    registry = {
        (j["fold"], j["condition"]): j["id"]
        for j in json.loads((root / "prepared/jobs.json").read_text())
    }
    audits = []
    panels = []
    all_s = []
    all_d = []
    all_r = []
    folds = []
    within = []
    for f in range(5):
        with np.load(root / f"prepared/splits/cell_{f}.npz") as z:
            r = z["held"]
            cal = z["cal"]
            assert not np.intersect1d(o[r], o[np.r_[z["fit"], z["cal"]]]).size
        scores = []
        decisions = []
        for name in names:
            with np.load(results / f"cell_{f}" / name / "predictions.npz") as z:
                assert np.array_equal(z["rows"], r) and np.array_equal(z["target"].ravel(), y[r])
                assert np.array_equal(z["cells"], c[r]) and np.array_equal(z["groups"], origins[r])
                scores.append(z["score"].ravel().astype(float))
                decisions.append(z["decision"].ravel().astype(int))
            with np.load(results / f"cell_{f}" / name / "calibration.npz") as z:
                assert np.array_equal(cal, z["rows"])
                threshold, _ = cutoff("MultiSyn", y[cal].astype(bool), z["score"].astype(float))
                assert np.array_equal(scores[-1] > threshold, decisions[-1])
            if forward:
                receipt = json.loads((results / f"cell_{f}" / name / "receipt.json").read_text())
                with np.load(forward / (str(registry[f, name]) + ".npz")) as z:
                    assert int(z["fold"]) == f and str(z["condition"]) == name
                    assert str(z["sha"]) == receipt["files_sha256"]["model.pt"]
                    assert np.array_equal(z["rows"], np.r_[cal, r]) and int(z["ncal"]) == len(cal)
                    avg = 0.5 * (z["forward"].astype(float) + z["reverse"].astype(float))
                    scores[-1] = avg[len(cal) :]
                    threshold, _ = cutoff("MultiSyn", y[cal].astype(bool), avg[: len(cal)])
                    decisions[-1] = (scores[-1] > threshold).astype(int)
                    audits.append(
                        dict(
                            fold=f,
                            condition=name,
                            threshold=threshold,
                            max_cal=float(z["max_cal"]),
                            max_direct=float(z["max_direct"]),
                        )
                    )
        s = np.column_stack(scores)
        assert np.isfinite(s).all()
        all_s.append(s)
        all_d.append(np.column_stack(decisions))
        all_r.append(r)
        u = unit_table(pair[r], c[r], o[r], y[r], s, drug[r], a[r] > b[r])
        panels.append(u)
        group, *_, wins = comparisons((u["p"], u["o"], u["d"], u["y"], u["t"], u["s"]))
        w = (1.0 / np.bincount(group)[group]) @ wins / len(np.unique(group))
        within.append(w)
        for j, name in enumerate(names):
            folds.append(
                dict(
                    fold=f,
                    condition=name,
                    records=len(r),
                    eligible_pairs=len(np.unique(group)),
                    contrasts=len(group),
                    concordance=w[j],
                )
            )
    ix = np.concatenate(all_r)
    np.testing.assert_array_equal(np.sort(ix), np.arange(len(y)))
    s = np.concatenate(all_s)
    d = np.concatenate(all_d)
    w = np.mean(within, axis=0)
    z, _ = evaluate_panel([dyads(u) for u in panels])
    check, _ = evaluate_panel([dyads(u, "Order matched") for u in panels], 1.0e-6)
    rows = []
    for j, k in enumerate(names):
        auc = metrics(y[ix], s[:, j], d[:, j])
        if not forward:
            np.testing.assert_allclose(
                auc,
                [float(ref[k][m]) for m in ["macro_f1", "roc_auc", "synergy_ap"]],
                rtol=0,
                atol=2.0e-8,
            )
        rows.append(
            dict(
                condition=k,
                n=len(ix),
                macro_f1=auc[0],
                roc_auc=auc[1],
                AP=auc[2],
                within=w[j],
                **{
                    a: z[a][j]
                    for a in (
                        "recovery",
                        "expectation",
                        "excess",
                        "false_rate",
                        "precision",
                        "tie_rate",
                        "stable",
                        "changed",
                    )
                },
                order_tol_recovery=check["recovery"][j],
                order_tol_excess=check["excess"][j],
            )
        )
    diffs = []
    for k in arms:
        j = names.index(k)
        r = names.index(k + "__permuted")
        free = names.index("RNA-free")
        diff = dict(features=k)
        for key in ["within", "recovery", "excess", "order_tol_excess"]:
            diff[key] = rows[j][key]
            diff[key + "_minus_free"] = rows[j][key] - rows[free][key]
            diff[key + "_minus_reassigned"] = rows[j][key] - rows[r][key]
        diffs.append(diff)
    for k, records in [
        ("modality_folds", folds),
        ("modality_scores", rows),
        ("modality_changes", diffs),
    ]:
        write(out / (k + ("_symmetric" if forward else "") + ".csv"), records)
    if forward:
        write(out / "modality_audit.csv", audits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--forward", type=Path)
    a = p.parse_args()
    run(a.snapshot, a.out, a.forward)
