"""Reconcile Common scaffold membership, multiplicity and extreme observations.

All paths refer to original or privately consolidated tabular inputs.
"""

from pathlib import Path
import gzip, csv, json, argparse
import numpy as np
from scipy.sparse import csr_matrix
from reversals import write
from order_audit import tri


def splits(inputs, audits, identity, c2, c3, out):
    with gzip.open(inputs / "panel.tsv.gz", "rt") as f:
        rows = list(csv.reader(f, delimiter="\t"))[1:]
    scaff = json.loads((inputs / "chemical_groups.json").read_text())
    old = json.loads(audits.read_text())["20261031"]
    assignment = old["scaffold_allocation"]
    ids = json.loads(identity.read_text())
    n = len(rows)
    assert n == len({r[0] for r in rows}) == 199990
    pattern = inputs / "legacy/scaffold_20261031.npz"
    with np.load(inputs / "legacy/patient_fold_0.npz") as z:
        cell_train = set(z["train"])
    with np.load(pattern) as z:
        outer = set(z["train"])
        evaluated = set(np.concatenate([z[k] for k in z.files if k.startswith("eval_")]))
        assert not outer & evaluated
    with np.load(inputs / "prepared/DrugComb/scaffold_20261031.npz") as z:
        fit, cal, held = map(set, (z["fit"], z["cal"], z["held"]))
        patients = set(z["excluded_CAL_patient_rows"])
        chemicals = set(z["excluded_CAL_drug_bridge_rows"])
    assert fit | cal == outer and evaluated == held | patients | chemicals
    patient_cal = {rows[i][5] for i in cal}
    fit_groups = {scaff[d] for i in fit for d in rows[i][1:3]}
    cal_only = {scaff[d] for i in cal for d in rows[i][1:3]} - fit_groups
    assert patients == {i for i in evaluated if rows[i][5] in patient_cal}
    assert chemicals == {
        i for i in evaluated - patients if any(scaff[d] in cal_only for d in rows[i][1:3])
    }
    # Follow the same sample IDs through both earlier chemistry checks.
    with (c3 / "sample_ledger.tsv").open() as f:
        ledger = list(csv.DictReader(f, delimiter="\t"))
    assert [r["sample_id"] for r in ledger if r["c3_eligible"] == "True"] == [r[0] for r in rows]

    def roles(path):
        with np.load(path) as a:
            key = [k for k in a.files if k.startswith("eval_") or k == "train"]
            return {ledger[j]["sample_id"] for name in key for j in a[name]}

    scope2 = roles(c2 / "splits/scaffold_20261031/indices.npz")
    scope3 = roles(c3 / "splits/scaffold_20261031/indices.npz")
    assert scope3 == {rows[i][0] for i in outer | evaluated}
    with (c3 / "split_exclusions.tsv").open() as f:
        lost3 = {
            r["sample_id"]
            for r in csv.DictReader(f, delimiter="\t")
            if r["scenario"] == "scaffold_20261031"
        }
    # Recover original chemical exposure from the 204,149-row parent.
    import duckdb

    source = (
        duckdb.read_parquet(str(c2 / "fit_rows.parquet"))
        .project(
            "sample_id,drug_a_id,drug_b_id,drug_a_chemical_group,drug_b_chemical_group,patient_origin_group"
        )
        .fetchall()
    )
    assert len(source) == len(ledger) == 204149
    population = {}
    people = {}
    for (sample, da, db, a, b, patient), r in zip(source, ledger):
        assert sample == r["sample_id"]
        population[sample] = (str(da), str(db))
        assert scaff.setdefault(str(da), a) == a and scaff.setdefault(str(db), b) == b
        people[sample] = patient
    with np.load(c2 / "splits/patient_fold_0/indices.npz") as z:
        trained_patients = {source[i][-1] for i in z["train"]}
    assert cell_train == {i for i, r in enumerate(rows) if r[5] in trained_patients}
    assert set(assignment) >= set(scaff[d] for v in population.values() for d in v)
    original_train = {
        r["sample_id"]
        for r in ledger
        if people[r["sample_id"]] in trained_patients
        and not any(assignment[scaff[d]] for d in population[r["sample_id"]])
    }
    assert len(original_train) == old["train_rows"]
    known = {ids[d] for k in original_train for d in population[k]}
    seen_contexts = {people[r["sample_id"]] for r in ledger if r["sample_id"] in original_train}

    def bad_id(k):
        return any(not assignment[scaff[d]] and ids[d] not in known for d in population[k])

    dropped = {
        r["sample_id"]
        for r in ledger
        if bad_id(r["sample_id"]) or (people[r["sample_id"]] in trained_patients - seen_contexts)
    }
    assert len(dropped) == old["excluded_rows"]
    account = {
        "Fit": fit,
        "Calibration": cal,
        "Test": held,
        "Calibration patient": patients,
        "Calibration-only drug group": chemicals,
        "Earlier grid eligibility": set(),
        "Initial identity recheck": set(),
        "Final identity recheck": set(),
    }
    for i in set(range(n)) - outer - evaluated:
        k = rows[i][0]
        if k in lost3:
            assert k in scope2
            reason = "Final identity recheck"
        elif k in dropped:
            assert k not in scope2
            reason = "Earlier grid eligibility"
        else:
            assert k not in scope2
            reason = "Initial identity recheck"
        account[reason].add(i)
    assert sum(map(len, account.values())) == n and set.union(*account.values()) == set(range(n))
    per_row = [
        dict(
            reason=k,
            used=k in ("Fit", "Calibration", "Test"),
            rows=len(v),
            identity_ineligible=sum(bad_id(rows[i][0]) for i in v)
            if k == "Earlier grid eligibility"
            else "",
        )
        for k, v in account.items()
    ]
    print(per_row, flush=True)
    write(out / "scaffold_flow.csv", per_row)


def holm(table, out):
    with table.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 1260
    p = np.asarray([float(r["p_value_refined"]) for r in data])
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    np.testing.assert_allclose(
        adjusted, [float(r["p_holm_refined_1260"]) for r in data], atol=1.0e-12
    )
    pick = [
        {
            k: r[k]
            for k in (
                "challenge",
                "task",
                "slice",
                "condition",
                "metric",
                "patients",
                "mean_delta",
                "p_value_refined",
                "p_holm_refined_1260",
            )
        }
        for r, v in zip(data, adjusted)
        if v < 0.05
    ]
    assert len(pick) == 23 and all(r["challenge"] == "scaffold_20261031" for r in pick)
    write(out / "holm_screen.csv", pick)


def robust(folder, out):
    records = []
    for f in (0, 2):
        with np.load(folder / f"residual_{f}.npz") as z:
            fit, held, K = z["fit"], z["held"], z["similarity"]
        y0 = fit[:, 2]
        mid = np.median(y0)
        scale = 1.4826 * np.median(np.abs(y0 - mid))
        lo = mid - 10 * scale
        hi = mid + 10 * scale
        outside = lambda y: (y < lo) | (y > hi)
        pairs, ix, n = np.unique(fit[:, 0], return_inverse=True, return_counts=True)
        ix = ix.ravel()
        test = held[np.isin(held[:, 0], pairs)]
        target = test[:, 2]
        p = np.searchsorted(pairs, test[:, 0])
        assert (np.diff(p) >= 0).all()
        i, j = tri(p)
        mask = target[i] != target[j]
        i, j = i[mask], j[mask]
        w = 0.5 / np.bincount(p[i])[p[i]] / len(np.unique(p[i]))
        for mode, train in [("Original", y0), ("Bounded fitting outcomes", np.clip(y0, lo, hi))]:
            mu = np.bincount(ix, weights=train) / n
            resid = csr_matrix(
                ((train - mu[ix]) / n[ix], (ix, fit[:, 1].astype(int))), shape=(len(n), len(K))
            )
            g = (resid @ K)[p, test[:, 1].astype(int)]
            for method, correction in [("Mean", np.zeros(len(p))), ("Mean plus correction", g)]:
                err = mu[p] + correction - target
                concordance = 0.5 + w @ (
                    np.sign(target[i] - target[j]) * np.sign(correction[i] - correction[j])
                )
                records.append(
                    dict(
                        partition=f,
                        procedure=mode,
                        method=method,
                        low=lo,
                        high=hi,
                        fit_units=len(fit),
                        fit_extreme=int(outside(y0).sum()),
                        all_test=len(held),
                        all_test_extreme=int(outside(held[:, 2]).sum()),
                        scored=len(test),
                        scored_extreme=int(outside(target).sum()),
                        mae=np.abs(err).mean(),
                        median_ae=np.median(np.abs(err)),
                        rmse=np.sqrt((err**2).mean()),
                        max_fraction=np.max(err**2) / np.sum(err**2),
                        concordance=concordance,
                    )
                )
    write(out / "common_robust.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "audits", "identity", "c2", "c3", "table", "folder", "out"):
        p.add_argument(k, type=Path)
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    robust(opt.folder, opt.out)
    holm(opt.table, opt.out)
    splits(opt.inputs, opt.audits, opt.identity, opt.c2, opt.c3, opt.out)
