"""Compare the numerical replay to the supplementary workbook, before rounding."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def equal(left, right, context):
    if (left is None or left == "") and (right is None or right == ""):
        return
    if str(left) == str(right):
        return
    try:
        if math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=3e-12):
            return
    except (ValueError, TypeError):
        pass
    raise ValueError(f"{context}: {left!r} differs from {right!r}")


def check(workbook, outputs, secondary=False):
    book = load_workbook(workbook, data_only=True, read_only=True)

    def sheet(name):
        rows = iter(book[name].values)
        fields = next(rows)
        return [dict(zip(fields, r, strict=True)) for r in rows if any(r)]

    def table(name):
        with (outputs / (name + ".csv")).open(newline="", encoding="utf-8-sig") as src:
            return list(csv.DictReader(src))

    def verify_table(name, filename):
        rows = table(filename)
        for i, (reference, row) in enumerate(zip(sheet(name), rows, strict=True), 2):
            if reference.keys() != row.keys():
                raise ValueError(f"Different columns in {name}")
            for k, value in row.items():
                equal(reference[k], value, f"{name}, row {i}, {k}")
        print(f"{name}: {len(rows)} rows")

    try:
        files = {
            "Pooled replay": "pooled",
            "AUC components": "auc",
            "Reversals": "switch_results",
            "Reversals by fold": "switch_folds",
            "Reversals by order": "order_results",
            "Order by fold": "order_folds",
            "Ranking checks": "variation",
            "Reversal checks": "robustness",
            "Reversal deletions": "deletions",
            "Shuffle coverage": "permutation_support",
            "Score shuffle": "fixed_score_reassignment",
        }
        if secondary:
            files.update(
                {
                    "Residual pilot": "residual_pilot",
                    "Residual influence": "residual_influence",
                    "Residual shuffles": "residual_reassignments",
                }
            )
            ext = {r["Field"]: r["Value"] for r in sheet("External uncertainty")}
            transfer = json.loads((outputs / "organoid_results.json").read_text())
            if set(transfer) != set(ext) - {
                "labels",
                "arms",
                "N",
                "donors",
                "completed",
                "endpoint",
            }:
                raise ValueError("Check the fields for organoid transfer.")
            for key, y in transfer.items():
                x = ext[key]
                if isinstance(x, str):
                    x = json.loads(x)
                np.testing.assert_allclose(x, y, rtol=0, atol=3e-12, err_msg=key)
            print(f"External uncertainty: {len(transfer)} summary fields")
        for sheet_name, file_name in files.items():
            verify_table(sheet_name, file_name)

        means = {(r["model"], r["slice"], r["condition"]): r for r in sheet("All models")}
        metrics = ("macro_f1", "roc_auc", "auprc")
        for r in table("pooled"):
            key = r["model"], r["scenario"], r["condition"]
            for m in metrics:
                equal(r[m], means[key][m], (key, m))
        schedules = {
            (r["model"], r["scenario"], r["condition"], r["schedule"]): r
            for r in table("schedules")
        }
        count = 0
        for r in sheet("Schedules"):
            if r["method"] != "pooled":
                continue
            key = r["model"], r["scenario"]
            run, ref = str(r["schedule"]), r["comparator"]
            control = schedules[*key, ref, "fixed" if ref == "Pair-CAL" else run]
            for m in metrics:
                delta = float(schedules[*key, "E", run][m]) - float(control[m])
                equal(delta, r["E_minus_" + m], (key, run, ref, m))
                count += 1
        print(f"Pooled schedule differences: {count}")

        coverage = {r["model"]: r for r in sheet("Pair coverage")}
        within = {r["model"]: r for r in sheet("Within pairs")}
        primary = table("table2")
        if len(primary) != len(within) or {r["model"] for r in primary} != within.keys():
            raise ValueError("Missing or repeated variant in Table 2.")
        for row in primary:
            model = row["model"]
            for field, value in row.items():
                equal(value, (coverage[model] | within[model])[field], (model, field))
        print(f"Table 2: {len(primary)} variants")

        records = table("intervals")
        for name, binary in (("Paired intervals", True), ("Continuous intervals", False)):
            estimates = {
                (r["model"], str(r.get("gap", "binary")), r["measure"]): r for r in sheet(name)
            }
            actual = [r for r in records if (r["gap"] == "binary") == binary]
            for row in actual:
                key = row["model"], row["gap"], row["measure"]
                entry = estimates.pop(key)
                for field in ("estimate", "p025", "p975", "draws", "seed"):
                    equal(row[field], entry[field], (key, field))
                if not binary:
                    for field in ("comparisons", "pair_folds"):
                        equal(row[field], entry[field], (key, field))
            if estimates:
                raise ValueError(f"Missing interval estimates for {name}.")
            print(f"{name}: {len(actual)} estimates")
    finally:
        book.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("outputs", type=Path)
    ap.add_argument(
        "--secondary", action="store_true", help="Also check the residual and organoid analyses"
    )
    args = ap.parse_args()
    check(args.workbook, args.outputs, args.secondary)
