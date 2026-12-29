"""Recalculate the study summaries that can be checked from Additional file 2 alone.

The input contains aggregate counts and fold or schedule results. It cannot certify
the observations, assignment maps, trained networks or the resampling draws.
Run with: python Analysis/audit_workbook.py "Additional file 2.xlsx"
"""

import argparse
from collections import defaultdict
from math import isclose, isfinite
from statistics import mean

from openpyxl import load_workbook


METRICS = ("macro_f1", "roc_auc", "auprc")
PRIMARY = "unseen_cell_seen_drugs"
NAMES = {"E": "E", "RNA-free": "free", "Permuted E": "reassigned", "Pair-CAL": "history"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, context):
    require(isclose(a, b, abs_tol=4e-12, rel_tol=2e-12), f"{context}: {a!r} vs {b!r}")


def pooled_metrics(row):
    tp, fp, fn, tn = (row[k] for k in ("tp", "fp", "fn", "tn"))
    require(all(int(v) == v and v >= 0 for v in (tp, fp, fn, tn)), "Invalid confusion counts")
    p, n = tp + fn, tn + fp
    require(p > 0 and n > 0, "Both classes are required")
    f = tp / (2*tp + fp + fn) + tn / (2*tn + fp + fn)
    w, q = row["twice_wins"], row["precision_sum"]
    require(int(w) == w and 0 <= w <= 2*p*n and isfinite(q) and 0 <= q <= p, "Invalid rank totals")
    return f, w / (2*p*n), q / p


def check(path):
    book = load_workbook(path, read_only=True, data_only=True)
    def rows(name):
        data = iter(book[name].values)
        fields = next(data)
        require(len(fields) == len(set(fields)), name)
        return [dict(zip(fields, r, strict=True)) for r in data]

    def by(name, *fields):
        data = rows(name)
        ix = {tuple(r[k] for k in fields): r for r in data}
        require(len(ix) == len(data), f"Duplicate keys in {name}")
        return ix

    try:
        index = by("Contents", "Worksheet")
        require(set(book.sheetnames) == {"Contents", *(a[0] for a in index)}, "Contents index")
        for (name,), r in index.items():
            require(book[name].max_row == 1 + r["Data rows"], name)
        original = by("All models", "model", "slice", "condition")
        pooled = by("Pooled replay", "model", "scenario", "condition")
        totals = by("Metric counts", "model", "scenario", "condition", "schedule")
        grouped = defaultdict(list)
        for (m, scene, arm, run), r in totals.items():
            key = m, scene, arm
            ref = original[key]
            require(r["tp"] + r["fn"] == ref["positive"] and r["tn"] + r["fp"] == ref["negative"], key)
            require(run in (("fixed",) if arm == "Pair-CAL" else (20261123, 20361123, 20461123)), key)
            grouped[key].append(pooled_metrics(r))
        require(len(totals) == 400 and len(pooled) == 160 and set(grouped) == set(pooled), "Missing metric blocks")
        for key, block in grouped.items():
            require(len(block) == (1 if key[-1] == "Pair-CAL" else 3), key)
            for k, values in zip(METRICS, zip(*block), strict=True):
                for ref in (pooled[key], original[key]):
                    same(mean(values), ref[k], (key, k))
        print("400 metric blocks -> 160 pooled summaries across five evaluation settings.")
        within = by("Within pairs", "model")
        for r in rows("AUC components"):
            m = r["model"]
            a = within[m,]
            w = a["same_pair_pn"] / (a["positive"] * (a["n"] - a["positive"]))
            same(w, r["w"], m)
            auc = w * r["same_auc"] + (1-w) * r["between_auc"]
            same(auc, pooled[m, PRIMARY, r["condition"]]["roc_auc"], m)
        for table, field, target, keycols, n_fields in (
            ("Within folds", "exact", "Within pairs", ("model",), ()),
            ("Continuous folds", "E", "Continuous ranking", ("model", "gap"), ("free", "reassigned")),
            ("Reversals by fold", "correct", "Reversals", ("model", "condition", "tolerance"),
             ("random_assignment", "predicted_switch", "unchanged", "tie", "opposite")),
        ):
            ref = by(target, *keycols)
            raw = rows(table)
            for key, r in ref.items():
                group = [s for s in raw if key == tuple(s[k] for k in keycols)]
                if table == "Within folds":
                    for cond, name in NAMES.items():
                        group_c = [s for s in group if s["condition"] == cond]
                        require(len(group_c) == (5 if name == "history" else 15), key)
                        same(mean(s[field] for s in group_c), r[name], (table, key, cond))
                else:
                    require({s["fold"] for s in group} == set(range(5)), key)
                    for k in (field,) + n_fields:
                        same(mean(s[k] for s in group), r[k], (table, key, k))
        print("Pair weights, ROC-AUC decomposition, fold concordance and reversal summaries verified.")
        rev = by("Reversals", "model", "condition", "tolerance")
        for r in rows("Excess contrasts"):
            if r["restriction"] == "All" and not r["tolerance"]:
                matched, assigned = [rev[r["model"], a, 0] for a in ("E", "Permuted E")]
                expected = sum(sign * (u["correct"]-u["random_assignment"])
                               for sign, u in ((1, matched), (-1, assigned)))
                same(expected, r["adjusted_advantage"], r["model"])
        continuous = by("Continuous ranking", "model", "gap")
        controls = by("Line preference", "model", "outcome", "measure")
        require(len(controls) == 20, "Line preference")
        for key, r in controls.items():
            m, endpoint, arm = key
            same(r["estimate"], mean(r[f"fold_{k}"] for k in range(5)), key)
            if arm == "Full":
                ref = within[m,] if endpoint == "Binary" else continuous[m, 0]
                same(r["estimate"], ref["E"], key)
            elif arm.startswith("Full minus "):
                other = controls[m, endpoint, "Line " + arm.split()[-1]]
                full = controls[m, endpoint, "Full"]
                for k in ("estimate", *(f"fold_{i}" for i in range(5))):
                    same(r[k], full[k] - other[k], (key, k))
        leave = by("Pooled omissions", "model", "omitted", "comparator", "metric")
        require(len(leave) == 96, "Pooled omissions")
        for (m, _, comparator, metric), row in leave.items():
            k = "auprc" if metric == "AP" else metric
            ref = "RNA-free" if comparator == "RNA-free" else "Pair-CAL"
            same(row["original"], pooled[m, PRIMARY, "E"][k] - pooled[m, PRIMARY, ref][k], m)
            require(0 <= row["positive"] + row["zero"] <= row["groups"], m)
            require(row["minimum"] <= row["maximum"] and
                    (row["positive"] > 0) == (row["maximum"] > 0), m)
        strata = by("MatchMaker strata", "subset")
        for k in ("comparisons", "original_weight", "contribution"):
            same(sum(strata[g,][k] for g in ("Both <=10", "Cross 10", "Both >10")), strata["All",][k], k)
        same(strata["All",]["contribution"], continuous["MatchMaker", 0]["E_minus_reassigned"], "Strata")
        print("Excess recovery, common line rankings, omission references and MatchMaker strata verified.")
        for tab, keys in (("Pair corrections", ("model",)), ("Correction schedules", ("model", "schedule"))):
            items = by(tab, *keys, "method")
            combos = {k[:-1] for k in items}
            require(len(combos) == (8 if len(keys) == 1 else 24), tab)
            for arm in ("E", "Reassigned", "RNA-free"):
                wins = sum(all(items[(*key, "Pair to " + arm)][f] > items[(*key, arm)][f]
                               for f in ("macro_f1", "roc_auc", "AP")) for key in combos)
                print(f"{tab}, {arm}: all three improved in {wins}/{len(combos)}.")
        print("Aggregate checks complete. Individual inputs, model fits and interval draws were not re-created.")
    finally:
        book.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workbook")
    check(cli.parse_args().workbook)
