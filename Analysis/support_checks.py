"""Reconcile supporting tables with their original data or the frozen replays.

Inputs under support/ contain the aggregate Common and inventory replays and fixed
outputs for the independent technical and donor checks. See README for scope.
"""

from pathlib import Path
import sys, csv, gzip, json
from collections import defaultdict
import numpy as np
from openpyxl import load_workbook
from scipy.stats import binom
from pooled import metrics
from reversals import write
from verify import equal
from anchored_predictions import pair_fit, cutoff
from organoid_stats import read_panel, sets


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def inventory(d, compare):
    for sheet, name in [
        ("Census", "summary"),
        ("By study", "per_study"),
        ("ZIP sensitivity", "census"),
        ("ZIP repeats", "studies"),
    ]:
        compare(sheet, rows(d / (name + ".csv")))
    obj = json.loads((d / "inventory.json").read_text())
    flow = []
    for category in (
        "blocks",
        "reasons",
        "reviewed_registry",
        "annotated_blocks_by_study",
        "mixed",
        "annotated",
    ):
        for key, v in obj[category].items():
            if isinstance(v, dict):
                for sub, n in v.items():
                    flow.append(dict(item=sub, stage=category + "_" + key, count=n))
            else:
                flow.append(dict(item=key, stage=category, count=v))
    for k in ("annotated_included_blocks", "included_contexts"):
        flow.append(dict(item=k, stage="annotated", count=obj[k]))
    compare("Inventory flow", flow, ("item", "stage"))


def common(root, compare):
    compare(
        "Common",
        [r for r in rows(root / "support/metrics.csv") if r["study"] == "ALL"],
        ("task", "slice", "condition", "challenge"),
    )
    diff = rows(root / "common/holm.csv")
    compare("Common vs E", diff, ("challenge", "task", "slice", "condition", "metric"))
    results = []
    for metric in ("macro_f1", "roc_auc", "auprc"):
        sel = {
            (r["challenge"], r["condition"]): r
            for r in diff
            if r["task"] == "multiclass"
            and r["slice"] == "unseen_cell_all_drugs"
            and r["metric"] == metric
        }
        a, b = "patient_fold_0", "patient_fold_2"
        assert all(sel[f, "P"]["patients"] == sel[f, "RNA-free"]["patients"] for f in (a, b))
        results.append(
            dict(
                metric=metric,
                groups_0=sel[a, "P"]["patients"],
                groups_2=sel[b, "P"]["patients"],
                **{
                    k: np.mean(
                        [float(sel[f, "P"][k]) - float(sel[f, "RNA-free"][k]) for f in (a, b)]
                    )
                    for k in ("pooled_delta", "mean_delta")
                },
            )
        )
    compare("Common weighting", results, ("metric",))


def scaffolds(root):
    """Report each occupied study × setting cell from the actual Common 186 split."""
    d = root / "scaffold/inputs"
    with gzip.open(d / "panel.tsv.gz", "rt") as f:
        panel = list(csv.reader(f, delimiter="\t"))[1:]
    scaffold = json.loads((d / "chemical_groups.json").read_text())
    identity = json.loads((root / "scaffold/identity.json").read_text())

    def drugs(idx):
        return {d for i in idx for d in panel[i][1:3]}

    def groups(seq):
        return {scaffold[k] for k in seq}

    output = []
    sizes = {}
    for r in rows(root / "support/metrics.csv"):
        if r["challenge"] == "scaffold_20261031" and r["study"] != "ALL":
            key = r["study"], r["slice"]
            assert sizes.setdefault(key, int(r["rows"])) == int(r["rows"])
    with np.load(d / "prepared/DrugComb/scaffold_20261031.npz") as z:
        fit = drugs(z["fit"])
        cal = drugs(z["cal"])
        fit_ids = {identity[d] for d in fit}
        fit_groups = groups(fit)
        cal_groups = groups(cal)
        fit_origins = {panel[i][5] for i in z["fit"]}
        cal_origins = {panel[i][5] for i in z["cal"]}
        used = set()
        for label in z.files:
            if not label.startswith("unseen_"):
                continue
            expected = 0 if label == "unseen_cell_seen_drugs" else int(label.split("_")[-3])
            assert not used.intersection(z[label])
            used.update(z[label])
            for study in sorted({panel[i][4] for i in z[label]}):
                idx = [i for i in z[label] if panel[i][4] == study]
                assert len(idx) == sizes.pop((study, label))
                ids = drugs(idx)
                novel = {k for k in ids if scaffold[k] not in fit_groups}
                assert not groups(novel) & cal_groups
                for i in idx:
                    pair = panel[i][1:3]
                    assert sum(k in novel for k in pair) == expected
                    assert sum(identity[k] not in fit_ids for k in pair) == expected
                    assert panel[i][5] not in cal_origins
                    assert (panel[i][5] in fit_origins) == label.startswith("unseen_drug")
                aliases = sum(
                    any(k not in fit and k not in novel for k in panel[i][1:3]) for i in idx
                )
                output.append(
                    dict(
                        study=study,
                        slice=label,
                        rows=len(idx),
                        cells=len({panel[i][3] for i in idx}),
                        patient_groups=len({panel[i][5] for i in idx}),
                        unordered_drug_pairs=len({tuple(sorted(panel[i][1:3])) for i in idx}),
                        unique_drug_ids=len(ids),
                        ids_in_new_groups=len(novel),
                        novel_scaffold_groups=len(groups(novel)),
                        novel_components_per_pair=expected,
                        rows_with_unseen_id_of_known_structure=aliases,
                        novel_groups_also_in_calibration=len(groups(novel) & cal_groups),
                    )
                )
        assert used == set(z["held"]) and sum(r["rows"] for r in output) == 86459 and not sizes
    return output


def common_random(root):
    result = []
    for r in rows(root / "support/metrics.csv"):
        if r["study"] != "ALL" or r["condition"] != "E":
            continue
        counts = json.loads(r["class_counts"])
        assert sum(counts) == int(r["rows"]) and len(counts) == (
            3 if r["task"] == "multiclass" else 2
        )
        f, roc, ap = random_metrics(counts)
        result.append(
            dict(
                scope="Common186",
                model="Common186",
                challenge=r["challenge"],
                slice=r["slice"],
                task=r["task"],
                n=sum(counts),
                class_counts=r["class_counts"],
                macro_f1=f,
                roc_auc=roc,
                auprc=ap,
            )
        )
    assert len(result) == 14
    return result


def refresh(root, out):
    write(out / "scaffold_by_study.csv", scaffolds(root))
    write(out / "common_random.csv", common_random(root))


def random_metrics(counts):
    assert min(counts) > 0
    n = sum(counts)
    m = np.arange(n + 1)
    pmf = binom.pmf(m, n, 1 / len(counts))
    f = np.mean([pmf @ (2 * (k / n) * m / (k + m)) for k in counts])
    h = np.sum(1 / np.arange(2, n + 1))
    ap = np.mean(
        [k / n + (n - k) / (n * (n - 1)) * h for k in (counts if len(counts) > 2 else counts[-1:])]
    )
    return f, 0.5, ap


def pilot_metrics(y, s, d):
    f, roc, ap = metrics(y, s, d)
    fn = metrics(y, s, s > 0.5)[0]
    pos = 2 * (y @ (s > 0.5)) / (y.sum() + (s > 0.5).sum())
    order = np.argsort(-s, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s) - 1]
    tp = np.cumsum(y[order])[ends]
    trap = np.trapezoid(np.r_[1, tp / (ends + 1)], np.r_[0, tp / y.sum()])
    return dict(
        macro_f1=f,
        macro_f1_native=fn,
        positive_f1_native=pos,
        pr_auc_trapezoid=trap,
        roc_auc=roc,
        synergy_ap=ap,
    )


def pilot(d, compare):
    prep = d / "prepared"
    jobs = json.loads((prep / "jobs.json").read_text())
    with np.load(prep / "dataset.npz") as z:
        pair = np.unique(np.sort(z["inputs"][:, :2], axis=1), axis=0, return_inverse=True)[
            1
        ].ravel()
        cell = z["inputs"][:, 2]
        y = z["target"].ravel().astype(int)
    chunks = defaultdict(list)
    records = []
    for plan in jobs:
        path = d / "fits/schedule_20261207" / ("cell_" + str(plan["fold"])) / plan["condition"]
        # Resources were reassigned after dispatch. The receipt contains the executed device.
        j = json.loads((path / "receipt.json").read_text())["job"]
        assert set(j) == set(plan) and all(j[k] == plan[k] for k in plan if k != "device")
        with np.load(path / "predictions.npz") as z:
            score = z["score"].ravel().astype(float)
            rows_ = z["rows"].ravel()
            choice = z["decision"].ravel().astype(int)
            assert np.array_equal(y[rows_], z["target"].ravel())
        chunks[j["condition"]].append((rows_, score, choice))
        records.append(dict(j, **pilot_metrics(y[rows_], score, choice)))
    for f in range(5):
        with np.load(prep / f"splits/cell_{f}.npz") as z:
            fit, cal, held = [z[k] for k in ["fit", "cal", "held"]]
        mu = pair_fit(pair, cell, y, fit)[0]
        u, g = np.unique(np.c_[pair[fit], cell[fit]], axis=0, return_inverse=True)
        prior = (np.bincount(g.ravel(), weights=y[fit]) / np.bincount(g.ravel())).mean()
        for name, val in [("Pair-frequency", mu), ("Global-frequency", np.full(len(y), prior))]:
            t, _ = cutoff("MultiSyn", y[cal].astype(bool), val[cal])
            decision = (val[held] > t).astype(int)
            records.append(
                dict(
                    condition=name,
                    fold=f,
                    schedule=20261207,
                    id=None,
                    device=None,
                    seed=None,
                    **pilot_metrics(y[held], val[held], decision),
                )
            )
            chunks[name].append((held, val[held], decision))
    compare("MultiSyn folds", records, ("condition", "fold"))
    total = []
    for name, p in chunks.items():
        ix, s, d = [np.concatenate(col) for col in zip(*p)]
        assert np.array_equal(np.sort(ix), np.arange(len(y)))
        total.append(
            dict(condition=name, schedule=20261207, rows=len(y), **pilot_metrics(y[ix], s, d))
        )
    f1, roc, ap = random_metrics(np.bincount(y))
    total.append(
        dict(
            condition="Random-expected",
            schedule=20261207,
            rows=len(y),
            macro_f1=f1,
            roc_auc=roc,
            synergy_ap=ap,
            macro_f1_native=f1,
            positive_f1_native=None,
            pr_auc_trapezoid=None,
        )
    )
    compare("MultiSyn features", total, ("condition",))


def donor(root, compare):
    y, s = read_panel(root / "organoid.csv")
    partners = ["BI-2865", "MRTX1133", "Sotorasib"]
    arms = ["E", "RNA-free", "E__permuted"]
    estimates = []
    for m, (i, j) in enumerate(sets(y)):
        r = dict(pair=partners[m] + " + afatinib", n=np.isfinite(y[m]).sum(), comparisons=len(i))
        for k, arm in enumerate(arms):
            delta = s[k, m, i] - s[k, m, j]
            r[arm + "_correct"] = int((delta > 0).sum())
            r[arm + "_ties"] = int((delta == 0).sum())
            r[arm] = (r[arm + "_correct"] + 0.5 * r[arm + "_ties"]) / len(i)
        estimates.append(r)
    compare("Organoids", estimates, ("pair",))
    result = []
    i, j = np.triu_indices(y.shape[1], 1)
    gap = y[1:, i] - y[1:, j]
    observed = np.sign(gap)
    with np.load(root / "support/alias.npz") as z:
        np.testing.assert_equal(y, z["observed"])
        alias = z["score"]
    for name, q in [("locked", s), ("alias_sensitivity", alias)]:
        for k, arm in enumerate(arms):
            mean = np.mean(
                [
                    np.mean(0.5 + 0.5 * np.sign(q[k, m, u] - q[k, m, v]))
                    for m, (u, v) in enumerate(sets(y))
                ]
            )
            est = np.sign(q[k, 1:, i].T - q[k, 1:, j].T)
            assert est.shape == gap.shape
            for limit in [0, 0.05, 0.1]:
                keep = np.all(abs(gap) > limit, axis=0)
                for flip in [True, False]:
                    used = keep & ((observed[0] != observed[1]) == flip)
                    result.append(
                        dict(
                            mapping=name,
                            arm=arm,
                            mean_concordance=mean,
                            gap_above=limit,
                            observed_reversal=int(flip),
                            comparisons=used.sum(),
                            predicted_reversal=(used & (est.prod(0) < 0)).sum(),
                            either_tie=(used & (est == 0).any(0)).sum(),
                            both_correct=(used & (est == observed).all(0)).sum(),
                        )
                    )
    compare("Organoid ordering", result, ("mapping", "arm", "observed_reversal", "gap_above"))


def batch(source, compare):
    # Rebuild each span and dependence flag from the original ten scored settings.
    grouped = defaultdict(list)
    for r in json.loads(source.read_text()):
        condition = r["job"]["condition"]
        points = defaultdict(list)
        for t in r["points"]:
            points[t["anchor"], t["policy"]].append(t)
        stats = defaultdict(list)
        assert len(points) == len(r["per_anchor"]) == 32
        for a in r["per_anchor"]:
            group = points[a["anchor"], a["policy"]]
            assert len(group) == a["cases"] == 10
            prob = np.array([t["probability"] for t in group])
            x = dict(
                probability_span=np.ptp(prob),
                drug_embedding_Linf=max(t["drug_embedding_Linf"] for t in group),
                cell_embedding_Linf=max(t["cell_embedding_Linf"] for t in group),
                CAL_cutoff_any_decision_change=len(np.unique(prob > r["CAL_only_cutoff"])) > 1,
            )
            for k, v in x.items():
                equal(v, a[k], k)
            x["batch_dependency_detected"] = bool(
                x["probability_span"] > 1e-6
                or max(x["drug_embedding_Linf"], x["cell_embedding_Linf"]) > 1e-5
            )
            assert x["batch_dependency_detected"] == a["batch_dependency_detected"]
            stats[a["policy"]].append(x)
        for policy, anchors in stats.items():
            assert len(anchors) == 8
            span = [q["probability_span"] for q in anchors]
            grouped[condition, policy].append(
                dict(
                    mean_probability_span=np.mean(span),
                    max_probability_span=max(span),
                    fraction_anchors_CAL_cutoff_decision_change=np.mean(
                        [q["CAL_cutoff_any_decision_change"] for q in anchors]
                    ),
                    fraction_anchors_batch_dependent=np.mean(
                        [q["batch_dependency_detected"] for q in anchors]
                    ),
                    max_drug_embedding_Linf=max(q["drug_embedding_Linf"] for q in anchors),
                    max_cell_embedding_Linf=max(q["cell_embedding_Linf"] for q in anchors),
                )
            )
    result = []
    for (arm, policy), group in grouped.items():
        assert len(group) == 5
        result.append(
            dict(
                condition=arm,
                policy=policy,
                states=len(group),
                anchors=len(group) * 8,
                **{
                    k: (np.max if k.startswith("max_") else np.mean)([q[k] for q in group])
                    for k in group[0]
                },
            )
        )
    compare("Batch effect", result, ("condition", "policy"))


def run(root, book, output):
    if not __debug__:
        raise SystemExit("Enable assertions.")
    w = load_workbook(book, read_only=True, data_only=True)
    results = []

    def sheet(name):
        values = w[name].values
        cols = next(values)
        return [dict(zip(cols, v, strict=True)) for v in values]

    def compare(name, replay, keys=()):
        observed = sheet(name)
        if keys:

            def key(row):
                return tuple(row[k] for k in keys)

            for seq in [observed, replay]:
                assert len(set(map(key, seq))) == len(seq), name
                seq.sort(key=key)
        size = 0
        for i, (l, r) in enumerate(zip(observed, replay, strict=True)):
            assert set(l) == set(r), (name, set(l) ^ set(r))
            for k in l:
                equal(l[k], r[k], (name, i, k))
                size += 1
        print(name, len(replay), flush=True)
        results.append(dict(sheet=name, rows=len(replay), fields_compared=size))

    try:
        inventory(root / "support", compare)
        common(root, compare)
        donor(root, compare)
        batch(root / "support/batch.json", compare)
        pilot(root / "pilot", compare)
        refresh(root, output)
        compare("Random", rows(output / "common_random.csv"), ("task", "slice", "challenge"))
        compare("Scaffolds", rows(output / "scaffold_by_study.csv"), ("study", "slice"))
    finally:
        w.close()
    write(output / "support_checks.csv", results)
    print(sum(x["rows"] for x in results), "rows checked on", len(results), "supporting sheets.")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
