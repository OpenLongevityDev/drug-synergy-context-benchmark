"""Append revision tables to the existing Additional file 2 or verify a release.
No record-level identifiers are copied to the aggregate workbook.
"""

from pathlib import Path
import math, csv, itertools, re, argparse, copy
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink
from reversals import write


def ranks(path, out):
    """De-identified ordering only. Row i is the rank on the first measured axis."""
    with open(path) as f:
        rows = {(r["donor"], r["partner"]): r for r in csv.DictReader(f)}
    parts = ("MRTX1133", "Sotorasib")
    groups = [{d for d, p in rows if p == part} for part in parts]
    assert len(groups[0]) == 13 and groups[0] == groups[1]
    donors = sorted(groups[0])
    ranks = []
    for name in ("Bliss_window", "E_score"):
        for part in parts:
            y = [float(rows[d, part][name]) for d in donors]
            assert len(y) == len(set(y)) and np.isfinite(y).all()
            ranks.append(np.argsort(np.argsort(-np.array(y))) + 1)
    names = ("measured_MRTX1133", "measured_sotorasib", "predicted_MRTX1133", "predicted_sotorasib")
    a = np.stack(ranks, axis=1)
    a = a[np.argsort(a[:, 0])]
    i, j = np.triu_indices(13, 1)
    oa, ob, pa, pb = (a[i] < a[j]).T
    changed = oa != ob
    pred = pa != pb
    correct = (oa == pa) & (ob == pb)
    assert (sum(changed), sum(pred), sum(changed & correct), sum(~changed & correct)) == (
        43,
        2,
        0,
        23,
    )
    write(out / "donor_ranks.csv", [dict(zip(names, x)) for x in a])


# Each worksheet carries one estimator or one sensitivity panel. Keep distinctions
# between observations, event-weighted counts and equal-dyad estimates explicit.
SHEETS = [
    (
        "Two contexts",
        "two_lines",
        "S1. Uniform two-context contrasts versus any class change. The final rows weight unique pairs equally across eligible studies.",
    ),
    (
        "Repeated order",
        "repeat_order",
        "S1. Conditional probabilities for fresh measurement blocks. Mass columns are expected initial counts. Blanks mark unsupported comparisons.",
    ),
    (
        "Source panels",
        "overlap_support",
        "S1. Panel sizes after identity filters, before rotation-specific exclusions. Lines and drugs use harmonised identifiers.",
    ),
    (
        "Source overlap",
        "overlap",
        "S1. Shared Cellosaurus accessions, connectivity groups and unordered group pairs. No assertion of identical experiments.",
    ),
    (
        "Profile assignments",
        "profiles",
        "S2. Active profiles and reassignment checks in each role. Primary is a subset of the held-out pool.",
    ),
    (
        "Direction rates",
        "direction_summary",
        "S3. Recovery and expectation weight dyads equally. Switch rates weight events equally. Values are schedule means.",
    ),
    (
        "Direction counts",
        "directions",
        "S3. Counts for individual training schedules. Exact ties remain in denominators. Undefined conditional rates are blank.",
    ),
    (
        "Excess contrasts",
        "direction_checks",
        "S3. Matched minus reassigned recovery with and without subtraction of condition-specific orientation expectations.",
    ),
    (
        "Joint deletions",
        "joint_deletions",
        "S3. Paired excess contrast after random joint removal of whole clusters. Percentiles use supported deletions only.",
    ),
    (
        "Order replay",
        "forward_order",
        "S3. Fixed UniSyn and MultiSyn weights. Original, cached ordered and cached two-order scores for the primary panel.",
    ),
    (
        "Order pooled",
        "forward",
        "S3. As in Order replay for pooled metrics in all five settings. The binary MultiSyn error is a probability error.",
    ),
    (
        "MultiSyn ordering",
        "modality_scores+modality_scores_symmetric",
        "S4. Separate feature pilot, one schedule. Compare original order and symmetric cached scores across the same 31 conditions.",
    ),
    (
        "Other modalities",
        "other_modalities",
        "S4. Earlier cell-only splits, one schedule. Other inputs fixed in zero_E and swap_E. Additional runs are separate from the 1,440 fits.",
    ),
    (
        "Scaffold flow",
        "scaffold_flow",
        "S5. Partition of 199,990 Common rows. Earlier checks preceded identification of calibration roles.",
    ),
    (
        "Donor ranks",
        "donor_ranks",
        "S6. Shared donors indexed by measured rank with afatinib and MRTX1133. Rank 1 indicates the strongest measured or predicted synergy.",
    ),
    (
        "Study linkage",
        "linkage",
        "S7. MatchMaker study proxies. The source, unambiguous and literal rules are alternative mappings. Do not add across mapping rules.",
    ),
    (
        "MatchMaker strata",
        "match_strata",
        "S7. Full contribution retains original weights. Within-stratum estimates renormalise. Intervals are shown for selected checks.",
    ),
    (
        "Fixed assignments",
        "held_assignments",
        "S7. Profile assignments for fixed MatchMaker states. Percentiles describe 9,999 mismatched assignments.",
    ),
    (
        "Fixed replay",
        "assignment_folds",
        "S7. Held-out line grids, identity check against the archived predictions and full matched estimates by fold.",
    ),
    (
        "Residual robustness",
        "common_robust",
        "S8. Original and bounded fitting outcomes. Test outcomes were never truncated.",
    ),
    (
        "Score errors",
        "loss_parts",
        "S9. Native targets, primary panel. Observations weight pair–fold means. Flat scores use test means for description only.",
    ),
    (
        "Rank components",
        "rank_loss",
        "S9. Pair mean and deviation contributions sum to the rank metric difference. Each averages both substitution orders. The last columns rescale each arm to unit SD or use midranks.",
    ),
    (
        "Fold rank components",
        "rank_fold_mean",
        "S9. Components calculated within each rotation, then averaged equally over five folds and three schedules.",
    ),
    (
        "Pair corrections",
        "anchors",
        "S9. Pooled scores and equal-fold concordance. Pair mean is on the training target scale. Binary pair history is in All models.",
    ),
    (
        "Correction schedules",
        "anchor_schedules",
        "S9. Matched comparisons and controls by training schedule, before averaging.",
    ),
    (
        "Correction intervals",
        "anchor_intervals",
        "S9. Squared error of Pair to E minus the named comparator. Same 5,000 cluster-weight draws per comparison and model.",
    ),
    (
        "Centred corrections",
        "centred",
        "S9. Centre each score on the mean score for this pair in calibration origins. Add a scaled deviation to the training mean.",
    ),
    (
        "Centred intervals",
        "centred_intervals",
        "S9. Squared error of centred E minus each comparator on the same records. The RNA-free and Reassigned controls use identical centring.",
    ),
    (
        "Frequency correction",
        "frequency",
        "S9. Binary pair frequency plus a calibrated deviation. Brier score and classification metrics on the same records.",
    ),
]

PANEL_SHEETS = [
    (
        "Metric counts",
        "metric_counts",
        "S2. Confusion counts, double the ROC win count and summed precision by setting, variant, input and schedule. Pair-CAL is the deterministic frequency baseline.",
    ),
    (
        "Pooled omissions",
        "pooled_omissions",
        "S2. Primary pooled matched minus comparator after omitting one origin or compound group at a time. Extrema are sensitivity ranges, without nominal coverage.",
    ),
    (
        "Line preference",
        "line_preference",
        "S7. Full matched prediction compared with a common line order from its own complete prediction grid. Fixed-grid paired intervals use the same draws as the ranking analysis.",
    ),
]

PANEL_TERMS = [
    ("Metric counts", "tp, fp, fn and tn are decision counts at the calibrated threshold. ROC-AUC = twice_wins / (2 × positives × negatives). Average precision = precision_sum / positives."),
    ("precision_sum", "Sum over exact score blocks of the number of positives in each block times the precision after admitting the whole block, from highest to lowest score."),
    ("Pooled omissions", "original is the pooled difference before exclusions. positive and zero count group omissions with positive or exactly zero mean difference across schedules."),
    ("Line preference", "Line mean orders lines by their average predicted score across all combinations in a fold. Line rank uses mean within-combination midranks. Neither varies with the query combination."),
    ("Full minus mean / rank", "The difference in concordance from the full network to a fixed line order. Intervals use paired resampling at fixed predictions. Each fold column averages over three training schedules."),
]

TERMS = [
    (
        "Zero denominators",
        "Blank entries in the additional analyses indicate an undefined or inapplicable measure, or an interval not estimated. The value 0 denotes an observed zero.",
    ),
    (
        "Two contexts",
        "Average over pairs of distinct contexts within a study, then eligible studies within each unordered drug pair, then unique drug pairs.",
    ),
    (
        "Repeated order",
        "Conditional on an initially strict ordering. same + opposite + tie_on_repeat = 1 when supported. both_orders_repeat requires both directions correct.",
    ),
    (
        "Profile assignments",
        "index_fixed and vector_fixed count unchanged indices and unchanged expression vectors. same_origin counts shared origins after reassignment.",
    ),
    (
        "Excess",
        "Recovery minus its orientation-randomisation expectation, as a fraction. The matched advantage subtracts reassigned excess from matched excess.",
    ),
    (
        "Direction rates",
        "recovery, expectation, excess, wrong_direction, miss_rate and tie_rate use equal dyad weights within fold. Counts in this sheet average across schedules.",
    ),
    (
        "Direction counts",
        "Among changed events, hit, reverse, miss and tie are disjoint. Stable events split into stable_correct, stable_opposite, false and stable_tie.",
    ),
    (
        "Switch rates",
        "change_detected = (hit + reverse) / changed. false_rate = false / stable. directional_recovery = hit / changed. Rates are per event, including unresolved outcomes.",
    ),
    (
        "Conditional rates",
        "precision is the proportion of predicted switches with an observed switch. directional_precision also requires both orders correct. The decided rates exclude prediction ties.",
    ),
    (
        "Joint deletions",
        "supported counts deletions retaining at least one evaluable reversing dyad in every fold. positive counts a positive matched minus reassigned excess.",
    ),
    (
        "Fixed-weight checks",
        "Cached symmetric averages the two orders after fixing graph scoring. Changes relative to the original can reflect both order and numerical processing.",
    ),
    (
        "Other modalities",
        "full_aligned = expression, mutation and copy number for UniSyn. E_Cell2Vec = both MultiSyn channels. A suffix _permuted reassigns all active channels together.",
    ),
    (
        "zero_E and swap_E",
        "At inference only, replace E by zeros or reassign E in the matched multimodal fit. locked_f1 reuses its calibration threshold. macro_f1 recalibrates per condition.",
    ),
    (
        "constant",
        "Constant cellular input (RNA-free). In the separate multimodal experiments this sets all query channels to zero.",
    ),
    (
        "MatchMaker weights",
        "original_weight is the sum of the original comparison weights in a subset. contribution uses those weights and therefore adds over mutually exclusive threshold strata.",
    ),
    (
        "MatchMaker assignments",
        "at_least_observed counts assignments whose mean statistic reached the matched value. The comparison holds weights fixed. It is not a test of retraining.",
    ),
    (
        "Score errors",
        "mse = pair_mean_mse + within_mse. within_mse = target_variance + score_variance − twice_covariance. All components use record weights.",
    ),
    (
        "Rank components",
        "swap_mean_first and swap_mean_last are increments from substituting pair means first or last. Deviations are evaluated analogously. AP is average precision.",
    ),
    (
        "Pair corrections",
        "Pair + g uses one common cellular score. Scaled g shrinks g. A to B means A + alpha × (B − A), with the weight fitted on calibration outcomes.",
    ),
    (
        "alpha and zero_folds",
        "For unscaled predictors alpha=1 is bookkeeping. zero_folds is the number of folds with weight zero, averaged over schedules on summary sheets.",
    ),
    (
        "Correction intervals",
        "known_pairs is the squared-error contrast on known-pair records. unseen counts rows with the fallback mean. p025 and p975 are fixed-prediction resampling quantiles.",
    ),
    (
        "Centred corrections",
        "available counts rows with calibration references. weight is the mean slope. clipped counts probability predictions outside [0,1] before clipping, averaged over schedules.",
    ),
    (
        "Centred intervals",
        "Original E is the unmodified matched score. Pair to E is the initial shrinkage without calibration centring. Pair mean is on the fitting target scale.",
    ),
    (
        "Frequency correction",
        "mean_beta is the mean calibration slope. The clipped column gives the proportion of probabilities truncated to [0,1]. Pair frequency is the no-correction reference.",
    ),
    (
        "Residual robustness",
        "max_fraction is the largest individual squared error divided by total squared error. low and high are fitting-only limits.",
    ),
]


def convert(v):
    if v in ("", "nan", "NaN", "None"):
        return None
    if v in ("True", "False"):
        return v == "True"
    if re.fullmatch(r"[+-]?\d+", v):
        return int(v)
    try:
        n = float(v)
        assert np.isfinite(n)
        return n
    except ValueError:
        assert not v.startswith(("=", "@"))
        return v


def values(result, source):
    new = []
    for i, stem in enumerate(source.split("+")):
        with open(result / (stem + ".csv"), encoding="utf-8-sig") as fp:
            rd = csv.reader(fp)
            cols = next(rd)
            extra = "+" in source
            if extra:
                cols = ["scoring"] + cols
            if i == 0:
                new.append(cols)
            assert cols == new[0]
            for r in rd:
                prefix = [("Original", "Cached symmetric")[i]] if extra else []
                assert len(prefix) + len(r) == len(cols)
                new.append(prefix + [convert(v) for v in r])
    return new


# Earlier scaffold support described a different study-specific panel. Random
# controls for the native releases already appear in All models (all 40 settings).
REFRESH = [
    (
        "Scaffolds",
        "scaffold_by_study",
        "S5. The 86,459 Common test rows by study and setting. Drug novelty uses scaffold groups, or SMILES for acyclic compounds. Alias counts refer to drug IDs absent from fitting with a known structural identity.",
    ),
    (
        "Random",
        "common_random",
        "Common expectations by partition, outcome and setting. Native model references are in All models. See MultiSyn features for the separate pilot.",
    ),
]


def extend_book(original, result, output, panels_only=False):
    assert original.resolve() != output.resolve()
    b = load_workbook(original)
    c = b["Contents"]
    dictionary = b["Dictionary"]
    additions = PANEL_SHEETS if panels_only else SHEETS + PANEL_SHEETS
    refresh = [] if panels_only else REFRESH
    names = [s[0] for s in additions]
    assert not set(names) & set(b.sheetnames)

    def note(s, row):
        s.append(row)
        ix = s.max_row
        for k in range(1, len(row) + 1):
            s.cell(ix, k)._style = copy.copy(s.cell(2, k)._style)
        s.row_dimensions[ix].height = 16 * math.ceil(len(row[1]) / 78.0) + 6

    for term in (PANEL_TERMS if panels_only else TERMS + PANEL_TERMS):
        note(dictionary, term)
    dictionary.auto_filter.ref = dictionary.dimensions
    c["C2"] = dictionary.max_row - 1
    for title, key, description in additions + refresh:
        if title in b.sheetnames:
            old_index = b.sheetnames.index(title)
            del b[title]
            s = b.create_sheet(title, index=old_index)
        else:
            s = b.create_sheet(title)
        contents = values(result, key)
        for v in contents:
            s.append(v)
        s.freeze_panes = "C2" if len(contents[0]) > 7 else "B2"
        s.auto_filter.ref = s.dimensions
        s.sheet_view.showGridLines = False
        s.sheet_properties.pageSetUpPr.fitToPage = True
        s.sheet_properties.tabColor = "20677A"
        s.row_dimensions[1].height = 31
        for j, h in enumerate(contents[0], 1):
            cell = s.cell(1, j)
            cell.fill = PatternFill(patternType="solid", fgColor="194D61")
            cell.font = Font(name="Calibri", size=11, color="FFFFFF", bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="left")
            s.column_dimensions[get_column_letter(j)].width = min(
                50,
                max(
                    15,
                    len(h) + 4,
                    max(
                        [len(str(a[j - 1])) + 3 for a in contents[1:] if isinstance(a[j - 1], str)]
                        + [10]
                    ),
                ),
            )
        for ix, row in enumerate(s.iter_rows(min_row=2), 2):
            for j, cell in enumerate(row):
                if ix % 2 == 0:
                    cell.fill = PatternFill(patternType="solid", fgColor="F2F7F9")
                if isinstance(cell.value, float):
                    cell.number_format = (
                        "0.00E+00"
                        if 0 < abs(cell.value) < 0.0001
                        else ("0.000000" if abs(cell.value) < 1 else "0.0000")
                    )
        if (title, key, description) in REFRESH:
            pos = next(i for i in range(2, c.max_row + 1) if c.cell(i, 1).value == title)
            c.cell(pos, 2).value = description
            c.cell(pos, 3).value = s.max_row - 1
            c.row_dimensions[pos].height = 16 * math.ceil(len(description) / 74) + 10
            continue
        note(c, (title, description, s.max_row - 1))
        link = c.cell(c.max_row, 1)
        link.hyperlink = Hyperlink(
            ref=link.coordinate, location="'" + title + "'!A1", display=title
        )
    c.auto_filter.ref = c.dimensions
    b.save(output)


def check_rows(w, expected):
    n = 0
    for j, (aa, bb) in enumerate(itertools.zip_longest(w.values, expected), 1):
        assert aa is not None and bb is not None and len(aa) == len(bb), (w.title, j)
        for k, (a, b) in enumerate(zip(aa, bb), 1):
            if isinstance(b, (float, int)) and not isinstance(b, bool):
                assert a is not None and math.isclose(a, b, abs_tol=1.0e-14, rel_tol=3.0e-15), (
                    w.title,
                    j,
                    k,
                    a,
                    b,
                )
            else:
                assert a == b, (w.title, j, k, a, b)
            n += int(b is not None)
    return n


def verify_book(book, result, original=None):
    b = load_workbook(book, read_only=True)
    total = 0
    for title, key, _ in SHEETS + PANEL_SHEETS + REFRESH:
        total += check_rows(b[title], values(result, key))
    for title, note, n in list(b["Contents"].values)[1:]:
        assert b[title].max_row == n + 1, (title, n, b[title].max_row)
    print(
        f"{len(SHEETS) + len(PANEL_SHEETS)} new and {len(REFRESH)} refreshed sheets, {total} nonempty cells matched the computed outputs."
    )
    if original:
        old = load_workbook(original, read_only=True)
        assert len(b.sheetnames) == len(old.sheetnames) + len(SHEETS) + len(PANEL_SHEETS)
        kept = 0
        for s in old:
            if s.title in ("Dictionary", "Contents", *(x[0] for x in REFRESH)):
                continue
            kept += check_rows(b[s.title], s.values)
        print(
            f"{len(old.sheetnames) - 2 - len(REFRESH)} existing data sheets preserved ({kept} nonempty cells)."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("book", type=Path)
    p.add_argument("--organoids", type=Path, help="CSV to recompute the anonymised donor ranks")
    p.add_argument("--extend", type=Path, help="Base workbook used only for the initial build.")
    p.add_argument("--extend-v5", type=Path, help="Append only the three panel checks to the v5 workbook.")
    a = p.parse_args()
    if a.extend_v5:
        if a.extend:
            p.error("Choose one source workbook.")
        extend_book(a.extend_v5, a.results, a.book, panels_only=True)
        b = load_workbook(a.book, read_only=True)
        prev = load_workbook(a.extend_v5, read_only=True)
        assert len(b.sheetnames) == len(prev.sheetnames) + len(PANEL_SHEETS)
        for s in prev:
            if s.title in ("Dictionary", "Contents"):
                continue
            check_rows(b[s.title], s.values)
        for title, key, _ in PANEL_SHEETS:
            check_rows(b[title], values(a.results, key))
        print("Original data sheets and three added tables verified.")
        raise SystemExit(0)
    if a.organoids:
        ranks(a.organoids, a.results)
    if a.extend:
        extend_book(a.extend, a.results, a.book)
    verify_book(a.book, a.results, a.extend)
