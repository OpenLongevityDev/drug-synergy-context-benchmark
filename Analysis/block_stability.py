"""Finite-panel block sensitivity for the annotated DrugComb inventory.

A second draw excludes the first block within each unit. These are separate
database blocks, not necessarily different assays, plates or biological samples.
"""

from pathlib import Path
from collections import defaultdict
from statistics import median
import csv, gzip, json, argparse
import numpy as np
from inventory import tsv, label, sha, tally
from reversals import write


def load(release, config):
    meta = json.loads((release / "manifest.json").read_text())
    roles = set()
    for key in ("context_expanded", "context_additional"):
        spec = meta["inputs"][key]
        f = config / Path(spec["path"]).name
        assert sha(f) == spec["sha256"]
        with f.open() as inp:
            for row in csv.DictReader(inp, delimiter="\t"):
                assert row["is_cancer"] == "True"
                roles.add(int(row["drugcomb_context_id"]))
    table = release / "DrugComb_summary.corrected.tsv.gz"
    assert sha(table) == meta["outputs"][table.name]
    data = tsv(table)
    next(data)
    blocks = set()
    groups = defaultdict(list)
    for row in data:
        a, b, c = map(int, row[29:32])
        study = row[4]
        if a == b or c not in roles or study in ("FRIEDMAN2", "MOTT", "DYALL"):
            continue
        assert row[0] not in blocks
        blocks.add(row[0])
        groups[study, tuple(sorted([a, b])), c].append(float(row[18]))
    assert len(blocks) == 387832
    base = tally(groups)
    assert [base["median"][k] for k in ("units", "eligible", "changed", "opposite")] == [
        307112,
        6588,
        4825,
        973,
    ]
    assert [base["consensus"][k] for k in ("eligible", "opposite")] == [6550, 860]
    result = defaultdict(lambda: defaultdict(dict))
    for (study, pair, c), v in groups.items():
        result[study][pair][c] = v
    return result


def save_panel(data, path):
    with gzip.open(path, "wt", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(("study", "first", "second", "context", "ZIP"))
        for study, sub in data.items():
            for (a, b), units in sub.items():
                for c, z in units.items():
                    for v in z:
                        w.writerow((study, a, b, c, v))


def read_panel(path):
    panel = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with gzip.open(path, "rt") as fp:
        r = csv.reader(fp)
        assert next(r) == ["study", "first", "second", "context", "ZIP"]
        for study, a, b, c, v in r:
            panel[study][int(a), int(b)][int(c)].append(float(v))
    return panel


def transition_matrix(a, b):
    """Probability of two strict/tied orders with disjoint blocks per context.

    Each entry counts ordered two-draw comparisons by their signs. Inclusion-
    exclusion removes reuse of either block; ties are the middle category.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    assert min(len(a), len(b)) >= 2
    sign = 1 + (a[:, None] > b).astype(int) - (a[:, None] < b).astype(int)
    states = np.eye(3, dtype=np.int64)[sign]
    margins = states.sum((0, 1))
    row = states.sum(1)
    col = states.sum(0)
    counts = np.outer(margins, margins) - row.T @ row - col.T @ col + np.diag(margins)
    den = len(a) * (len(a) - 1) * len(b) * (len(b) - 1)
    assert counts.sum() == den and counts.min() >= 0 and np.array_equal(counts.T, counts)
    return counts / den


def crossed(x, y):
    # Ordered pair of distinct combinations with opposite first signs.
    return float(np.sum(x) * np.sum(y) - np.dot(x, y))


def repeated_order(study, units):
    continuous = np.zeros((3, 3))
    binary = continuous.copy()
    by_dyad = defaultdict(list)
    n = 0
    for p, values in units.items():
        valid = sorted(c for c, v in values.items() if len(v) > 1)
        for k, c in enumerate(valid):
            for d in valid[k + 1 :]:
                a = np.array(values[c])
                b = np.array(values[d])
                continuous += transition_matrix(a, b)
                z = transition_matrix(a > 10, b > 10)
                binary += z
                by_dyad[c, d].append(z)
                n += 1
    rev = success = opposite = 0.0
    for a in by_dyad.values():
        if len(a) < 2:
            continue
        z = np.array(a)
        rev += crossed(z[:, 0, :].sum(1), z[:, 2, :].sum(1))
        success += crossed(z[:, 0, 0], z[:, 2, 2])
        opposite += crossed(z[:, 0, 2], z[:, 2, 0])

    def div(x, y):
        return float(x / y) if y > 1.0e-10 else ""

    result = []
    for name, q in [("ZIP", continuous), ("ZIP > 10", binary)]:
        total = q[[0, 2]].sum()
        result.append(
            dict(
                study=study,
                endpoint=name,
                eligible_pair_dyads=n,
                first_strict_mass=total,
                same=div(q[0, 0] + q[2, 2], total),
                opposite=div(q[0, 2] + q[2, 0], total),
                tie_on_repeat=div(q[0, 1] + q[2, 1], total),
                first_reversal_mass=rev if name != "ZIP" else "",
                both_orders_repeat=div(success, rev) if name != "ZIP" else "",
                reversed_directions=div(opposite, rev) if name != "ZIP" else "",
            )
        )
    return result


def report(data, out):
    out.mkdir(exist_ok=True, parents=True)
    bypair = [defaultdict(list), defaultdict(list)]
    rows = []
    test = []
    for study, units in sorted(data.items()):
        for agree in [False, True]:
            marks = []
            rep = total = blocks = 0
            for p, group in units.items():
                sample = []
                for c, v in group.items():
                    if agree and len(set(map(label, v))) > 1:
                        continue
                    blocks += len(v)
                    total += 1
                    rep += len(v) > 1
                    sample.append(label(median(v)))
                if len(sample) < 2:
                    continue
                n = len(sample)
                same = sum(sample.count(k) * (sample.count(k) - 1) for k in (-1, 0, 1))
                opp = 2 * sample.count(1) * sample.count(-1)
                entry = (
                    int(min(sample) != max(sample)),
                    int(min(sample) == -1 and max(sample) == 1),
                    1 - same / (n * (n - 1)),
                    opp / (n * (n - 1)),
                    n * (n - 1) // 2,
                    (n * (n - 1) - same) // 2,
                )
                bypair[agree][p].append(entry)
                marks.append(entry)
            if not marks:
                rows.append(
                    dict(
                        study=study,
                        rule="Consistent" if agree else "All",
                        blocks=blocks,
                        units=total,
                        repeated_units=rep,
                        pairs=0,
                        changed=0,
                        opposite=0,
                        two_lines_change="",
                        two_lines_opposite="",
                        all_contrasts=0,
                        changed_contrasts=0,
                    )
                )
            if marks:
                a = np.array(marks)
                rows.append(
                    dict(
                        study=study,
                        rule="Consistent" if agree else "All",
                        blocks=blocks,
                        units=total,
                        repeated_units=rep,
                        pairs=len(marks),
                        changed=int(a[:, 0].sum()),
                        opposite=int(a[:, 1].sum()),
                        two_lines_change=a[:, 2].mean(),
                        two_lines_opposite=a[:, 3].mean(),
                        all_contrasts=int(a[:, 4].sum()),
                        changed_contrasts=int(a[:, 5].sum()),
                    )
                )
        test.extend(repeated_order(study, units))
        print(study, "done", flush=True)
    for r, groups in enumerate(bypair):
        a = np.array([np.mean(v, axis=0) for v in groups.values()])
        cnt = np.sum([np.max(v, axis=0)[:2] for v in groups.values()], axis=0).astype(int)
        old = [q for q in rows if q["rule"] == ("Consistent" if r else "All")]

        def count(k):
            return sum(q[k] for q in old)

        rows.append(
            dict(
                study="All (unique pairs)",
                rule="Consistent" if r else "All",
                blocks=count("blocks"),
                units=count("units"),
                repeated_units=count("repeated_units"),
                pairs=len(a),
                changed=cnt[0],
                opposite=cnt[1],
                two_lines_change=a[:, 2].mean(),
                two_lines_opposite=a[:, 3].mean(),
                all_contrasts=count("all_contrasts"),
                changed_contrasts=count("changed_contrasts"),
            )
        )
    assert (
        rows[-2]["blocks"] == 387832 and rows[-2]["units"] == 307112 and rows[-1]["units"] == 301898
    )
    assert [rows[-2][k] for k in ("pairs", "changed", "opposite")] == [6588, 4825, 973]
    assert [rows[-1][k] for k in ("pairs", "changed", "opposite")] == [6550, 4634, 860]
    write(out / "two_lines.csv", rows)
    write(out / "repeat_order.csv", test)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("release", "config", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report(load(a.release, a.config), a.out)
