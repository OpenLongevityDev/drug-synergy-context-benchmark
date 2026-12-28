"""Recount the annotated sensitivity panel and reconcile the v1.5 CSV with v004."""

import argparse, csv, gzip, json, math, hashlib
from pathlib import Path
from statistics import median
from collections import Counter, defaultdict


def sha(path):
    with gzip.open(path, "rb") if path.name.endswith(".csv.gz") else path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tsv(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        yield from csv.reader(f, delimiter="\t")


def label(x):
    return int(x > 10) - int(x < -10)


def tally(groups):
    support = defaultdict(list)
    mixed = 0
    for (study, pair, cell), v in groups.items():
        conflict = len(set(map(label, v))) > 1
        mixed += conflict
        support[study, pair].append((label(median(v)), conflict))
    res = {}
    for rule in (0, 1):
        ids = set()
        change = set()
        opp = set()
        occ = 0
        for (_, pair), units in support.items():
            vals = [v for v, c in units if not rule or not c]
            if len(vals) < 2:
                continue
            occ += 1
            ids.add(pair)
            if min(vals) != max(vals):
                change.add(pair)
            if min(vals) == -1 and max(vals) == 1:
                opp.add(pair)
        res[("median", "consensus")[rule]] = dict(
            units=len(groups) - rule * mixed,
            pair_studies=occ,
            eligible=len(ids),
            changed=len(change),
            opposite=len(opp),
        )
    return res


def run(raw, release, config):
    meta = json.loads((release / "manifest.json").read_text())
    assert sha(raw) == meta["inputs"]["summary"]["sha256"]
    for name, value in meta["outputs"].items():
        assert sha(release / name) == value, name
    roles = {}
    for key in ("context_expanded", "context_additional"):
        spec = meta["inputs"][key]
        p = config / Path(spec["path"]).name
        assert sha(p) == spec["sha256"]
        with p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                assert r["is_cancer"] == "True"
                roles[int(r["drugcomb_context_id"])] = r.get("cohort_role", "cancer_reviewed")
    with (release / "cell_entities.corrected.tsv").open() as f:
        cells = {int(r["id"]): r["context_role"] for r in csv.DictReader(f, delimiter="\t")}
    assert {k: v for k, v in cells.items() if v != "unknown"} == roles
    drugs = {r[1] for r in tsv(release / "drug_entities.corrected.tsv")}
    keep = tsv(release / "DrugComb_summary.corrected.tsv.gz")
    next(keep)
    decisions = tsv(release / "row_decisions.tsv.gz")
    next(decisions)
    rejected = tsv(release / "excluded_rows.tsv.gz")
    next(rejected)
    counts = Counter()
    reasons = Counter()
    groups = defaultdict(list)
    study = Counter()
    opener = gzip.open if raw.suffix == ".gz" else open
    with opener(raw, "rt", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for i, (r, d) in enumerate(zip(rows, decisions, strict=True), 2):
            assert (str(i), r[0]) == (d[2], d[3])
            counts[d[5]] += 1
            if d[4] == "monotherapy":
                continue
            if d[5] != "usable":
                x = next(rejected)
                assert x[0] == r[0] and x[28] == str(i) and x[29] == d[6]
                reasons[d[6]] += 1
                continue
            x = next(keep)
            assert (
                x[0] == r[0]
                and x[4] == r[4]
                and float(x[18]) == float(r[18])
                and math.isfinite(float(x[18]))
            )
            assert x[28:32] == d[2:3] + d[7:10] and set(x[29:31]) <= drugs
            a, b, c = map(int, x[29:32])
            assert x[47] == cells[c]
            if a == b:
                counts["self"] += 1
                continue
            s = r[4]
            groups[s, (min(a, b), max(a, b)), c].append(float(r[18]))
            if c in roles:
                study[s] += 1
    assert next(keep, None) is None and next(rejected, None) is None
    reviewed = {
        k: v
        for k, v in groups.items()
        if k[2] in roles and k[0] not in ("FRIEDMAN2", "MOTT", "DYALL")
    }
    return dict(
        raw_sha256=meta["inputs"]["summary"]["sha256"],
        blocks=counts,
        reasons=reasons,
        reviewed_registry=Counter(roles.values()),
        annotated_blocks_by_study=study,
        annotated_included_blocks=sum(map(len, reviewed.values())),
        included_contexts=len({k[2] for k in reviewed}),
        mixed=tally(groups),
        annotated=tally(reviewed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "release", "config", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = run(a.raw, a.release, a.config)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
