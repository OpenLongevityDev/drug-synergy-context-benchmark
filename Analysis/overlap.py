"""Descriptive overlap of identity-eligible combinations and cell annotations.

Line-level links use an accession, not a spelling heuristic. Matching a key
does not establish the identity of an assay or of a culture. The split's
native origin grouping is deliberately not changed by this analysis.
"""

import argparse, json, csv, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from anchored_predictions import snapshot
from reversals import write

FAMILIES = ["DeepDDS", "CCSynergy", "MARSY", "MatchMaker", "TranSynergy", "UniSyn", "MultiSyn"]


def crosswalk(inventory, registry, uni, multi):
    clean = defaultdict(set)
    with registry.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            code = r["corrected_cellosaurus_accession"]
            if r["depmap_id"].startswith("ACH-") and code.startswith("CVCL_"):
                clean[r["depmap_id"]].add(code)
    with inventory.open() as f:
        ref = {
            (r["model"], int(r["cell_index"])): (r["native_name"], r["CVCL"])
            for r in csv.DictReader(f)
        }
    lookup = {}
    for fam, items in (
        ("UniSyn", json.loads(uni.read_text())["input_contract"]["metadata"]),
        ("MultiSyn", json.loads(multi.read_text())["entries"]),
    ):
        for row in items:
            if row.get("excluded") or row.get("withheld"):
                continue
            label = row.get("multisyn_label", row["source_label"])
            names = clean[row["profile_model_id"]]
            assert len(names) == 1, (label, names)
            lookup[fam, label] = (row["PatientID"], next(iter(names)))
    return ref, lookup


def run(root, inventory, registry, uni, multi, out):
    ref, lookup = crosswalk(inventory, registry, uni, multi)
    stats = []
    cards = {}
    links = []
    for fam in FAMILIES:
        with np.load(snapshot(root, fam) / "evaluation_data.npz") as z:
            d = dict(z)
        ix = d["eligible"].astype(bool)
        ci = d["ci"][ix]
        cells = np.unique(ci)
        line = {}
        for i in cells:
            label = d["cell_names"][i]
            if fam in ("UniSyn", "MultiSyn"):
                patient, cv = lookup[fam, label]
                assert patient == d["cell_groups"][i]
            else:
                name, cv = ref[fam, int(i)]
                assert name == label
            assert cv.startswith("CVCL_")
            line[i] = cv
            links.append(dict(family=fam, cell_index=i, accession=cv))
        a, b = d["drug_groups"][d["da"][ix]], d["drug_groups"][d["db"][ix]]
        dg = sorted(set(a) | set(b))
        codes = dict(zip(dg, range(len(dg))))
        pairs = np.unique(
            np.sort(np.c_[[codes[t] for t in a], [codes[t] for t in b]], axis=1), axis=0
        )
        pop = dict(
            lines=set(line.values()), drugs=set(dg), pairs={(dg[i], dg[j]) for i, j in pairs}
        )
        # The first block of the InChIKey is the only drug match used here.
        assert all(len(k) == 14 for k in dg)
        cards[fam] = pop
        stats.append(
            dict(
                family=fam,
                source_rows=len(ix),
                identity_eligible=int(ix.sum()),
                cell_indices=len(cells),
                origins=len(set(d["cell_groups"][cells])),
                **{k: len(v) for k, v in pop.items()},
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "crosswalk.csv", links)
    write(out / "overlap_support.csv", stats)
    pairs = []
    for a, b in itertools.combinations(FAMILIES, 2):
        pairs.append(
            dict(first=a, second=b, **{k: len(v & cards[b][k]) for k, v in cards[a].items()})
        )
    write(out / "overlap.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "inventory", "registry", "uni", "multi", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
