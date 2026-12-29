"""Conservative cross-release study proxies for a MatchMaker sensitivity analysis.

Version 1.4 has no study field. No v1.5 label is substituted into the benchmark.
The linkage key excludes the combination response and all synergy scores.
"""

from pathlib import Path
import numpy as np
from collections import Counter, defaultdict
import argparse, csv, gzip
from inventory import sha


def link(native, old, new, meta, output):
    assert sha(native) == "14767027dfe66c17f64df52102080bc0a796681123f0b64db2c225069eddea5b"
    assert sha(old) == "e08e3d35bfa4bea011afe1b05b7025acde5c669c5e8d265866b5e12b08037a2f"
    assert sha(new) == "18c038d157a20d768f4a3f012628e5791ed628c784473777975eab7f75c185a0"
    with np.load(meta) as z:
        cell = z["cell_names"][z["ci"]].astype(str)
        first = z["drug_names"][z["da"]].astype(str)
        second = z["drug_names"][z["db"]].astype(str)
        target = z["target"].ravel()
        assert np.array_equal(z["source_row"], np.arange(len(target)))
    with native.open(newline="") as inp:
        data = csv.reader(inp, delimiter="\t")
        next(data)
        rows = [tuple(r) for r in data]
    assert len(rows) == len(target) == 286421
    keys = [r[:3] for r in rows]
    assert np.array_equal(np.array([float(r[3]) for r in rows], dtype=target.dtype), target)
    assert np.array_equal(cell, [k[2] for k in keys])
    assert np.array_equal(first, [k[0] for k in keys]) and np.array_equal(
        second, [k[1] for k in keys]
    )
    needed = set(keys)
    old_blocks = defaultdict(list)
    with old.open(newline="") as inp:
        raw = csv.reader(inp)
        next(raw)
        for r in raw:
            k = tuple(r[1:4])
            if k in needed:
                old_blocks[k].append((r[0], tuple(r[4:6]), tuple(r[11:15]), float(r[9])))
    assert set(old_blocks) == needed
    for key in needed:
        assert len({q[0] for q in old_blocks[key]}) == len(old_blocks[key])
    np.testing.assert_allclose(
        [np.mean([q[3] for q in old_blocks[k]]) for k in keys],
        [float(r[3]) for r in rows],
        rtol=0,
        atol=5.0e-12,
    )
    # Exclude combination responses even when checking cross-release identity.
    byid = {b: (k, u, w) for k, v in old_blocks.items() for b, u, w, _ in v}
    assert len(byid) == sum(map(len, old_blocks.values()))
    opener = gzip.open if new.suffix == ".gz" else open
    unique = {}
    aliases = defaultdict(set)
    checked = Counter()
    bad = {"NA", "NULL", "", r"\N"}
    seen = set()
    with opener(new, "rt", newline="") as inp:
        raw = csv.reader(inp)
        next(raw)
        for r in raw:
            b = r[0]
            if b not in byid:
                continue
            assert b not in seen
            seen.add(b)
            (a, d, cell), units, w = byid[b]
            if cell != r[3] or units != tuple(r[6:8]):
                continue
            checked["cell_units"] += 1
            if tuple(r[8:12]) != w or any(x in bad for x in w):
                continue
            checked["mono"] += 1
            if any(x in bad for x in r[1:5]):
                continue
            aliases[a].add(r[1])
            aliases[d].add(r[2])
            unique[b] = (r[4], r[1], r[2])
    print(
        "blocks",
        len(byid),
        "same ID",
        len(seen),
        dict(checked),
        "unambiguous old names",
        sum(len(v) == 1 for v in aliases.values()),
        len(aliases),
        flush=True,
    )
    records = []
    for k in keys:
        v = old_blocks[k]
        studies = {unique.get(b, ("",))[0] for b, *_ in v}
        source = next(iter(studies)) if len(studies) == 1 else ""
        coherent = all(len(aliases[s]) == 1 for s in k[:2])
        literal = all(unique.get(b, ("",))[1:] == k[:2] for b, *_ in v)
        records.append([len(v), source, source if coherent else "", source if literal else ""])
    cols = dict(zip(["n_blocks", "source", "unambiguous", "literal"], zip(*records)))
    for k, x in cols.items():
        print(k, Counter(x).most_common(20))
    np.savez_compressed(output, **cols)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "v14", "v15", "meta", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    link(a.native, a.v14, a.v15, a.meta, a.output)
