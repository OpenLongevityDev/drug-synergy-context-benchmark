"""Native MatchMaker concordance by threshold side, cell and source proxy.

Conditional strata re-normalise pairs in each supported fold. Contributions
retain the original weights and sum to the original matched-minus-reassigned
contrast. Cross-release proxies do not establish matched dose or assay design.
"""

import argparse
from pathlib import Path
import numpy as np
from anchored_predictions import snapshot, indices
from within import center, aggregate, multipliers, SEED, MODELS, FIELDS
from order_audit import read_fold, tri
from reversals import write


def source_table(f, folder, archive, d, proxy):
    u = read_fold(archive, "MatchMaker", f)
    with np.load(folder / f"splits/cold_{f}.npz") as q:
        ix = q["unseen_cell_seen_drugs"]
    with (
        np.load(archive / f"MatchMaker_{f}.npz") as q,
        np.load(archive / "enrichment" / f"MatchMaker_{f}.npz") as g,
    ):
        use = q["scenario"] == 0
        assert np.array_equal(d["pair"][ix], q["pair"][use])
        assert np.array_equal(d["ci"][ix], q["cell"][use])
        assert np.array_equal(d["target"].ravel()[ix], g["target"])
    pc, first, r, n = np.unique(
        np.c_[d["pair"][ix], d["ci"][ix]],
        axis=0,
        return_index=True,
        return_counts=True,
        return_inverse=True,
    )
    r = r.ravel()
    assert np.array_equal(pc, np.c_[u["p"], u["c"]])
    source = proxy["unambiguous"][ix]
    ss = source[first].copy()
    ss[np.unique(r[source != ss[r]])] = ""
    u["source"] = ss
    u["blocks"] = np.bincount(r, weights=proxy["n_blocks"][ix])
    return u


def fold_contrasts(u):
    i, j = tri(u["p"])
    diff = u["t"][i] - u["t"][j]
    use = (u["o"][i] != u["o"][j]) & (diff != 0)
    i, j = i[use], j[use]
    p = indices(u["p"][i])
    win = 0.5 + 0.5 * np.sign(diff[use])[:, None] * np.sign(u["s"][i] - u["s"][j])
    c = (p, u["o"][i], u["o"][j], u["d"][i, 0], u["d"][i, 1], win)
    weights = 1 / np.bincount(p)[p] / (p.max() + 1)
    assert np.isclose(weights.sum(), 1)
    side = (u["t"][i] > 10).astype(int) + (u["t"][j] > 10).astype(int)
    ok = (u["c"][i] != 52) & (u["c"][j] != 52)
    source = u["source"]
    same = (source[i] == source[j]) & (source[i] != "")
    single = (u["blocks"][i] == 1) & (u["blocks"][j] == 1)
    masks = {
        "All": np.ones_like(ok),
        "Both <=10": side == 0,
        "Cross 10": side == 1,
        "Both >10": side == 2,
        "Excluding PC-3": ok,
        "Same study proxy": same,
        "Same and no PC-3": same & ok,
        "Same, single block, no PC-3": same & ok & single,
        "Same and cross 10": same & (side == 1),
        "Same, cross 10, no PC-3": same & (side == 1) & ok,
        "ALMANAC, both <=10": same & (source[i] == "ALMANAC") & (side == 0),
    }
    for k in [
        "ALMANAC",
        "ONEIL",
        "NCATS_HL",
        "NCATS_ES(FAKI/AURKI)",
        "FORCINA",
        "YOHE",
        "NCATS_ES(NAMPT+PARP)",
        "NCATS_2D_3D",
    ]:
        masks[k] = same & (source[i] == k)
    return c, weights, masks


def run(root, archive, link, out, draws):
    folder = snapshot(root, "MatchMaker")
    with np.load(folder / "evaluation_data.npz") as z:
        d = dict(z)
    d["pair"] = indices(np.sort(np.c_[d["da"], d["db"]], axis=1))
    assert d["cell_names"][52] == "PC-3"
    with np.load(link) as a:
        proxy = dict(a)
    out.mkdir(exist_ok=True, parents=True)
    blocks = [fold_contrasts(source_table(f, folder, archive, d, proxy)) for f in range(5)]
    summaries = []
    details = []
    audit = []
    for field in ("source", "unambiguous", "literal"):
        for study, count in zip(*np.unique(proxy[field], return_counts=True)):
            mask = proxy[field] == study
            audit.append(
                dict(
                    key=field,
                    study=study or "Unresolved or mixed",
                    rows=int(count),
                    blocks=int(proxy["n_blocks"][mask].sum()),
                )
            )
    write(out / "linkage.csv", audit)
    for name in blocks[0][2]:
        cs = []
        contribution = 0.0
        mass = 0.0
        count = 0
        pairfolds = 0
        for f, (c, w, masks) in enumerate(blocks):
            m = masks[name]
            if not m.any():
                continue
            local = tuple(q[m] for q in c)
            cs.append(local)
            contrast = aggregate(center(local))
            pf = len(np.unique(local[0]))
            value = aggregate(w[m] @ local[-1])[-1] / len(blocks)
            mass += w[m].sum() / len(blocks)
            contribution += value
            count += int(m.sum())
            pairfolds += pf
            details.append(
                dict(
                    subset=name,
                    fold=f,
                    pair_folds=pf,
                    comparisons=int(m.sum()),
                    **dict(zip(FIELDS, contrast)),
                )
            )
        if not cs:
            continue
        point = aggregate(np.mean([center(c) for c in cs], axis=0))
        result = dict(
            subset=name,
            folds=len(cs),
            pair_folds=pairfolds,
            comparisons=count,
            original_weight=mass,
            contribution=contribution,
            **dict(zip(FIELDS, point)),
            lo="",
            hi="",
        )
        if draws and name in (
            "Both <=10",
            "Cross 10",
            "Both >10",
            "Excluding PC-3",
            "Same study proxy",
            "Same, single block, no PC-3",
            "Same, cross 10, no PC-3",
            "ALMANAC",
            "ONEIL",
        ):
            ci = multipliers(cs, draws, SEED + MODELS.index("MatchMaker"))
            result["lo"], result["hi"] = np.quantile(ci[:, -1], [0.025, 0.975])
        print(
            name,
            len(cs),
            count,
            "%.5f %.5f %.5f" % (mass, contribution, point[-1]),
            result["lo"],
            result["hi"],
            flush=True,
        )
        summaries.append(result)
    for k in ("original_weight", "comparisons", "contribution"):
        assert np.isclose(summaries[0][k], sum(row[k] for row in summaries[1:4]))
    assert np.isclose(summaries[0]["contribution"], summaries[0]["E_minus_reassigned"])
    write(out / "match_strata.csv", summaries)
    write(out / "match_folds.csv", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "link", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--draws", type=int, default=5000)
    run(**vars(p.parse_args()))
