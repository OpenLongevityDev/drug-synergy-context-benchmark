"""Count stable and reversed cell-line orders and their null-adjusted recovery.

The experimental sign for a combination is defined only for two distinct
origins with internally consistent, opposite binary labels. An experimental
tie is outside the estimand. A predicted tie remains a separate outcome.
"""

from pathlib import Path
import argparse
import numpy as np
from reversals import MODELS, RUNS, write
from score_components import ARMS


def tri(ids):
    cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    sizes = np.diff(cuts)
    i, j = [], []
    for k in np.unique(sizes[sizes > 1]):
        start = cuts[:-1][sizes == k, None]
        a, b = np.triu_indices(k, 1)
        i.append((start + a).ravel())
        j.append((start + b).ravel())
    if not i:
        return np.array([], int), np.array([], int)
    return np.concatenate(i), np.concatenate(j)


def unit_table(pair, cell, origin, label, scores, drugs, order, target=None):
    pc, ix, r, n = np.unique(
        np.c_[pair, cell], axis=0, return_index=True, return_counts=True, return_inverse=True
    )
    r = r.ravel()
    assert np.array_equal(origin[ix][r], origin) and np.array_equal(drugs[ix][r], drugs)
    mean = lambda x: np.bincount(r, weights=x) / n
    binary = mean(label)
    return dict(
        p=pc[:, 0],
        c=pc[:, 1],
        o=origin[ix],
        d=drugs[ix],
        n=n,
        order=np.bincount(r, weights=order),
        y=np.where((binary == 0) | (binary == 1), binary, np.nan),
        s=np.column_stack([mean(v) for v in scores.T]),
        t=mean(target) if target is not None else binary,
    )


def read_fold(archive, model, f):
    k = f"{model}_{f}"
    with np.load(archive / (k + ".npz")) as z, np.load(archive / "enrichment" / (k + ".npz")) as g:
        use = z["scenario"] == 0
        order = np.load(archive / "order" / (k + ".npy"), allow_pickle=False)
        return unit_table(
            z["pair"][use],
            z["cell"][use],
            z["origin"][use],
            z["y"][use],
            z["scores"][:9, use].T,
            g["drugs"],
            order,
            g["target"],
        )


def dyads(u, mode="All"):
    i, j = tri(u["p"])
    ok = (u["o"][i] != u["o"][j]) & (np.abs(u["y"][i] - u["y"][j]) == 1)
    if mode == "Order matched":
        ok &= u["order"][i] * u["n"][j] == u["order"][j] * u["n"][i]
    elif mode == "Singletons":
        ok &= (u["n"][i] == 1) & (u["n"][j] == 1)
    elif mode != "All":
        raise ValueError(mode)
    i, j = i[ok], j[ok]
    assert np.all(u["c"][i] < u["c"][j])
    ids, first, r = np.unique(
        np.c_[u["c"][i], u["c"][j]], axis=0, return_index=True, return_inverse=True
    )
    o = np.c_[u["o"][i[first]], u["o"][j[first]]]
    r = r.ravel()
    assert np.array_equal(o[r], np.c_[u["o"][i], u["o"][j]])
    assert len(np.unique(np.c_[r, u["p"][i]], axis=0)) == len(r)
    return (r, o, u["d"][i], u["y"][i].astype(bool), u["s"][i] - u["s"][j])


def choose2(v):
    return v * (v - 1) // 2


def counts(table, tol=0.0, keep=None):
    """Count all unordered drug-combination pairs without enumerating each pair."""
    r, origin, drug, pos, diff = table
    if keep is None:
        keep = np.ones(len(r), bool)
    n = len(origin)

    def grouped(mask):
        if mask.ndim == 1:
            return np.bincount(r[mask], minlength=n)[:, None]
        return np.stack([np.bincount(r[m], minlength=n) for m in mask.T], axis=1)

    a = keep & pos
    b = keep & ~pos
    m, k = grouped(a), grouped(b)
    plus = diff > tol
    minus = diff < -tol
    ap = grouped(a[:, None] & plus)
    am = grouped(a[:, None] & minus)
    bp = grouped(b[:, None] & plus)
    bm = grouped(b[:, None] & minus)
    changed = m * k
    hit = ap * bm
    reverse = am * bp
    miss = ap * bp + am * bm
    tie = changed - hit - reverse - miss
    stable = choose2(m) + choose2(k)
    stable_correct = choose2(ap) + choose2(bm)
    stable_opposite = choose2(am) + choose2(bp)
    false = ap * am + bp * bm
    stable_tie = stable - stable_correct - stable_opposite - false
    assert np.all(tie >= 0) and np.all(stable_tie >= 0)
    z = (m + k) * (m + k - 1)
    expected = (ap + bp) * (am + bm) / np.maximum(z, 1)
    return dict(
        changed=changed,
        stable=stable,
        hit=hit,
        reverse=reverse,
        miss=miss,
        tie=tie,
        stable_correct=stable_correct,
        stable_opposite=stable_opposite,
        false=false,
        stable_tie=stable_tie,
        expected=expected,
    )


def core(c):
    sel = c["changed"][:, 0] > 0
    if not np.any(sel):
        raise ValueError("No supported dyad")
    mean = lambda a: np.mean((a[sel] / c["changed"][sel]), axis=0)
    rec = mean(c["hit"])
    expect = c["expected"][sel].mean(axis=0)
    return dict(
        recovery=rec,
        expectation=expect,
        excess=rec - expect,
        wrong_direction=mean(c["reverse"]),
        miss_rate=mean(c["miss"]),
        tie_rate=mean(c["tie"]),
    )


def totals(c):
    return {k: a.sum(axis=0) for k, a in c.items() if k != "expected"}


def ratios(t):
    """Event-weighted rates. Ties in a row have their own category."""

    def div(x, y):
        return np.divide(
            x, y, out=np.full(np.broadcast_shapes(x.shape, y.shape), np.nan), where=y > 0
        )

    tp = t["hit"] + t["reverse"]
    tn = t["stable_correct"] + t["stable_opposite"]
    calls = tp + t["false"]
    return dict(
        change_detected=div(tp, t["changed"]),
        false_rate=div(t["false"], t["stable"]),
        stable_preserved=div(tn, t["stable"]),
        directional_recovery=div(t["hit"], t["changed"]),
        sensitivity_decided=div(tp, tp + t["miss"]),
        specificity_decided=div(tn, tn + t["false"]),
        precision=div(tp, calls),
        directional_precision=div(t["hit"], calls),
        decisive_fraction=div(tp + tn + t["miss"] + t["false"], t["stable"] + t["changed"]),
    )


def evaluate_panel(tables, tol=0.0):
    cs = [counts(table, tol) for table in tables]
    x = [core(c) for c in cs]
    raw = [totals(c) for c in cs]
    total = {k: np.sum([r[k] for r in raw], axis=0) for k in raw[0]}
    z = {k: np.mean([r[k] for r in x], axis=0) for k in x[0]}
    z.update(ratios(total))
    width = len(z["recovery"])
    z.update({k: np.broadcast_to(v, width) for k, v in total.items()})
    return z, cs


def sample_changes(tables, model, draws, seed):
    """Subsample whole origins and drug groups jointly, with one mask per draw.

    No grouping key is resampled independently for different folds or methods.
    Recompute directions, combinatorial counts and each conditional expectation.
    The returned distribution describes deletion sensitivity, not a sampling CI.
    """
    rng = np.random.default_rng(seed)
    n = 1 + max(t[1].max() for t in tables)
    k = 1 + max(t[2].max() for t in tables)
    keep_o = rng.random((draws, n)) < 0.9
    keep_d = rng.random((draws, k)) < 0.9
    values = []
    for table in tables:
        r, o, d, y, v = table
        # The following products count only retained combinations of distinct origins.
        # Masks apply to all drugs in a combination, also when a drug occurs twice.
        sort = np.argsort(r, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(r[sort])) + 1]
        y = y[sort]
        d = d[sort]
        v = v[sort]
        arr = []
        for a in range(0, draws, 48):
            take = slice(a, a + 48)
            mask = keep_d[take, d[:, 0]] & keep_d[take, d[:, 1]]
            support = keep_o[take, o[:, 0]] & keep_o[take, o[:, 1]]

            def grouped(x):
                return np.add.reduceat(x, starts, axis=1, dtype=np.int32)

            pos = mask & y
            neg = mask & ~y
            m = grouped(pos)
            n0 = grouped(neg)
            ok = (m * n0 > 0) & support
            n_ok = ok.sum(1)
            diff = np.zeros((len(mask), 9))
            for j in [0, 1, 2, 6, 7, 8]:
                greater = v[:, j] > 0
                less = v[:, j] < 0
                hit = grouped(pos & greater) * grouped(neg & less)
                ref = grouped(mask & greater) * grouped(mask & less)
                value = hit / np.maximum(1, m * n0) - ref / np.maximum(1, (m + n0) * (m + n0 - 1))
                diff[:, j] = np.sum(np.where(ok, value, 0), axis=1) / np.maximum(1, n_ok)
            b = (diff[:, :3] - diff[:, 6:]).mean(1)
            b[n_ok == 0] = np.nan
            arr.append(b)
        values.append(np.concatenate(arr))
    v = np.mean(values, axis=0)
    v = v[np.isfinite(v)]
    if not len(v):
        raise ValueError("No jointly supported draws")
    q = np.quantile(v, [0.025, 0.50, 0.975])
    return dict(
        model=model,
        seed=seed,
        draws=draws,
        supported=len(v),
        p025=q[0],
        median=q[1],
        p975=q[2],
        positive=int((v > 0).sum()),
    )


def run(archive, out, draws):
    out.mkdir(exist_ok=True, parents=True)
    details = []
    checks = []
    foldrows = []
    loss = []
    summaries = []
    for h, model in enumerate(MODELS):
        panel = [read_fold(archive, model, f) for f in range(5)]
        for mode in ("All", "Order matched", "Singletons"):
            tables = [dyads(u, mode) for u in panel]
            for tol in (0.0, 1.0e-6):
                try:
                    z, cs = evaluate_panel(tables, tol)
                except ValueError as e:
                    if mode != "Singletons":
                        raise
                    print("Incomplete singletons", model, str(e))
                    continue
                keys = dict(model=model, restriction=mode, tolerance=tol)
                excess = z["excess"][:3] - z["excess"][6:]
                checks.append(
                    dict(
                        **keys,
                        adjusted_advantage=np.mean(excess),
                        schedule_min=np.min(excess),
                        schedule_max=np.max(excess),
                        raw_advantage=(z["recovery"][:3] - z["recovery"][6:]).mean(),
                        positive_folds=sum(
                            (core(c)["excess"][:3] - core(c)["excess"][6:]).mean() > 0 for c in cs
                        ),
                    )
                )
                for a, arm in enumerate(ARMS):
                    b = slice(3 * a, 3 * a + 3)
                    summaries.append(
                        dict(**keys, arm=arm, **{k: v[b].mean() for k, v in z.items()})
                    )
                if mode == "All" and not tol:
                    for j in range(9):
                        details.append(
                            dict(
                                model=model,
                                arm=ARMS[j // 3],
                                schedule=RUNS[j % 3],
                                **{k: v[j] for k, v in z.items()},
                            )
                        )
                    for f, c in enumerate(cs):
                        for j in range(9):
                            foldrows.append(
                                dict(
                                    model=model,
                                    fold=f,
                                    arm=ARMS[j // 3],
                                    schedule=RUNS[j % 3],
                                    eligible_dyads=int(np.sum(c["changed"][:, 0] > 0)),
                                    stable_dyads=int(np.sum(c["stable"][:, 0] > 0)),
                                    **{k: v[j] for k, v in core(c).items()},
                                    **{k: v[min(j, len(v) - 1)] for k, v in totals(c).items()},
                                )
                            )
                    if draws:
                        loss.append(sample_changes(tables, model, draws, 20261228 + h))
        print(model, "verified", flush=True)
    for name, rows in [
        ("directions", details),
        ("direction_folds", foldrows),
        ("direction_checks", checks),
        ("direction_summary", summaries),
        ("joint_deletions", loss),
    ]:
        if rows:
            write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    a = p.parse_args()
    run(a.archive, a.out, a.draws)
