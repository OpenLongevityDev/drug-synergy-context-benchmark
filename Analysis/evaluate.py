"""Small CSV evaluator for a single model and novelty setting. Python 3.11+, NumPy."""

import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ARMS = ("E", "RNA-free", "Reassigned")


def auc(y, x):
    order = np.argsort(x, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(x[order])) + 1, len(y)]
    p = np.diff(np.r_[0, np.cumsum(y[order], dtype=np.int64)[ends - 1]])
    n = np.diff(np.r_[0, ends]) - p
    return float(p @ (np.cumsum(n) - 0.5 * n)), int(p.sum()) * int(n.sum())


def decompose(y, x, groups):
    wins, total = auc(y, x)
    if not total:
        raise ValueError("Pooled ROC-AUC requires both classes")
    a = b = 0
    for ix in groups:
        if len(ix) < 2:
            continue
        c, d = auc(y[ix], x[ix])
        a += c
        b += d
    return [
        wins / total,
        b / total,
        a / b if b else np.nan,
        (wins - a) / (total - b) if total > b else np.nan,
        a / total,
        (wins - a) / total,
    ]


def read_rows(rows):
    meta = {}
    values = defaultdict(dict)
    orig = {}
    mapping = {}
    use_response = None
    for r in rows:

        def field(k):
            v = (r.get(k) or "").strip()
            if not v:
                raise ValueError("Missing field " + k)
            return v

        f = field("fold")
        s = field("schedule")
        key = (f, field("record"))
        a, b = field("drug_a"), field("drug_b")
        cell = field("cell")
        o = field("origin")
        y = int(field("label"))
        if orig.setdefault(cell, o) != o or y not in (0, 1) or key in values[s]:
            raise ValueError("Conflicting origin, invalid label or duplicate record")
        for d, k in [(a, "group_a"), (b, "group_b")]:
            group = field(k) if k in r else d
            if mapping.setdefault(d, group) != group:
                raise ValueError("Inconsistent compound grouping")
        if mapping[a] == mapping[b]:
            raise ValueError("A combination requires distinct connectivity groups")
        t = float(field("response")) if "response" in r else None
        if use_response is None:
            use_response = t is not None
        if use_response != (t is not None) or (use_response and not math.isfinite(t)):
            raise ValueError("Incomplete continuous outcomes")
        m = (tuple(sorted([a, b])), cell, o, y, t)
        if meta.setdefault(key, m) != m:
            raise ValueError("Metadata differ by schedule")
        score = [float(field(arm)) for arm in ARMS]
        if not all(map(math.isfinite, score)):
            raise ValueError("Non-finite score")
        values[s][key] = score
    if not meta or any(v.keys() != meta.keys() for v in values.values()):
        raise ValueError("Incomplete schedules")
    return meta, values, mapping


def paired(parts, draws, seed):
    # Contrasts share all random weights. We normalise within folds, not within pairs.
    rng = np.random.default_rng(seed)
    origins = sorted({x for part in parts for row in part for x in row[1:3]})
    drugs = sorted({x for part in parts for row in part for x in row[3:5]})
    oi = {v: i for i, v in enumerate(origins)}
    di = {v: i for i, v in enumerate(drugs)}
    encoded = []
    for part in parts:
        weights, i, j, a, b, v = zip(*part)
        encoded.append(
            (
                np.array(weights),
                [oi[x] for x in i],
                [oi[x] for x in j],
                [di[x] for x in a],
                [di[x] for x in b],
                np.array(v),
            )
        )
    sample = []
    for start in range(0, draws, 32):
        n = min(32, draws - start)
        O = rng.exponential(size=(len(oi), n))
        D = rng.exponential(size=(len(di), n))
        values = np.zeros((n, 3))
        for base, i, j, a, b, v in encoded:
            w = base[:, None] * O[i] * O[j] * D[a] * D[b]
            values += (w.T @ v) / w.sum(0)[:, None] / len(parts)
        sample.append(values[:, 0, None] - values[:, 1:])
    return dict(zip(ARMS[1:], np.quantile(np.vstack(sample), [0.025, 0.975], axis=0).T.tolist()))


def auc_changes(y, scores, folds):
    """Two orders of swapping components. Does not use y to form any score."""
    avg = np.empty_like(scores)
    for block in folds.values():
        for lines in block.values():
            ix = [j for group in lines.values() for j in group]
            avg[ix] = scores[ix].mean(axis=0)

    def rate(x):
        wins, total = auc(y, x)
        return wins / total

    results = {}
    for k, name in enumerate(ARMS[1:], 1):
        values = []
        for x, m in zip(scores.transpose(1, 0, 2), avg.transpose(1, 0, 2)):
            base, full = rate(x[:, k]), rate(x[:, 0])
            first = rate(m[:, 0] + (x[:, k] - m[:, k]))
            second = rate(m[:, k] + (x[:, 0] - m[:, 0]))
            mean = ((first - base) + (full - second)) / 2.0
            values.append((mean, full - base - mean, full - base))
        results[name] = dict(
            zip(("pair_fold_mean", "deviation", "total"), np.mean(values, axis=0).tolist())
        )
    return results


def evaluate(rows, draws=0, seed=20261227, tol=0.0):
    if tol < 0 or not math.isfinite(tol) or draws < 0:
        raise ValueError("Invalid tolerance or draws")
    meta, values, mapping = read_rows(rows)
    groups = defaultdict(list)
    folds = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, ((fold, _), (pair, cell, _, _, _)) in enumerate(meta.items()):
        groups[pair].append(i)
        folds[fold][pair][cell].append(i)
    scores = np.array([[v[key] for key in meta] for v in values.values()]).transpose(1, 0, 2)
    _, _, origin, label, target = zip(*meta.values())
    y = np.asarray(label)
    pooled = {}
    for k, name in enumerate(ARMS):
        stats = np.mean([decompose(y, s, groups.values()) for s in scores[:, :, k].T], 0)
        pooled[name] = {
            n: float(v) if np.isfinite(v) else None
            for n, v in zip(
                (
                    "roc_auc",
                    "same_fraction",
                    "same_auc",
                    "between_auc",
                    "same_contribution",
                    "between_contribution",
                ),
                stats,
            )
        }
    result = dict(
        records=len(y),
        schedules=len(values),
        folds=len(folds),
        pooled=pooled,
        pooled_auc_components_E_minus=auc_changes(y, scores, folds),
        pooled_E_minus={
            name: pooled["E"]["roc_auc"] - pooled[name]["roc_auc"] for name in ARMS[1:]
        },
    )
    for continuous in [False, True] if target[0] is not None else [False]:
        used = set()
        parts = []
        count = 0
        total = 0
        origins = set()
        rev = []
        dyads = 0
        events = 0
        stable = 0
        tp = np.zeros((len(values), len(ARMS)), dtype=np.int64)
        correct = np.zeros_like(tp)
        fp = np.zeros_like(tp)
        for f, block in folds.items():
            part = []
            switch = defaultdict(list)
            for pair, lines in block.items():
                total += 1
                units = []
                for cell, ix in sorted(lines.items()):
                    if not continuous and np.ptp(y[ix]):
                        continue
                    obs = np.mean([target[i] for i in ix]) if continuous else y[ix[0]]
                    units.append((cell, origin[ix[0]], obs, scores[ix].mean(0)))
                pairs = []
                for i, (l, o, t, x) in enumerate(units):
                    for ll, oo, tt, xx in units[i + 1 :]:
                        if o == oo or t == tt:
                            continue
                        sign = (x - xx > tol).astype(int) - (xx - x > tol).astype(int)
                        win = 0.5 + 0.5 * sign * (1 if t > tt else -1)
                        pairs.append((o, oo, mapping[pair[0]], mapping[pair[1]], win.mean(0)))
                        if not continuous:
                            switch[l, ll].append((t > tt, sign))
                        origins.update([o, oo])
                if pairs:
                    used.add(pair)
                    count += 1
                    part.extend((1 / len(pairs), *v) for v in pairs)
            if part:
                parts.append(part)
            rs = []
            for g in switch.values():
                orient = np.array([v[0] for v in g])
                signs = np.array([v[1] for v in g])
                # Keep stable-only dyads when counting false switches. No independence
                # is assumed between events sharing a line, combination or compound.
                m, n = int(orient.sum()), int((~orient).sum())
                stable += m * (m - 1) // 2 + n * (n - 1) // 2
                ap, am = (signs[orient] > 0).sum(0), (signs[orient] < 0).sum(0)
                bp, bm = (signs[~orient] > 0).sum(0), (signs[~orient] < 0).sum(0)
                fp += ap * am + bp * bm
                tp += ap * bm + am * bp
                correct += ap * bm
                if not m or not n:
                    continue
                hit = (signs[orient] > 0).mean(0) * (signs[~orient] < 0).mean(0)
                null = (signs > 0).sum(0) * (signs < 0).sum(0) / (len(g) * (len(g) - 1))
                rs.append(np.stack([hit, null]).mean(1))
                dyads += 1
                events += int(orient.sum()) * int((~orient).sum())
            if rs:
                rev.append(np.mean(rs, 0))
        out = dict(
            eligible_pairs=len(used),
            distinct_pairs=len(groups),
            eligible_pair_folds=count,
            pair_folds=total,
            origins=len(origins),
            contrasts=sum(map(len, parts)),
            supported_folds=len(parts),
        )
        if parts:
            v = np.mean(
                [np.average([r[5] for r in p], weights=[r[0] for r in p], axis=0) for p in parts],
                0,
            )
            out.update(
                concordance=dict(zip(ARMS, v.tolist())),
                E_minus=dict(zip(ARMS[1:], (v[0] - v[1:]).tolist())),
            )
            if draws:
                out["paired_intervals_E_minus"] = paired(parts, draws, seed)
        result["continuous" if continuous else "binary"] = out
        if not continuous:
            r = dict(eligible_dyads=dyads, crossings=events, supported_folds=len(rev))
            r["stable_events"] = stable

            def means(numer, den):
                vals = np.divide(
                    numer, den, out=np.full(numer.shape, np.nan), where=np.asarray(den) > 0
                ).mean(axis=0)
                return {k: float(v) if np.isfinite(v) else None for k, v in zip(ARMS, vals)}

            r["event_switch_rate_when_changed"] = means(tp, events)
            r["event_false_switch_rate_when_stable"] = means(fp, stable)
            r["event_directional_precision"] = means(correct, tp + fp)
            if rev:
                hit, null = np.mean(rev, 0)
                excess = hit - null
                r["excess"] = dict(zip(ARMS, excess.tolist()))
                r["excess_E_minus"] = dict(zip(ARMS[1:], (excess[0] - excess[1:]).tolist()))
                r.update(
                    recovery=dict(zip(ARMS, hit.tolist())),
                    orientation_expectation=dict(zip(ARMS, null.tolist())),
                    E_minus=dict(zip(ARMS[1:], (hit[0] - hit[1:]).tolist())),
                    E_minus_expectation=float(hit[0] - null[0]),
                )
            result["reversals"] = r
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--tol", type=float, default=0.0)
    a = p.parse_args()
    with a.table.open(newline="", encoding="utf-8-sig") as f:
        out = evaluate(csv.DictReader(f), a.draws, a.seed, a.tol)
    print(
        json.dumps(
            dict(seed=a.seed, draws=a.draws, tolerance=a.tol, **out), indent=2, allow_nan=False
        )
    )
