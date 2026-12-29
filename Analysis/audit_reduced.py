"""Recompute the primary ranking intervals and reversal rates from reduced inputs.

The authorised contributions contain only integer indices and counts. This
independent implementation does not read predictions or import study code.
"""
from pathlib import Path
import argparse, os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from openpyxl import load_workbook


def require(condition, label):
    if not condition:
        raise ValueError(label)


def compare(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-12, err_msg=str(label))


def table(book, title, *keys):
    rows = iter(book[title].values)
    fields = next(rows)
    out = {}
    for raw in rows:
        rec = dict(zip(fields, raw, strict=True))
        key = tuple(rec[k] for k in keys)
        require(key not in out, key)
        out[key] = rec
    return out


def ranking(blocks, rows, header):
    draws, seed = rows[0]["draws"], rows[0]["seed"]
    require(draws == 5000 and all(r["draws"]==draws and r["seed"]==seed for r in rows), header)
    rng = np.random.default_rng(seed)
    n_origins = 1 + max(int(x[:, :2].max()) for x in blocks)
    n_compounds = 1 + max(int(x[:, 2:4].max()) for x in blocks)
    o = rng.exponential(size=(n_origins, draws))
    d = rng.exponential(size=(n_compounds, draws))
    # Row zero uses unperturbed weights. The remaining rows are paired draws.
    means = np.zeros((draws+1, 3))
    for f, block in enumerate(blocks):
        require(block.dtype.kind == "i" and block.min() >= 0, "Invalid indices")
        i, j, a, b, size = block[:, :5].T
        require(np.all(i < j) and np.all(a < b) and np.all(size > 0), "Non-distinct endpoints")
        wins = block[:, 5:] / 6.0
        require(wins.shape[1] == 3 and wins.max() <= 1, "Invalid half-win counts")
        base = 1.0 / size
        ordinary = np.average(wins, axis=0, weights=base)
        means[0] += ordinary
        if "fold_0" in rows[0]:
            compare(ordinary, [r[f"fold_{f}"] for r in rows[:3]], (header, f))
        step = 32
        for start in range(0, draws, step):
            k = slice(start, min(start + step, draws))
            w = o[i, k] * o[j, k]
            w *= d[a, k]
            w *= d[b, k]
            w /= size[:, None]
            means[1:][k] += (w.T @ wins) / w.sum(axis=0)[:,None]
    means /= len(blocks)
    q = np.c_[means, means[:,0]-means[:,1], means[:,0]-means[:,2]]
    expected = [[r[k] for r in rows] for k in ("estimate","p025","p975")]
    compare(np.vstack([q[0],np.percentile(q[1:], [2.5,97.5],axis=0)]), expected, header)


def reversals(blocks, rows):
    folds, comparisons = [], 0
    for block in blocks:
        require(block.ndim==3 and block.shape[1:]==(10,6),"Unexpected reversal table")
        m, p, q, n, r, s = block.astype(float).transpose(2,0,1)
        require((m>0).all() and (n>0).all() and (p+q<=m).all() and (r+s<=n).all(), "Bad counts")
        require((m == m[:,:1]).all() and (n == n[:,:1]).all(), "Unpaired support")
        comparisons += int((m[:,0]*n[:,0]).sum())
        # A true reversal has one combination on each side. Its two outcomes
        # can both be correct, both be wrong, stay in one order, or contain ties.
        hits = p*r/(m*n)
        wrong = q*s/(m*n)
        stable = (p*s+q*r)/(m*n)
        ties = 1-hits-wrong-stable
        chance = ((p+s)/(m+n)) * ((q+r)/(m+n-1))
        folds.append(np.stack([hits,wrong,stable,ties,hits+wrong,chance],axis=2).mean(axis=0))
    arr = np.mean(folds, axis=0)
    names = ("correct","opposite","unchanged","tie","predicted_switch","random_assignment")
    for k,row in enumerate(rows):
        require(row["eligible_dyads"]==sum(map(len,blocks)) and row["comparisons"]==comparisons, "Support")
        compare(arr[3*k:3*k+3].mean(axis=0), [row[field] for field in names], (row["model"],k))


def check(source, book):
    if not __debug__:
        raise SystemExit("Keep assertions enabled.")
    w = load_workbook(book, read_only=True, data_only=True)
    b = table(w, "Paired intervals", "model", "measure")
    c = table(w, "Continuous intervals", "model", "gap", "measure")
    pref = table(w, "Line preference", "model", "outcome", "measure")
    rev = table(w, "Reversals", "model", "tolerance", "condition")
    support = table(w, "Within pairs", "model")
    w.close()
    keys = ("E","free","reassigned","E_minus_free","E_minus_reassigned")
    ranks = ("Full","Line mean","Line rank","Full minus mean","Full minus rank")
    arms = ("E","RNA-free","Permuted E","Pair-CAL")
    checks = nr = 0
    with np.load(source, allow_pickle=False) as datasets:
        require(len(datasets.files)==145 and len(support)==8, "Unexpected input inventory")
        for (m,), basic in support.items():
            def load(kind):
                return [datasets[f"{m}_{f}_{kind}"] for f in range(5)]
            for kind, endpoint in (("B","Binary"),("C","Continuous")):
                if kind=="B":
                    rows = [b[m,k] for k in keys]
                    n, pairs = basic["contrasts"], basic["supported_pairs"]
                elif (m,0,"E") in c:
                    rows = [c[m,0,k] for k in keys]
                    n, pairs = rows[0]["comparisons"], rows[0]["pair_folds"]
                else:
                    continue
                x = load(kind)
                require(sum(map(len,x))==n, (m,endpoint,"support"))
                compare(sum((1/t[:,4]).sum() for t in x)/pairs, 1, "pair-folds")
                ranking([v[:,:8] for v in x], rows, (m,endpoint))
                checks += len(rows)
                if (m,endpoint,"Full") in pref:
                    reduced = [v[:,[0,1,2,3,4,5,8,9]] for v in x]
                    ranking(reduced,[pref[m,endpoint,k] for k in ranks],(m,endpoint,"shared order"))
                    checks += len(ranks)
            for tag,tol in (("R",0),("T",1e-6)):
                reversals(load(tag), [rev[m,tol,k] for k in arms])
                nr += len(arms)
            print(m, "verified", flush=True)
    require((checks,nr)==(85,64), "Expected all workbook rows")
    print(checks, "estimates and 5,000-draw interval pairs,", nr, "reversal summaries verified.")
    print("Fixed comparison contributions only. No raw-data, assignment or training audit.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("book",type=Path)
    check(**vars(cli.parse_args()))
