"""Audit auxiliary modalities on two earlier cell-line panels.
The same predictions are never counted in the 1,440-fit experiment.
Use --prepare once to make a score-only replay for these ancillary analyses.
"""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from anchored_predictions import cutoff
from within import comparisons
from order_audit import unit_table, dyads, evaluate_panel
from pooled import metrics
from reversals import write

PANELS = {
    "UniSyn": ("2026-11-11-unisyn", "full_aligned"),
    "MultiSyn": ("2026-12-07-multisyn", "E_Cell2Vec"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(base, other, exact, cache):
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for fam, (dataset, full) in PANELS.items():
        root = base / dataset / "snapshot/run"
        with np.load(root / "dataset.npz") as z:
            a, b, c = z["inputs"].T
            t = z["target"].ravel().astype(float)
            g = z["groups"]
            assert all(g == z["patient_ids"][c])
            o = np.unique(g, return_inverse=True)[1].ravel()
        y = (t > 10 if fam == "UniSyn" else t > 0).astype(int)
        data = dict(a=a, b=b, c=c, t=t, o=o, y=y)
        tags = [full, full + "_permuted", "E", "E_permuted", "constant"]
        if fam == "MultiSyn":
            tags += ["Cell2Vec", "Cell2Vec_permuted"]
        for fold in range(5):
            path = root / "fits" / f"cell_{fold}"
            with np.load(root / "splits" / f"cell_{fold}.npz") as z:
                fit, cal, r = (z[k] for k in ("fit", "cal", "held"))
                assert all(
                    not np.intersect1d(o[i], o[j]).size for i, j in [(fit, cal), (fit, r), (cal, r)]
                )
                assert np.array_equal(np.sort(np.r_[fit, cal, r]), np.arange(len(t)))
            data[f"cal{fold}"] = cal
            data[f"held{fold}"] = r
            with np.load(path / (full + "_permuted") / "context.npz") as z:
                alt = z["mapping"]
            checks = []
            for role in (cal, r):
                ids = np.unique(c[role])
                assert np.array_equal(np.sort(alt[ids]), ids) and np.all(ids != alt[ids])
                origin = dict(zip(c[role], o[role]))
                checks.append(sum(origin[i] == origin[alt[i]] for i in ids))
            for tag in [*tags, "zero_E", "swap_E"]:
                source = tag if tag in tags else full
                f = path / source
                receipt = json.loads((f / "receipt.json").read_text())
                assert receipt["job"]["condition"] == source and receipt["job"]["mode"] == "cell"
                dig = receipt.get("model_sha256") or receipt["files_sha256"]["model.npz"]
                if tag in tags:
                    for part in ("calibration", "predictions", "context"):
                        expected = (
                            receipt.get(part + "_sha256") or receipt["files_sha256"][part + ".npz"]
                        )
                        assert sha(f / (part + ".npz")) == expected
                    with np.load(f / "calibration.npz") as z:
                        origcal = z["score"].astype(float)
                        assert np.array_equal(cal, z["rows"])
                        assert np.array_equal(t[cal], z["target"].ravel())
                        thresh, incl = cutoff(fam, y[cal].astype(bool), origcal)
                    with np.load(f / "predictions.npz") as z:
                        assert np.array_equal(r, z["rows"]) and np.array_equal(
                            t[r], z["target"].ravel()
                        )
                        assert np.array_equal(c[r], z["cells"]) and np.array_equal(
                            g[r], z["groups"]
                        )
                        assert not incl and np.array_equal(z["score"] > thresh, z["decision"])
                        data[f"old_{fold}_{tag}"] = np.r_[origcal, z["score"].astype(float)]
                if tag in (full, "zero_E", "swap_E"):
                    with np.load(exact / f"{fam}_{fold}_{tag}.npz") as raw:
                        assert raw["sha"].item() == dig and raw["receipt"].item() == sha(
                            f / "receipt.json"
                        )
                        assert "reverse" not in raw.files and np.array_equal(
                            raw["rows"], np.r_[cal, r]
                        )
                        candidate = raw["forward"].astype(float)
                        if tag == full:
                            np.testing.assert_allclose(
                                candidate, data[f"old_{fold}_{tag}"], rtol=1.0e-5, atol=1.0e-4
                            )
                            data[f"old_{fold}_{tag}"] = candidate
                        else:
                            data[f"old_{fold}_{tag}"] = candidate
                with np.load(other / f"{fam}_{fold}_{tag}.npz") as z:
                    assert dig == z["sha"].item() and sha(f / "receipt.json") == z["receipt"].item()
                    assert np.array_equal(z["rows"], np.r_[cal, r]) and z["ncal"] == len(cal)
                    data[f"sym_{fold}_{tag}"] = (
                        z["forward"].astype(float) + z["reverse"].astype(float)
                    ) * 0.5
                    records.append(
                        dict(
                            model=fam,
                            fold=fold,
                            condition=tag,
                            checkpoint=source,
                            checkpoint_sha256=dig,
                            seed=receipt["job"]["seed"],
                            n_fit=len(fit),
                            n_cal=len(cal),
                            n_held=len(r),
                            assigned_same_origin_held=checks[1],
                            assigned_same_origin_cal=checks[0],
                            direct_max=float(z["direct_max"]),
                            cal_max=float(z["cal_max"]),
                        )
                    )
        np.savez_compressed(cache / (fam + ".npz"), **data, tags=np.asarray(tags))
    write(cache / "other_checks.csv", records)


def compute(cache, out):
    summary = []
    byfold = []
    for fam, (_, full) in PANELS.items():
        z = dict(np.load(cache / (fam + ".npz")))
        a, b, c, t, y, o = [z[k] for k in ("a", "b", "c", "t", "y", "o")]
        drugs = np.sort(np.c_[a, b], axis=1)
        pair = np.unique(drugs, axis=0, return_inverse=True)[1].ravel()
        assert np.isfinite(t).all() and set(np.unique(y)) == {0, 1}
        for mode, desc in [("old", "Native order"), ("sym", "Cached symmetric")]:
            tags = z["tags"].tolist()
            tags += ["zero_E", "swap_E"]
            cells = []
            scores = []
            dec = []
            locked = []
            rows = []
            w = []
            v = []
            for fold in range(5):
                cal, r = z[f"cal{fold}"], z[f"held{fold}"]
                table = np.column_stack([z[f"{mode}_{fold}_{tag}"] for tag in tags])
                cp, s = table[: len(cal)], table[len(cal) :]
                assert np.isfinite(table).all()
                thresholds = np.array([cutoff(fam, y[cal].astype(bool), p)[0] for p in cp.T])
                decisions = s > thresholds
                fixed = thresholds.copy()
                fixed[-2:] = fixed[0]
                locked.append(s > fixed)
                rows.append(r)
                dec.append(decisions)
                scores.append(s)
                u = unit_table(pair[r], c[r], o[r], y[r], s, drugs[r], a[r] > b[r], t[r])
                cells.append(dyads(u))

                def wc(gap):
                    ids, *_, win = comparisons(
                        (u["p"], u["o"], u["d"], u["y"], u["t"], u["s"]), gap
                    )
                    return (1.0 / np.bincount(ids)[ids]) @ win / len(np.unique(ids)), len(ids)

                means, nb = wc(None)
                cont, nc = wc(0) if fam == "UniSyn" else (np.full(len(tags), np.nan), 0)
                w.append(means)
                v.append(cont)
                for i, tag in enumerate(tags):
                    byfold.append(
                        dict(
                            model=fam,
                            fold=fold,
                            scoring=desc,
                            condition=tag,
                            n=len(r),
                            threshold=thresholds[i],
                            fixed_threshold=fixed[i],
                            binary=means[i],
                            n_binary=nb,
                            continuous=cont[i],
                            n_continuous=nc,
                        )
                    )
            order = np.concatenate(rows)
            assert np.array_equal(np.sort(order), np.arange(len(t)))
            fulls = np.vstack(scores)
            d = np.vstack(dec)
            d0 = np.vstack(locked)
            ev, _ = evaluate_panel(cells)
            for i, tag in enumerate(tags):
                f1, auc, ap = metrics(y[order], fulls[:, i], d[:, i])
                fixed = metrics(y[order], fulls[:, i], d0[:, i])[0]
                summary.append(
                    dict(
                        model=fam,
                        scoring=desc,
                        condition=tag,
                        intervention="E only at inference"
                        if tag in ("zero_E", "swap_E")
                        else "Retrained",
                        records=len(t),
                        active_lines=len(np.unique(c)),
                        origins=len(np.unique(o)),
                        macro_f1=f1,
                        locked_f1=fixed,
                        roc_auc=auc,
                        AP=ap,
                        rmse=float(np.sqrt(np.mean((fulls[:, i] - t[order]) ** 2)))
                        if fam == "UniSyn"
                        else np.nan,
                        binary=np.mean(w, axis=0)[i],
                        continuous=np.mean(v, axis=0)[i],
                        **{
                            k: ev[k][i]
                            for k in (
                                "recovery",
                                "expectation",
                                "excess",
                                "false_rate",
                                "changed",
                                "stable",
                                "change_detected",
                                "tie_rate",
                            )
                        },
                    )
                )
    write(out / "other_modalities.csv", summary)
    write(out / "other_folds.csv", byfold)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prepare", nargs=3, type=Path, metavar=("BASE", "OTHER_FORWARD", "EXACT"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.prepare:
        prepare(*a.prepare, a.cache)
    compute(a.cache, a.out)
