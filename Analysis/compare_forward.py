"""Sensitivity to graph batching and drug order at fixed model weights.

For each scoring protocol reselect the threshold using only its own calibration
scores. Score the same rows as in the original analysis. Training is unchanged.
"""

import argparse, json
from pathlib import Path
import numpy as np
from anchored_predictions import load_neural, snapshot, indices, cutoff, rank_averages
from order_audit import dyads, unit_table, evaluate_panel
from pooled import metrics, SCENARIOS
from reversals import RUNS, write
from score_components import summarise, ARMS

VERSIONS = ["Original", "Cached ordered", "Cached symmetric"]


def run(root, forward, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    diagnostics = []
    audit = []
    for model in ("UniSyn", "MultiSyn"):
        folder = snapshot(root, model)
        with np.load(folder / "evaluation_data.npz") as z:
            d = dict(z)
        pair = indices(np.sort(np.c_[d["da"], d["db"]], axis=1))
        cell = d["ci"]
        origin = indices(d["cell_groups"])[cell]
        drug = np.sort(indices(d["drug_groups"])[np.column_stack([d["da"], d["db"]])], axis=1)
        reg = model == "UniSyn"
        t = d["target"].ravel().astype(float)
        y = t > 10 if reg else t.astype(bool)
        jobs = json.loads((folder / "gate.json").read_text())["jobs"]
        assert len(jobs) == 45
        for sd in RUNS:
            tables = []
            pooled = {k: [] for k in SCENARIOS}
            ranks = []
            for f in range(5):
                with np.load(folder / f"splits/cold_{f}.npz") as z:
                    split = dict(z)
                cal, held = split["cal"], split["held"]
                rows = np.r_[cal, held]
                assert np.array_equal(
                    np.sort(held), np.sort(np.concatenate([split[k] for k in SCENARIOS]))
                )
                native, decisions = load_neural(folder, model, f, cal, held, sd)
                columns = []
                dec = []
                for i, arm in enumerate(("E", "constant", "E_permuted")):
                    (e,) = [
                        a
                        for a in jobs
                        if a["job"]["condition"] == arm
                        and a["job"]["schedule"] == sd
                        and a["job"]["fold"] == f
                    ]
                    j = e["job"]
                    with np.load(forward / model / (j["request_id"] + ".npz")) as z:
                        assert (
                            np.array_equal(z["rows"], rows)
                            and int(z["ncal"]) == len(cal)
                            and str(z["sha"]) == e["model_sha256"]
                        )
                        a, b = z["forward"].astype(float), z["reverse"].astype(float)
                        error = np.abs(a - native[i])
                        dist = np.abs(a - b)
                        audit.append(
                            dict(
                                model=model,
                                schedule=sd,
                                fold=f,
                                condition=ARMS[i],
                                backend=e["backend"],
                                unique_keys=int(z["n_keys"]),
                                max_cal_error=float(z["cal_max"]),
                                max_cache_error=float(z["direct_max"]),
                                max_original_change=error.max(),
                                mean_original_change=error.mean(),
                                mean_swap=dist.mean(),
                                max_swap=dist.max(),
                            )
                        )
                    for version, pred in zip(VERSIONS, (native[i], a, (a + b) * 0.5)):
                        c, inc = cutoff(model, y[cal], pred[: len(cal)])
                        score = pred[len(cal) :]
                        flag = score >= c if inc else score > c
                        if version == "Original":
                            assert np.array_equal(decisions[i], flag)
                        if version == "Cached symmetric" and arm == "constant":
                            order = np.argsort(pair[held])
                            assert np.all(
                                np.diff(score[order])[np.diff(pair[held][order]) == 0] == 0
                            )
                        columns.append(score)
                        dec.append(flag)
                score = np.column_stack(columns)
                decisions = np.column_stack(dec)
                for k in SCENARIOS:
                    q = split[k]
                    ix = np.argsort(held)
                    ix = ix[np.searchsorted(held[ix], q)]
                    assert np.array_equal(held[ix], q)
                    pooled[k].append((t[q], y[q], score[ix], decisions[ix]))
                    if k == SCENARIOS[0]:
                        u = unit_table(
                            pair[q],
                            cell[q],
                            origin[q],
                            y[q],
                            score[ix],
                            drug[q],
                            d["da"][q] > d["db"][q],
                            t[q],
                        )
                        tables.append(dyads(u))
                        ranks.append(
                            rank_averages(pair[q], cell[q], origin[q], y[q], t[q], score[ix], reg)
                        )
            rates, _ = evaluate_panel(tables)
            binary, cont = np.mean(ranks, axis=0)
            for i, arm in enumerate(ARMS):
                for v, version in enumerate(VERSIONS):
                    n = 3 * i + v
                    z = dict(model=model, schedule=sd, condition=arm, scoring=version)
                    diagnostics.append(
                        dict(
                            **z,
                            binary=binary[n],
                            continuous=cont[n],
                            **{
                                k: rates[k][n]
                                for k in [
                                    "recovery",
                                    "expectation",
                                    "excess",
                                    "change_detected",
                                    "false_rate",
                                    "decisive_fraction",
                                ]
                            },
                        )
                    )
                    if v == 2 and i == 1:
                        assert (
                            abs(binary[n] - 0.5) < 1.0e-10
                            and rates["recovery"][n] == 0
                            and rates["decisive_fraction"][n] == 0
                        )
                        if reg:
                            assert abs(cont[n] - 0.5) < 1.0e-10
                    for k, lb in pooled.items():
                        obs, labels, pred, de = map(np.concatenate, zip(*lb))
                        f1, auc, ap = metrics(labels.astype(int), pred[:, n], de[:, n].astype(int))
                        records.append(
                            dict(
                                **z,
                                setting=k,
                                rows=len(obs),
                                macro_f1=f1,
                                roc_auc=auc,
                                AP=ap,
                                rmse=np.sqrt(np.mean((obs - pred[:, n]) ** 2)),
                            )
                        )
            print(model, sd, "OK", flush=True)
    write(out / "checkpoint_audit.csv", audit)
    write(out / "forward_schedule.csv", records)
    write(out / "forward_order_schedule.csv", diagnostics)
    write(
        out / "forward.csv",
        summarise(
            records, ("model", "condition", "scoring", "setting", "rows"), list(records[0])[6:]
        ),
    )
    write(
        out / "forward_order.csv",
        summarise(diagnostics, ("model", "condition", "scoring"), list(diagnostics[0])[4:]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "forward", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
