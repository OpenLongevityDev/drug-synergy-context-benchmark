"""Convert two accepted evaluation snapshot layouts to local, outcome-bearing replay arrays."""

from pathlib import Path
import argparse, hashlib, json
import numpy as np

from reversals import MODELS, ARMS, RUNS
from splits import SETTINGS as SCENARIOS
from within import REGRESSORS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source, output):
    output.mkdir(exist_ok=False, parents=True)
    (output / "enrichment").mkdir()
    (output / "order").mkdir()
    records = {}
    for model in MODELS:
        family, _, variant = model.partition("-")
        early = family in {"CCSynergy", "MARSY", "TranSynergy"}
        root = (
            source
            / ("2026-12-03-native-cold" if early else "2026-12-14-final")
            / family
            / "snapshot"
        )
        digest = json.loads((root / "score_acceptance.json").read_text())
        assert digest["status"] == "PASS_POINT_READOUT"
        meta = root / "evaluation_data.npz"
        records[str(meta.relative_to(source))] = sha(meta)
        with np.load(meta, allow_pickle=False) as m:
            t = m["target"]
            t = t[:, 0] if t.ndim == 2 else t
            labels = (t > 10).astype(int) if model in REGRESSORS else t
            connectivity = np.unique(m["drug_groups"], return_inverse=True)[1].ravel()
            reverse = m["da"] > m["db"]
            pair = np.sort(np.column_stack((m["da"], m["db"])), axis=1)
            drugs = np.sort(connectivity[pair], axis=1)
            _, pid = np.unique(pair, axis=0, return_inverse=True)
            pid = pid.ravel()
            ci = m["ci"].astype(int)
            _, origin = np.unique(m["cell_groups"][ci], return_inverse=True)
            origin = origin.ravel()
        for fold in range(5):
            fn = root / "splits" / f"cold_{fold}.npz"
            records[str(fn.relative_to(source))] = sha(fn)
            with np.load(fn) as split:
                parts = [split[k] for k in SCENARIOS]
                rows = np.concatenate(parts)
                train = split["fit"]
                assert np.array_equal(np.sort(rows), np.sort(split["held"]))
                assert len(np.unique(rows)) == len(rows) and not len(np.intersect1d(rows, train))
            n = len(rows)
            assert np.isin(labels[rows], [0, 1]).all() and np.isfinite(t[rows]).all()
            scores = []
            decisions = []
            for arm in ARMS:
                for run in RUNS if arm != "Pair-CAL" else ["deterministic"]:
                    prefix = "" if early else (variant or "native") + "_"
                    file = f"predictions/{prefix}{arm}_{run}_{fold}.npz"
                    path = root / file
                    h = sha(path)
                    assert h == digest["files"][file]
                    records[str(path.relative_to(source))] = h
                    with np.load(path, allow_pickle=False) as z:
                        keys = z["rows"]
                        idx = np.argsort(keys)
                        ix = idx[np.searchsorted(keys[idx], rows)]
                        assert len(keys) == n and np.array_equal(keys[ix], rows)
                        scores.append(z["score"][ix].reshape(n))
                        decisions.append(z["decision"][ix].reshape(n))
            assert np.isfinite(scores).all() and np.isin(decisions, [0, 1]).all()
            arr = dict(
                scenario=np.repeat(np.arange(5, dtype="u1"), list(map(len, parts))),
                y=labels[rows].astype("u1"),
                pair=pid[rows].astype("i4"),
                cell=ci[rows].astype("i4"),
                origin=origin[rows].astype("i4"),
                seen=np.isin(pid[rows], np.unique(pid[train])),
                scores=np.array(scores, dtype="f8"),
                decisions=np.array(decisions, dtype="u1"),
            )
            name = f"{model}_{fold}.npz"
            np.savez_compressed(output / name, **arr)
            main = parts[0]
            np.savez_compressed(
                output / "enrichment" / name,
                target=t[main].astype(float),
                drugs=drugs[main].astype("i4"),
            )
            np.save(
                output / "order" / f"{model}_{fold}.npy",
                reverse[main].astype("u1"),
                allow_pickle=False,
            )
        print(model, "verified and exported", flush=True)
    (output / "snapshot_hashes.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path, help="A new, private output directory")
    args = ap.parse_args()
    export(args.source, args.output)
