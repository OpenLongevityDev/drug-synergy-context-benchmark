"""Recompute the benchmark from the private score-level data bundle.

Python 3.13, dependencies from requirements.txt. No GPU or network is needed.
Run this script with DATA_DIR, a fresh OUTPUT_DIR, and the matching XLSX.
This does not rerun training or licensing-dependent raw-source acquisition.
"""

import argparse, csv, hashlib, os, subprocess, sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from anchored_predictions import snapshot
from within import REGRESSORS
from reversals import MODELS
from splits import rotations
from pair_history import predict


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_inputs(root):
    snap = root / "panels"
    with (root / "training_states.csv").open() as fp:
        jobs = list(csv.DictReader(fp))
    assert len(jobs) == 1440
    assert len({(j["model"], j["request_id"]) for j in jobs}) == 1440
    assert (
        len(
            {
                (
                    j["model"],
                    j["fold"],
                    j["schedule"],
                    j["condition"],
                    j["variant"],
                    j["space"],
                    j["drug_space"],
                )
                for j in jobs
            }
        )
        == 1440
    )
    counts = 0
    for family in dict.fromkeys(m.split("-")[0] for m in MODELS):
        folder = snapshot(snap, family)
        with np.load(folder / "evaluation_data.npz") as z:
            d = dict(z)
        reg = family in REGRESSORS
        for f, split in enumerate(rotations(d)):
            src = folder / "splits" / f"cold_{f}.npz"
            with np.load(src) as z:
                assert set(z.files) == set(split)
                for k, v in split.items():
                    np.testing.assert_equal(z[k], v)
            records = [r for r in jobs if r["model"] == family and int(r["fold"]) == f]
            assert len(records) == {"DeepDDS": 18, "CCSynergy": 225}.get(family, 9)
            assert all(j["split_sha256"] == digest(src) for j in records)
            p = predict(d, split, not reg)
            for tag in (
                [None]
                if family in ("MARSY", "CCSynergy", "TranSynergy")
                else ["GCN", "GAT"]
                if family == "DeepDDS"
                else ["native"]
            ):
                path = (
                    folder
                    / "predictions"
                    / f"{tag + '_' if tag else ''}Pair-CAL_deterministic_{f}.npz"
                )
                with np.load(path) as z:
                    rows = z["rows"]
                    perm = np.argsort(p["rows"])
                    ix = perm[np.searchsorted(p["rows"][perm], rows)]
                    assert len(rows) == len(ix) == len(p["rows"])
                    for field in ("rows", "decision"):
                        np.testing.assert_array_equal(p[field][ix], z[field])
                    np.testing.assert_allclose(p["score"][ix], z["score"], rtol=0, atol=1.0e-12)
                counts += 1
    assert counts == 40
    print(
        "35 split and assignment files, 1,440 fit records and 40 held-out pair baselines checked.",
        flush=True,
    )


def execute(root, out, book, stage):
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    snap = root / "panels"
    arc = out / "archive"
    cache = out / "corrections"
    script = Path(__file__).resolve().parent

    def step(name, *args, capture=None):
        print("Running", name, *[str(x) for x in args], flush=True)
        cmd = [sys.executable, "-B", str(script / (name + ".py"))] + [str(x) for x in args]
        if capture:
            with (out / capture).open("w") as stream:
                subprocess.run(cmd, check=True, stdout=stream)
        else:
            subprocess.run(cmd, check=True)

    out.mkdir(exist_ok=True, parents=True)
    if stage in ("all", "primary"):
        if arc.exists():
            raise FileExistsError("Use a new output directory to avoid mixing analyses.")
        validate_inputs(root)
        step("prepare_replay", snap, arc)
        step("pooled", arc, out)
        step("reversals", arc, out)
        step("reversals", arc, out, "--same-order", snap)
        step("influence", arc, snap, out)
        step("reassign", arc, out)
        step("organoid_stats", root / "organoid.csv", capture="organoid_results.json")
        step("residual", root / "common", out)
        step("within", arc, out, "--draws", 5000)
        step("verify", book, out, "--secondary")
        step("benchmark_checks", snap, arc, book, out)
        step("support_checks", root, book, out)
    if stage in ("all", "extended"):
        if not (arc / "snapshot_hashes.json").is_file():
            raise ValueError("Run the primary stage first.")
        step("score_components", arc, out)
        step("auc_diagnostic", arc, out)
        step("anchored_predictions", snap, root / "profiles", out, "--cache", cache)
        step("anchor_intervals", snap, cache, out)
        step("frequency_correction", snap, arc, out)
        step("centre_calibration", snap, cache, out)
        step("order_audit", arc, out)
        step("match_strata", snap, arc, root / "proxies.npz", out)
        step("match_assignments", snap, arc, root / "grid", out)
        step("compare_forward", snap, root / "forward", out)
        step("other_inputs", root / "extra", out)
        step("representations", root / "pilot", out)
        step("representations", root / "pilot", out, "--forward", root / "modalities")
        step(
            "overlap",
            snap,
            root / "lines.csv",
            root / "registry.tsv",
            root / "uni.json",
            root / "multi.json",
            out,
        )
        q = root / "scaffold"
        step(
            "common_checks",
            q / "inputs",
            q / "split_audits.json",
            q / "identity.json",
            q / "c2",
            q / "c3",
            root / "common/holm.csv",
            root / "common",
            out,
        )
        import block_stability

        block_stability.report(block_stability.read_panel(root / "blocks.csv.gz"), out)
        step("panel_checks", root, arc, out)
        step("report_tables", out, book, "--organoids", root / "organoid.csv")
        step("audit_workbook", book)
    print("Replay checks complete:", stage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out", "workbook"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--stage", choices=["all", "primary", "extended"], default="all")
    o = parser.parse_args()
    execute(o.data.resolve(), o.out.resolve(), o.workbook.resolve(), o.stage)
