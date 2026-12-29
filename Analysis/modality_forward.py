"""Fixed-padding order sensitivity for the separate 155-fit pilot.
Uses state_score.multi() and an unmodified pilot runtime in its native environment.
"""

from pathlib import Path
import argparse, sys, gc
from state_score import multi, canonical
import numpy as np


def run(root, out):
    sys.path.insert(0, str(root / "source"))
    import runtime as m

    assert m.P == root / "prepared"
    pins = m.pins()
    d = m.load(m.P / "dataset.npz")
    out.mkdir(exist_ok=True, parents=True)
    jobs = m.read(m.P / "jobs.json")
    assert len(jobs) == 155
    graphs = m.native.decode_graphs(m.load(m.P / "graphs.npz"), len(d["drug_names"]), "cuda")
    for j in jobs:
        dest = out / (str(j["id"]) + ".npz")
        if dest.exists():
            continue
        fam = j["condition"]
        f = j["fold"]
        a = m.folder(j)
        r = m.read(a / "receipt.json")
        assert r["status"] == "COMPLETE" and r["job"]["condition"] == fam and r["job"]["fold"] == f
        assert r["pins"]["input_contract"] == pins["input_contract"]
        for k in ("model.pt", "predictions.npz", "calibration.npz"):
            assert m.sha(a / k) == r["files_sha256"][k]
        x, c = m.context(m.load(m.P / f"features/cell_{f}.npz"), fam)
        assert not c.any()
        if fam == "RNA-free":
            assert not x.any()
        split = m.load(m.P / f"splits/cell_{f}.npz")
        rows = np.r_[split["cal"], split["held"]]
        n = len(split["cal"])
        torch, net = m.model(j["seed"], "cuda")
        m.restore(torch, net, a / "model.pt")
        net.eval()
        with torch.no_grad():
            k = min(n, m.cfg["batch_size"])
            check = m.predict(torch, net, graphs, d, x, c, rows[:k], "cuda")
            orig = m.load(a / "calibration.npz")
            assert np.array_equal(rows[:n], orig["rows"])
            delta = np.max(np.abs(check - orig["score"][:k]))
            np.testing.assert_allclose(check, orig["score"][:k], atol=2.0e-5, rtol=2.0e-5)
            keys, idx, sw = canonical(d["inputs"][rows], fam == "RNA-free")
            p, q, error = multi(torch, net, graphs, x, c, keys)
            forward = np.where(sw, q[idx], p[idx])
            reverse = np.where(sw, p[idx], q[idx])
        np.savez_compressed(
            dest,
            rows=rows,
            ncal=n,
            forward=forward,
            reverse=reverse,
            max_cal=delta,
            max_direct=error,
            condition=fam,
            fold=f,
            sha=r["files_sha256"]["model.pt"],
        )
        print(j["id"], f, fam, delta, error, flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
