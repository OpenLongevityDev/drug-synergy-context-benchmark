"""Re-score the fixed matched-expression fits on a complete primary query grid.

Pass an archived native directory, the original MatchMaker gate, the output
directory and one job number. This code needs the original TF 2.15 environment.
No test responses enter the prediction. The grid supplies counterfactual
profile assignments only. Outcomes are still evaluated on measured cells.
"""

import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np


def run(root, gate, dest, job_id):
    records = json.loads(gate.read_text())["jobs"]
    (e,) = [a for a in records if a["job"]["id"] == job_id]
    j = e["job"]
    assert j["condition"] == "E" and j["model"] == "MatchMaker" and j["mode"] == "cold"
    src = root / "source" / "MatchMaker"
    sys.path.insert(0, str(src))
    import common as m

    assert Path(m.__file__).resolve().parent == src.resolve()
    folder = root / "run" / "MatchMaker" / "fits" / j["request_id"]
    assert m.sha(folder / "receipt.json") == e["receipt_sha256"]
    assert m.sha(folder / "model.npz") == e["model_sha256"]
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["job"] == j and receipt["status"] == "PASS" and m.verify() == receipt["freeze"]
    path = src / j["split"]
    assert m.sha(path) == j["split_sha256"]
    split = m.load(path)
    b, d, tf, drugs, x, build, sequence, predict = m.backend(j["schedule"], split)
    tf.config.experimental.enable_tensor_float_32_execution(receipt["TF32_enabled"])
    net = build(j["schedule"] + j["fold"])
    assert (
        hashlib.sha256(b"".join(v.tobytes() for v in net.get_weights())).hexdigest()
        == receipt["initial_weights_sha256"]
    )
    assert np.array_equal(x, m.load(folder / "context.npz")["expression"])
    schema = json.loads((folder / "schema.json").read_text())
    state = m.load(folder / "model.npz")
    net.set_weights([state[q["key"]] for q in schema])
    del state
    cal = m.load(folder / "calibration.npz")
    assert np.array_equal(cal["rows"], split["cal"])
    native = predict(net, cal["rows"][:512], x).ravel()
    np.testing.assert_allclose(
        native, cal["score"].ravel()[: len(native)], rtol=2.0e-5, atol=2.0e-4
    )
    q = split["unseen_cell_seen_drugs"]
    drugs_used = np.sort(np.c_[d["da"][q], d["db"][q]], axis=1)
    pairs = np.unique(drugs_used, axis=0)
    cells = np.unique(d["ci"][q])
    assert np.array_equal(cells, np.sort(split["profile_permutation"][cells]))
    scores = []
    n = len(pairs) * len(cells)
    for start in range(0, n, 512):
        positions = np.arange(start, min(start + 512, n))
        indices = pairs[positions // len(cells)]
        context = x[cells[positions % len(cells)]]
        a = [np.c_[drugs[k], context] for k in indices.T]
        score = (net(a, training=False).numpy() + net(a[::-1], training=False).numpy()) / 2
        scores.append(score.ravel())
    out = np.concatenate(scores).reshape(len(pairs), len(cells))
    assert np.isfinite(out).all()
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / (j["request_id"] + ".npz")
    np.savez_compressed(file, pairs=pairs, cells=cells, scores=out, sha=e["model_sha256"])
    print(j["id"], j["fold"], j["schedule"], out.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "gate", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("job_id", type=int)
    run(**vars(p.parse_args()))
