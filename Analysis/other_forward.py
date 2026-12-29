"""Fixed-weight checks with the other cellular modalities held constant.
Only the two earlier cell-only panels. Never refits a model or selects on test.
Run in the corresponding model environment with its own archived common.py.
"""

import argparse, gc, sys, os
from pathlib import Path
import numpy as np
from state_score import sha, canonical, multi, uni


def run(family, source, run, out, exact=False):
    sys.path.insert(0, str(source))
    import common as m

    assert Path(m.__file__).resolve().parent == source.resolve()
    ismulti = family == "MultiSyn"
    full = "E_Cell2Vec" if ismulti else "full_aligned"
    conditions = [full, full + "_permuted", "E", "E_permuted", "constant"]
    if ismulti:
        conditions += ["Cell2Vec", "Cell2Vec_permuted"]
    if exact:
        conditions = [full]
    cfg = m.read(source / "protocol.json")
    dataset = m.load(run / "dataset.npz")
    del dataset["target"]
    graphs = m.load(run / "graphs.npz")
    if ismulti:
        torch, _, _ = m.backend("cuda")
        graphs = m.decode_graphs(graphs, len(dataset["drug_names"]), "cuda")
    else:
        torch, _, _ = m.backend()
    out.mkdir(exist_ok=True, parents=True)
    for f in range(5):
        path = run / "fits" / f"cell_{f}"
        split = m.load(run / "splits" / f"cell_{f}.npz")
        rows = np.r_[split["cal"], split["held"]]
        n = len(split["cal"])
        alt = m.load(path / (full + "_permuted") / "context.npz")["mapping"]
        for k in ("cal", "held", "fit"):
            lines = np.unique(dataset["inputs"][split[k], 2])
            assert np.array_equal(np.sort(alt[lines]), lines) and np.all(alt[lines] != lines)
        for condition in conditions:
            folder = path / condition
            rec = m.read(folder / "receipt.json")
            job = rec["job"]
            assert job["mode"] == "cell" and job["fold"] == f and job["condition"] == condition
            expected = rec.get("model_sha256") or rec["files_sha256"]["model.npz"]
            assert sha(folder / "model.npz") == expected
            for file in ("context", "state_schema", "calibration", "predictions"):
                assert sha(
                    folder / (file + ".npz" if file != "state_schema" else file + ".json")
                ) == (
                    rec.get(file + "_sha256")
                    or rec["files_sha256"][
                        file + ".npz" if file != "state_schema" else file + ".json"
                    ]
                )
            schema = m.read(folder / "state_schema.json")
            state = m.load(folder / "model.npz")
            assert set(state) == {j["key"] for j in schema}
            if ismulti:
                orig, c, mapping = m.context(dataset, split, job, cfg)
            else:
                orig, mu, nv, mapping = m.cell_context(dataset, split, job, cfg)
            assert np.array_equal(mapping, m.load(folder / "context.npz")["mapping"])
            if condition == full:
                assert np.array_equal(orig, dataset["E"])
                if ismulti:
                    assert c.any() and np.array_equal(c, dataset["Cell2Vec"])
                else:
                    assert (
                        mu.any()
                        and nv.any()
                        and np.array_equal(mu, dataset["mutation_aligned"])
                        and np.array_equal(nv, dataset["CNV_aligned"])
                    )
            for mode in ["original", "zero_E", "swap_E"] if condition == full else ["original"]:
                tag = condition if mode == "original" else mode
                dst = out / f"{family}_{f}_{tag}.npz"
                if dst.exists():
                    with np.load(dst) as zz:
                        assert ("reverse" not in zz.files) == exact
                        assert zz["sha"].item() == expected and np.array_equal(zz["rows"], rows)
                    continue
                e = (
                    orig
                    if mode == "original"
                    else orig[alt]
                    if mode == "swap_E"
                    else np.zeros_like(orig)
                )
                if ismulti:
                    _, net = m.model(job["seed"], "cuda")
                else:
                    _, net, reverse = m.model(dataset, graphs, e, mu, nv, job["seed"])
                net.eval()
                net.load_state_dict(
                    {j["name"]: torch.from_numpy(state[j["key"]]) for j in schema}, strict=True
                )
                errcal = np.nan
                with torch.no_grad():
                    first = rows[: 128 if ismulti else 64]
                    if mode == "original":
                        replay = (
                            m.predict(torch, net, graphs, dataset, e, c, first, "cuda")
                            if ismulti
                            else net(
                                reverse, torch.as_tensor(dataset["inputs"][first], device="cuda")
                            )[2][:, 0]
                            .cpu()
                            .numpy()
                        )
                        ref = m.load(folder / "calibration.npz")
                        np.testing.assert_array_equal(first, ref["rows"][: len(first)])
                        y = ref["score"][: len(first)]
                        errcal = float(np.max(abs(replay - y)))
                        np.testing.assert_allclose(replay, y, rtol=1.0e-5, atol=1.0e-4)
                    if exact:

                        def predict(rr, network):
                            if ismulti:
                                return m.predict(torch, network, graphs, dataset, e, c, rr, "cuda")
                            return np.concatenate(
                                [
                                    network(
                                        reverse,
                                        torch.tensor(
                                            dataset["inputs"][rr[i : i + 64]], device="cuda"
                                        ),
                                    )[2][:, 0]
                                    .float()
                                    .cpu()
                                    .numpy()
                                    for i in range(0, len(rr), 64)
                                ]
                            )

                        fwd = np.concatenate(
                            [predict(split[role], net) for role in ("cal", "held")]
                        )
                        direct = np.nan
                        if mode == "original":
                            old = np.concatenate(
                                [
                                    m.load(folder / (k + ".npz"))["score"]
                                    for k in ("calibration", "predictions")
                                ]
                            )
                            direct = float(np.max(abs(fwd - old)))
                            np.testing.assert_allclose(fwd, old, rtol=1.0e-5, atol=1.0e-4)
                        keys = rows
                    else:
                        keys, ix, swap = canonical(dataset["inputs"][rows], condition == "constant")
                        if ismulti:
                            a, b, direct = multi(torch, net, graphs, e, c, keys)
                        else:
                            a, b, direct = uni(torch, net, reverse, keys)
                        fwd = np.where(swap, b[ix], a[ix])
                        rev = np.where(swap, a[ix], b[ix])
                assert (
                    np.isfinite(fwd).all()
                    and (exact or np.isfinite(rev).all())
                    and sha(folder / "model.npz") == expected
                )
                tmp = dst.with_suffix(".partial")
                with open(tmp, "wb") as fp:
                    np.savez_compressed(
                        fp,
                        rows=rows,
                        ncal=n,
                        forward=fwd,
                        sha=expected,
                        **({} if exact else {"reverse": rev}),
                        receipt=sha(folder / "receipt.json"),
                        direct_max=direct,
                        cal_max=errcal,
                        unique=len(keys),
                    )
                os.replace(tmp, dst)
                print(dst.name, errcal, direct, flush=True)
                del net
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--exact",
        action="store_true",
        help="Use matched states in their original batches with no caching or order averaging. Use a separate output directory.",
    )
    p.add_argument("family", choices=["UniSyn", "MultiSyn"])
    for k in ["source", "run", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.family, a.source, a.run, a.out, a.exact)
