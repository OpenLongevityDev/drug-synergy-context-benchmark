"""Re-score frozen UniSyn and MultiSyn states, without fitting or modifying weights.

The model-specific common.py file and its original frozen inputs are required.
The output contains row IDs and continuous scores only. Both orders share a
cached representation of each graph. Evaluate each distinct input only once.
"""

import argparse, json, os, sys, types, time, hashlib, gc
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def canonical(inputs, constant):
    a = inputs.copy()
    a[:, :2] = np.sort(a[:, :2], axis=1)
    if constant:
        a[:, 2] = 0
    key, rev = np.unique(a, axis=0, return_inverse=True)
    return key, rev.ravel(), inputs[:, 0] > inputs[:, 1]


def multi(torch, net, graphs, e, c, keys):
    import dgl
    import torch.nn.functional as F

    maxlen = {k: max(g.num_nodes(k) for g in graphs) for k in ("a", "p")}
    previous = net.readout.split_batch

    def fixed(self, bg, ntype, field, device):
        z = previous(bg, ntype, field, device)
        pad = maxlen[ntype] - z.shape[1]
        assert pad >= 0
        return F.pad(z, (0, 0, 0, pad))

    net.readout.split_batch = types.MethodType(fixed, net.readout)
    # A one-graph batch makes message passing independent of all other drugs.
    emb = {}
    for i in np.unique(keys[:, :2]):
        graph = dgl.batch([graphs[i]])
        net.init_feature(graph)
        net.mp(graph)
        emb[int(i)] = net.readout(graph, "h")
    bank = torch.cat([emb.get(i, next(iter(emb.values()))) for i in range(len(graphs))])
    ee = torch.tensor(e, device="cuda")
    cc = torch.tensor(c, device="cuda")
    cells = net.reduction(torch.cat((F.normalize(ee, 2, 1), F.normalize(cc, 2, 1)), 1))

    def scores(x):
        a, b, cell = torch.as_tensor(x, device="cuda").T
        features = F.normalize(torch.cat((bank[a], bank[b], cells[cell]), 1), 2, 1)
        return torch.softmax(net.pred(features), 1)[:, 1].cpu().numpy()

    a, b = [
        np.concatenate([scores(x[:, order]) for x in chunks(keys, 256)])
        for order in [[0, 1, 2], [1, 0, 2]]
    ]
    # Compare against full one-graph forwards at fixed padding.
    err = []
    for j in np.linspace(0, len(keys) - 1, 4, dtype=int):
        for order, target in (([0, 1], a), ([1, 0], b)):
            i = keys[j, 2]

            def side(q):
                return types.SimpleNamespace(
                    graph=[graphs[keys[j, q]]], cell1=ee[[i]], cell2=cc[[i]]
                )

            y = torch.softmax(net(side(order[0]), side(order[1])), 1)[0, 1].item()
            err.append(abs(float(target[j]) - y))
    assert max(err) < 2.0e-5, max(err)
    return a, b, max(err)


def uni(torch, net, reverse, keys):
    view = net.model_View1_A
    # In evaluation mode the GNN has one graph-specific output per unique drug.
    ids = np.unique(keys[:, :2])
    drug_bank = {
        id(view.drug_gra[reverse[int(k)]]): view.GNN_drug([view.drug_gra[reverse[int(k)]]])
        for k in ids
    }
    old = view.GNN_drug.forward
    view.GNN_drug.forward = lambda graphs: torch.cat([drug_bank[id(g)] for g in graphs])
    dc, rev = np.unique(np.vstack([keys[:, [0, 2]], keys[:, [1, 2]]]), axis=0, return_inverse=True)
    bank = torch.cat([view(reverse, torch.as_tensor(u, device="cuda"))[0] for u in chunks(dc, 256)])
    view.GNN_drug.forward = old
    i, j = torch.as_tensor(rev.reshape(2, -1), device="cuda")

    def scores(x, y):
        return (
            torch.cat(
                [
                    net.synergy_predictor(torch.cat((bank[x[q]], bank[y[q]]), 1))[:, 0]
                    for q in chunks(np.arange(len(x)), 256)
                ]
            )
            .cpu()
            .numpy()
        )

    a, b = scores(i, j), scores(j, i)
    check = np.linspace(0, len(keys) - 1, min(len(keys), 32), dtype=int)
    err = []
    for order, score in (([0, 1, 2], a), ([1, 0, 2], b)):
        direct = (
            net(reverse, torch.as_tensor(keys[check][:, order], device="cuda"))[2][:, 0]
            .cpu()
            .numpy()
        )
        err.append(float(np.max(np.abs(direct - score[check]))))
        np.testing.assert_allclose(direct, score[check], rtol=3.0e-5, atol=5.0e-4)
    return a, b, max(err)


def evaluate(m, root, entry, out, dataset, graphs):
    import torch

    start = time.monotonic()
    job = entry["job"]
    fam = job["model"]
    assert fam in ("UniSyn", "MultiSyn") and job["mode"] == "cold"
    dest = out / (job["request_id"] + ".npz")
    folder = root / "run" / fam / "fits" / job["request_id"]
    assert sha(folder / "receipt.json") == entry["receipt_sha256"]
    assert sha(folder / "model.npz") == entry["model_sha256"]
    split_path = root / "run" / fam / "splits" / f"cold_{job['fold']}.npz"
    assert sha(split_path) == job["split_sha256"]
    split = m.load(split_path)
    config = m.read(m.H / "protocol.json")
    multi_flag = fam == "MultiSyn"
    if multi_flag:
        e, c, mapping = m.context(dataset, split, job, config)
        assert not c.any()
        _, net = m.model(job["seed"], "cuda")
    else:
        e, mu, cnv, mapping = m.cell_context(dataset, split, job, config)
        assert not mu.any() and not cnv.any()
        _, net, reverse = m.model(dataset, graphs, e, mu, cnv, job["seed"])
    assert np.array_equal(mapping, m.load(folder / "context.npz")["mapping"])
    if job["condition"] == "constant":
        assert not e.any()
    net.eval()
    schema = m.read(folder / "state_schema.json")
    state = m.load(folder / "model.npz")
    assert set(state) == {j["key"] for j in schema}
    net.load_state_dict({j["name"]: torch.from_numpy(state[j["key"]]) for j in schema}, strict=True)
    n0 = len(split["cal"])
    rows = np.r_[split["cal"], split["held"]]
    with torch.no_grad():
        # Check the restored checkpoint against the first original CAL batch.
        first = rows[: 128 if multi_flag else 64]
        if multi_flag:
            replay = m.predict(torch, net, graphs, dataset, e, c, first, "cuda")
        else:
            replay = (
                net(reverse, torch.as_tensor(dataset["inputs"][first], device="cuda"))[2][:, 0]
                .cpu()
                .numpy()
            )
        ref = m.load(folder / "calibration.npz")
        assert np.array_equal(first, ref["rows"][: len(first)])
        delta = np.max(np.abs(replay - ref["score"][: len(first)]))
        np.testing.assert_allclose(replay, ref["score"][: len(first)], rtol=1.0e-5, atol=1.0e-4)
        inputs = dataset["inputs"][rows]
        keys, idx, swap = canonical(inputs, job["condition"] == "constant")
        if multi_flag:
            a, b, err = multi(torch, net, graphs, e, c, keys)
        else:
            a, b, err = uni(torch, net, reverse, keys)
        forward = np.where(swap, b[idx], a[idx])
        reverse_order = np.where(swap, a[idx], b[idx])
    assert np.isfinite(forward).all() and np.isfinite(reverse_order).all()
    assert sha(folder / "model.npz") == entry["model_sha256"]
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            rows=rows,
            ncal=n0,
            forward=forward,
            reverse=reverse_order,
            cal_max=delta,
            direct_max=err,
            n_keys=len(keys),
            sha=entry["model_sha256"],
        )
    os.replace(tmp, dest)
    print(
        fam,
        job["id"],
        job["condition"],
        job["fold"],
        len(keys),
        round(time.monotonic() - start, 2),
        float(delta),
        err,
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path)
    p.add_argument("gate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    opts = p.parse_args()
    entries = json.loads(opts.gate.read_text())["jobs"]
    assert len(entries) == 45
    fam = entries[0]["job"]["model"]
    source = opts.native / "source" / fam
    sys.path.insert(0, str(source))
    import common as m

    assert Path(m.__file__).resolve().parent == source.resolve()
    folder = opts.native / "run" / fam
    dataset = m.load(folder / "dataset.npz")
    del dataset["target"]
    graphs = m.load(folder / "graphs.npz")
    if fam == "MultiSyn":
        torch, _, _ = m.backend("cuda")
        graphs = m.decode_graphs(graphs, len(dataset["drug_names"]), "cuda")
    else:
        torch, _, _ = m.backend()
    opts.out.mkdir(exist_ok=True, parents=True)
    for entry in entries:
        job = entry["job"]
        if opts.ids is not None and job["id"] not in opts.ids:
            continue
        if (opts.out / (job["request_id"] + ".npz")).exists():
            continue
        evaluate(m, opts.native, entry, opts.out, dataset, graphs)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
