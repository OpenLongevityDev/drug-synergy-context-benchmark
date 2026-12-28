"""Inputs and graphics shared by the paper02 figures. Run the individual figure scripts."""

import argparse
from math import isclose, isfinite
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from openpyxl import load_workbook

MODELS = (
    "DeepDDS-GCN",
    "DeepDDS-GAT",
    "CCSynergy",
    "MARSY",
    "MatchMaker",
    "TranSynergy",
    "UniSyn",
    "MultiSyn",
)
METRICS = ("macro_f1", "roc_auc", "auprc")  # auprc is the study's average precision
PRIMARY = "unseen_cell_seen_drugs"
TRANSFER = (
    "unseen_drug_1_new_drugs",
    "unseen_drug_2_new_drugs",
    "unseen_both_1_new_drugs",
    "unseen_both_2_new_drugs",
)
E, FREE, SHUFFLE, HISTORY = "E", "RNA-free", "Permuted E", "Pair-CAL"
DARK, BLUE, GREY = "#182028", "#146598", "#57636D"
ORANGE, LIGHT = "#AC4B21", "#DFE4E7"
MM = 1 / 25.4

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "axes.edgecolor": DARK,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelsize": 8,
        "axes.labelpad": 4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 8,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "xtick.major.size": 2.8,
        "xtick.major.width": 0.65,
        "ytick.major.size": 0,
        "ytick.major.pad": 5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "paper02",
        "savefig.facecolor": "white",
    }
)


def inputs(description, *sheets):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Additional file 2.xlsx",
    )
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--svg", action="store_true", help="Also write editable SVG")
    args = parser.parse_args()
    book = load_workbook(args.input, read_only=True, data_only=True)
    data = {}
    try:
        for sheet in sheets:
            rows = iter(book[sheet].values)
            fields = next(rows)
            if None in fields or len(set(fields)) != len(fields):
                raise ValueError(f"{sheet}: missing or duplicate column name")
            data[sheet] = [dict(zip(fields, r, strict=True)) for r in rows if any(r)]
    finally:
        book.close()
    return args, data


def index(rows, *columns):
    result = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        if key in result:
            raise ValueError(f"Duplicate {columns}: {key}")
        result[key] = row
    return result


def same(x, y, label):
    if not (isfinite(x) and isfinite(y) and isclose(x, y, abs_tol=1e-10, rel_tol=0.0)):
        raise ValueError(f"{label}: {x} disagrees with {y}")


def pooled(data, setting, comparator):
    """E minus comparator on matched records, verified against the prediction replay."""
    a = index(data["All models"], "model", "slice", "condition")
    b = index(data["Pooled replay"], "model", "scenario", "condition")
    scores = []
    for model in MODELS:
        e, ref = [a[model, setting, arm] for arm in (E, comparator)]
        for field in ("n", "positive", "negative", "unique_rows"):
            same(e[field], ref[field], (model, setting, field))
        for arm in (E, comparator):
            key = model, setting, arm
            for metric in METRICS:
                same(a[key][metric], b[key][metric], (key, metric))
        scores.append([e[k] - ref[k] for k in METRICS])
    return np.array(scores)


def weights(data):
    """Share of pooled positive–negative comparisons sharing an unordered drug pair."""
    pairs = index(data["Within pairs"], "model")
    out = []
    for model in MODELS:
        r = pairs[model,]
        total = r["positive"] * (r["n"] - r["positive"])
        same(total, r["all_pn"], model)
        w = r["same_pair_pn"] / total
        same(w, r["weight"], model)
        out.append(w)
    return np.array(out)


def intervals(data, arm):
    """Read paired resampling quantiles. The two endpoints come from joint draws."""
    code = {FREE: "free", SHUFFLE: "reassigned"}[arm]
    pairs = index(data["Within pairs"], "model")
    estimates = index(data["Paired intervals"], "model", "measure")
    out = []
    for model in MODELS:
        r = estimates[model, "E_minus_" + code]
        same(r["draws"], 5000, model)
        delta = pairs[model,]["E"] - pairs[model,][code]
        same(delta, r["estimate"], (model, arm))
        if not (np.isfinite([r["p025"], r["p975"]]).all() and r["p025"] <= r["p975"]):
            raise ValueError(f"Invalid paired interval for {model}")
        out.append((delta, r["p025"], r["p975"]))
    return np.array(out).T


def axes(fig, x, top, width, height):
    """Add an axes. All four dimensions are in mm from the top left."""
    w, h = fig.get_size_inches() / MM
    return fig.add_axes((x / w, 1 - (top + height) / h, width / w, height / h))


def text(fig, x, y, label, size=8, **kwargs):
    w, h = fig.get_size_inches() / MM
    return fig.text(x / w, 1 - y / h, label, fontsize=size, va="center", **kwargs)


def panel(fig, x, y, letter, title):
    text(fig, x, y, letter, 10.5, weight="bold")
    text(fig, x + 5, y, title, 8.5, weight="bold")


def rows(ax, labels=True):
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.set_yticks(range(len(MODELS)), MODELS if labels else [])
    ax.set_axisbelow(True)
    for y in np.arange(0.5, len(MODELS) - 1, 1):
        ax.axhline(y, color=LIGHT, lw=0.42, zorder=-2)


def reference(ax, x):
    ax.axvline(x, color=GREY, lw=0.8, dashes=(3, 2), zorder=0)


def marker(shape, face, edge, label, size=5):
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=shape,
        markersize=size,
        markerfacecolor=face,
        markeredgecolor=edge,
        markeredgewidth=0.9,
        label=label,
    )


def legend(fig, handles, x, y, size=8):
    w, h = fig.get_size_inches() / MM
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(x / w, 1 - y / h),
        ncol=len(handles),
        fontsize=size,
        columnspacing=1.8,
        handlelength=1,
        handletextpad=0.45,
        borderaxespad=0,
    )


def save(fig, args, name, graphical=False):
    """Deterministic vector output, preserving text and figure dimensions."""
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (name + ".pdf")
    fig.savefig(path, metadata={"Title": name, "CreationDate": None, "ModDate": None})
    if args.svg:
        fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    if graphical:
        fig.savefig(path.with_suffix(".png"), dpi=100)
    plt.close(fig)
    print(path)
