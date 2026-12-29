"""Small vector figures for Additional file 1. Uses anonymous ranks and aggregate tables."""

from common import (
    MM,
    MODELS,
    BLUE,
    ORANGE,
    DARK,
    GREY,
    LIGHT,
    PRIMARY,
    HISTORY,
    FREE,
    inputs,
    axes,
    legend,
    marker,
    panel,
    reference,
    rows,
    text,
    save,
    same,
    index,
)
import numpy as np
import matplotlib.pyplot as plt


def donor_figure(data):
    src = data["Donor ranks"]
    values = np.array(
        [
            [
                r[k]
                for k in (
                    "measured_MRTX1133",
                    "measured_sotorasib",
                    "predicted_MRTX1133",
                    "predicted_sotorasib",
                )
            ]
            for r in src
        ]
    )
    assert values.shape == (13, 4)
    for v in values.T:
        np.testing.assert_array_equal(np.sort(v), np.arange(1, 14))
    i, j = np.triu_indices(13, 1)
    a, b, c, d = (values[i] < values[j]).T
    change = a != b
    assert (sum(change), sum(c != d), sum(change & (a == c) & (b == d))) == (43, 2, 0)
    fig = plt.figure(figsize=(170 * MM, 83 * MM))
    for k, (letter, heading, colour, hits) in enumerate(
        [
            ("a", "Measured Bliss response", BLUE, sum(change)),
            ("b", "Predicted score with matched expression", ORANGE, sum(c != d)),
        ]
    ):
        start = 1 + k * 85
        panel(fig, start, 3, letter, heading)
        text(
            fig,
            start + 42,
            10,
            f"{hits} of 78 donor pairs changed order",
            8.1,
            ha="center",
            color=GREY,
        )
        ax = axes(fig, start + 19, 22, 47, 56)
        ax.set_xlim(0, 1)
        ax.set_ylim(13.45, 0.55)
        ax.axis("off")
        for side, drug in enumerate(("MRTX1133", "Sotorasib")):
            text(fig, start + 19 + side * 47, 17, drug, 8, ha="center", weight="bold")
        for rank in [1, 4, 7, 10, 13]:
            ax.axhline(rank, lw=0.45, color=LIGHT, zorder=0)
            ax.text(-0.318, rank, str(rank), va="center", ha="right", color=GREY, fontsize=7.4)
        text(fig, start + 3.3, 17, "Rank", 7.4, color=GREY, ha="center")
        for ii, (l, r) in enumerate(values[:, k * 2 : k * 2 + 2], 1):
            ax.plot(
                [0, 1],
                [l, r],
                "-o",
                color=colour,
                markersize=3.1,
                lw=0.9,
                clip_on=False,
                alpha=0.91,
            )
            for x, y, ha in [(-0.036, l, "right"), (1.036, r, "left")]:
                ax.text(x, y, f"D{ii:02}", fontsize=7.3, va="center", ha=ha)
    return fig


def components(data):
    p = index(data["Rank components"], "model", "reference", "metric")
    a = index(data["Pair corrections"], "model", "method")
    native = index([r for r in data["All models"] if r["slice"] == PRIMARY], "model", "condition")
    hist = index(data["Frequency correction"], "model", "arm")
    fig = plt.figure(figsize=(170 * MM, 84 * MM))
    panel(fig, 0.8, 3, "a", "Change from RNA-free to matched")
    panel(fig, 88.4, 3, "b", "Prediction relative to pair frequency")
    legend(
        fig,
        [
            marker("o", BLUE, BLUE, "Pair mean", 4.2),
            marker("s", "white", ORANGE, "Deviation", 4.4),
            marker("D", DARK, DARK, "Total", 3.9),
        ],
        46,
        11,
        7.3,
    )
    legend(
        fig,
        [
            marker("o", "white", BLUE, "Matched", 4.7),
            marker("o", BLUE, BLUE, "Adjusted", 4.6),
            marker("x", GREY, GREY, "RNA-free", 4.8),
        ],
        129.5,
        11,
        7.3,
    )
    left = axes(fig, 25.8, 16, 58.4, 54.2)
    right = axes(fig, 91, 16, 76.4, 54.2)
    for ax, lim, ticks, label in [
        (left, (-0.092, 0.022), [-0.08, -0.06, -0.04, -0.02, 0, 0.02], True),
        (right, (-0.172, 0.035), [-0.16, -0.12, -0.08, -0.04, 0, 0.03], False),
    ]:
        rows(ax, label)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks, [f"{t:.2f}".replace("-", "−") if t else "0" for t in ticks])
        ax.set_xlabel("Difference in pooled ROC-AUC")
        reference(ax, 0)
    for i, m in enumerate(MODELS):
        r = p[m, FREE, "ROC-AUC"]
        same(r["pair_part"] + r["deviation_part"], r["difference"], m)
        same(r["difference"], native[m, "E"]["roc_auc"] - native[m, FREE]["roc_auc"], m)
        for key, dy, shape, mc, face in [
            ("pair_part", -0.24, "o", BLUE, BLUE),
            ("deviation_part", 0, "s", ORANGE, "white"),
            ("difference", 0.24, "D", DARK, DARK),
        ]:
            v = r[key]
            y = i + dy
            left.plot([0, v], [y, y], color=mc, lw=0.8)
            left.plot([v], [y], marker=shape, color=mc, mfc=face, ms=3.4, mew=0.86)
            assert left.get_xlim()[0] < v < left.get_xlim()[1]
        baseline = native[m, HISTORY]["roc_auc"]
        same(baseline, hist[m, "Pair frequency"]["roc_auc"], m)
        old = native[m, "E"]["roc_auc"] - baseline
        new = a[m, "Pair to E"]["roc_auc"] - baseline
        rf = native[m, FREE]["roc_auc"] - baseline
        same(a[m, "E"]["roc_auc"], native[m, "E"]["roc_auc"], m)
        assert (
            new > old
            and min(old, new, rf) > right.get_xlim()[0]
            and max(old, new, rf) < right.get_xlim()[1]
        )
        right.plot([old, new], [i - 0.085, i - 0.085], color=BLUE, lw=0.9)
        right.plot(old, i - 0.085, "o", ms=4.25, color=BLUE, mfc="white", mew=1.0)
        right.plot(new, i - 0.085, "o", ms=4.25, color=BLUE, mew=0.85)
        right.plot(rf, i + 0.225, "x", ms=4.0, color=GREY, mew=1.0)
    return fig


if __name__ == "__main__":
    args, data = inputs(
        __doc__,
        "Donor ranks",
        "Rank components",
        "Pair corrections",
        "All models",
        "Frequency correction",
    )
    save(donor_figure(data), args, "FigureS1")
    save(components(data), args, "FigureS2")
