"""Figure 1. Paired pooled scores, an illustrative example and the same-pair bound on ROC-AUC."""

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from common import (
    MM,
    MODELS,
    PRIMARY,
    FREE,
    SHUFFLE,
    HISTORY,
    BLUE,
    GREY,
    DARK,
    ORANGE,
    LIGHT,
    inputs,
    pooled,
    weights,
    axes,
    rows,
    text,
    panel,
    legend,
    marker,
    reference,
    save,
)


def example():
    """One hypothetical fold, with distinct origins for the five cell lines."""
    labels = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 1]], dtype=bool)
    scores = np.array([0.9, 0.1])  # one score per pair, identical across lines
    pos = np.nonzero(labels)[0]
    neg = np.nonzero(~labels)[0]
    diff = scores[pos, None] - scores[neg]
    credit = (diff > 0) + 0.5 * (diff == 0)
    inside = np.array(
        [credit[(pos[:, None] == i) & (neg == i)].mean() for i in range(len(scores))]
    )
    assert [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())] == [16, 8, 1]
    assert credit.mean() == 0.8 and inside.mean() == 0.5
    return labels, scores, diff, credit.mean(), inside.mean()


def illustration(fig, top):
    def text(fig, x, y, *args, **kwargs):
        from common import text as at

        return at(fig, x, y + top, *args, **kwargs)

    labels, scores, diff, auc, concordance = example()
    names = ("A + B", "C + D")
    n_win, n_tie, n_loss = (int(m.sum()) for m in (diff > 0, diff == 0, diff < 0))
    ax = axes(fig, 0, top, 170, 47)
    ax.set(xlim=(0, 170), ylim=(47, 0))
    ax.set_axis_off()

    def label(x, y, value, size=7.6, **kwargs):
        text(fig, x, y, value, size, ha="center", **kwargs)

    panel(fig, 1.3, top + 4, "d", "One score per drug pair, regardless of the cell line")
    text(fig, 168.5, 4, "Illustrative example", 8, style="italic", color=GREY, ha="right")
    for x in (66.5, 111.5):
        ax.plot([x, x], [9, 43], color=LIGHT, lw=0.7)
    ax.plot([1.5, 168.5], [46.5] * 2, color="#B5C0C9", lw=0.65)

    # Hypothetical observations. Each symbol is one outcome, not a model score.
    label(10, 15, "Drug pair", weight="bold")
    label(34, 11.6, "Cell line", weight="bold")
    label(57, 15, "Score", weight="bold")
    for j in range(5):
        label(20.8 + 6.6 * j, 17.4, str(1 + j), color=GREY)
    for i, (name, truth, score) in enumerate(zip(names, labels, scores)):
        y = 24.2 + 8 * i
        label(10, y, name, 8.3)
        label(57, y, f"{score:.2f}", 8.3)
        for j, positive in enumerate(truth):
            x = 20.8 + 6.6 * j
            col = BLUE if positive else GREY
            ax.plot(x, y, "o", ms=13.7, mfc=col if positive else "white", mec=col, mew=0.8)
            label(
                x,
                y + 0.21,
                "+" if positive else "−",
                9,
                weight="bold",
                color="white" if positive else col,
            )
    label(33, 40, "+  Positive label       −  Negative label", 7.4, color=GREY)

    # All positive by negative records, grouped by the drug pair of each record.
    label(95, 11.6, "Negative record", weight="bold")
    label(70.8, 31.4, "Positive record", 7.6, rotation=90, weight="bold")
    xc = np.array([87, 94.5, 98.7, 102.9, 107.1])
    yc = np.array([21.8, 26, 30.2, 34.4, 40.1])
    for x, y, name in zip([xc[0], xc[1:].mean()], [yc[:4].mean(), yc[-1]], names):
        label(x, 17.2, name, 7.2, color=GREY)
        label(78.8, y, name, 7.2, color=GREY)
    for (i, j), d in np.ndenumerate(diff):
        symbol, fc, ec = (
            ("o", BLUE, BLUE)
            if d > 0
            else ("o", "white", GREY)
            if d == 0
            else ("x", ORANGE, ORANGE)
        )
        ax.plot(xc[j], yc[i], symbol, ms=5.5, mfc=fc, mec=ec, mew=1 if d <= 0 else 0.7)

    # A tied comparison receives half credit in both ranking metrics.
    text(fig, 115, 12.5, "Pooled ROC-AUC", 8, weight="bold")
    text(fig, 168, 12.5, f"{auc:.2f}", 10, weight="bold", ha="right")
    for x, shape, fc, ec, words in [
        (116.3, "o", BLUE, BLUE, f"{n_win} correct"),
        (137.9, "o", "white", GREY, f"{n_tie} tied"),
        (153.4, "x", ORANGE, ORANGE, f"{n_loss} wrong"),
    ]:
        ax.plot(x, 19.2, shape, mfc=fc, mec=ec, ms=5.1)
        text(fig, x + 2.3, 19.2, words, 7.3)
    text(fig, 115, 25, f"({n_win} + 0.5 × {n_tie}) / {diff.size} = {auc:.2f}", 7.7, color=GREY)
    text(fig, 115, 33, "Within-pair concordance", 8, weight="bold")
    text(fig, 168, 33, f"{concordance:.2f}", 10, ha="right", weight="bold")
    text(fig, 115, 40, f"All {n_tie} same-pair comparisons tie.", 7.6)


def draw(data):
    changes = {arm: pooled(data, PRIMARY, arm) for arm in (FREE, SHUFFLE, HISTORY)}
    weight = weights(data)
    loss = -changes[FREE][:, 1]  # RNA-free ROC-AUC minus matched ROC-AUC
    for i, m in enumerate(MODELS):
        r = [x for x in data["AUC components"] if x["model"] == m]
        same = {x["condition"]: x for x in r}
        for v in r:
            assert abs(v["w"] - weight[i]) < 1e-12
            assert (
                abs(v["same_contribution"] + v["between_contribution"] - v["pooled_auc"]) < 1e-12
            )
        assert abs(same[FREE]["pooled_auc"] - same["E"]["pooled_auc"] - loss[i]) < 1e-12
    if np.min(loss) <= 0 or np.min(weight) <= 0:
        raise ValueError("Panel e requires positive ROC-AUC losses and nonzero shares.")
    if any(x.min() < -0.175 or x.max() > 0.08 for x in changes.values()):
        raise ValueError("Review change-axis limits for this workbook.")

    base = 0
    fig = plt.figure(figsize=(170 * MM, 209 * MM))
    illustration(fig, 85)
    paired = [
        r for r in data["Schedules"] if r["scenario"] == PRIMARY and r["method"] == "pooled"
    ]
    if len(paired) != 8 * 3 * 3:
        raise ValueError("Missing or repeated schedule estimates")
    y = np.arange(len(MODELS))
    arms = [
        (FREE, "RNA-free", "o", BLUE, BLUE),
        (SHUFFLE, "Reassigned expression", "s", "white", ORANGE),
        (HISTORY, "Pair history", "^", DARK, DARK),
    ]
    legend(fig, [marker(m, fc, ec, name, 4.5) for _, name, m, fc, ec in arms], 93, base + 4)
    for k, (title, letter) in enumerate(zip(("Macro-F1", "ROC-AUC", "Average precision"), "abc")):
        x = 26.5 + 48.9 * k
        panel(fig, x - 0.2, base + 12, letter, title)
        ax = axes(fig, x, base + 16, 43.1, 53)
        rows(ax, labels=k == 0)
        reference(ax, 0)
        ax.set_xlim(-0.190, 0.107)
        ax.tick_params(axis="x", labelsize=6.85)
        ax.set_xticks([-0.15, -0.075, 0, 0.075], ["−0.15", "−0.075", "0", "+0.075"])
        for offset, (arm, _, symbol, fc, ec) in zip((-0.26, 0, 0.26), arms):
            field = "E_minus_" + ("macro_f1", "roc_auc", "auprc")[k]
            values = np.array(
                [
                    [r[field] for r in paired if r["model"] == m and r["comparator"] == arm]
                    for m in MODELS
                ]
            )
            assert values.shape == (8, 3) and np.min(values) > -0.190 and np.max(values) < 0.107
            np.testing.assert_allclose(values.mean(axis=1), changes[arm][:, k], atol=1.0e-12)
            ax.hlines(
                y + offset, values.min(axis=1), values.max(axis=1), color=ec, lw=0.85, zorder=2
            )
            ax.plot(
                changes[arm][:, k],
                y + offset,
                linestyle="none",
                marker=symbol,
                mec=ec,
                mfc=fc,
                mew=0.9,
                ms=3.65,
                zorder=3,
            )
    text(
        fig,
        97,
        base + 79,
        "Pooled score difference  (matched expression − comparator)",
        8,
        ha="center",
    )

    base = 51
    # w is the largest possible absolute contribution from within-pair changes
    # to the pooled difference if all other comparisons retain their order.
    panel(fig, 1.3, base + 89, "e", "Same-pair weight and observed ROC-AUC loss")
    legend(
        fig,
        [
            marker("o", "white", DARK, "Same-pair upper bound (w)", 4.5),
            marker("o", BLUE, BLUE, "ROC-AUC loss (RNA-free − matched expression)", 4.5),
        ],
        94,
        base + 96.5,
        7.6,
    )
    ax = axes(fig, 26.5, base + 103, 102, 42)
    rows(ax)
    ax.set_xscale("log")
    ax.set_xlim(4e-5, 0.12)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0.0001, 0.001, 0.01, 0.1], ["0.0001", "0.001", "0.01", "0.1"])
    if min(weight.min(), loss.min()) < 4e-5 or max(weight.max(), loss.max()) > 0.12:
        raise ValueError("Review log-axis limits for this workbook.")
    ax.hlines(y, weight, loss, color=GREY, linewidth=0.8)
    ax.plot(weight, y, "o", mfc="white", mec=DARK, ms=4.8, mew=1)
    ax.plot(loss, y, "o", mfc=BLUE, mec=BLUE, ms=4.6, mew=0.7)
    ax.set_xlabel("ROC-AUC units (log scale)")
    for x, name, values in ((146, "w", weight), (168, "Loss", loss)):
        text(fig, x, base + 100, name, 7.7, ha="right", weight="bold")
        for i, v in enumerate(values):
            text(fig, x, base + 103 + 42 * (i + 0.5) / len(values), f"{v:.5f}", 7.6, ha="right")
    return fig


if __name__ == "__main__":
    args, data = inputs(
        __doc__, "All models", "Pooled replay", "Within pairs", "Schedules", "AUC components"
    )
    save(draw(data), args, "Figure1")
