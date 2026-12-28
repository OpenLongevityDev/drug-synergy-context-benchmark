"""Graphical abstract. Controlled retraining and two evaluations of the same predictions."""

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np

from common import (
    MODELS,
    PRIMARY,
    DARK,
    BLUE,
    GREY,
    ORANGE,
    FREE,
    SHUFFLE,
    intervals,
    pooled,
    inputs,
    save,
)

TEAL, PURPLE = "#087D78", "#67519B"
HAIR = "#C7D4DD"


def cell(ax, x, y, kind):
    """Two symbolic cell origins. Profile colours follow the donor, not the recipient."""
    color = (TEAL, PURPLE)[kind]
    if kind == 0:
        coords = [
            (-17, 3),
            (-16, -5),
            (-6, -13),
            (4, -11),
            (15, -10),
            (11, -3),
            (16, 3),
            (20, 10),
            (6, 14),
            (0, 10),
            (-5, 6),
            (-16, 12),
            (-17, 3),
        ]
    else:
        coords = [
            (-15, -5),
            (-10, -13),
            (1, -8),
            (9, -11),
            (18, -14),
            (17, -2),
            (13, 5),
            (10, 12),
            (-1, 15),
            (-7, 10),
            (-12, 6),
            (-19, 3),
            (-15, -5),
        ]
    path = Path(np.asarray(coords) + (x, y), [Path.MOVETO] + 12 * [Path.CURVE4])
    ax.add_patch(PathPatch(path, facecolor=color + "1F", edgecolor=color, lw=1.1))
    ax.add_patch(Ellipse((x + 1, y), 13, 10, angle=-24, fc=color))
    ax.add_patch(Ellipse((x + 3, y - 1), 3.2, 3.2, fc="white"))


def profile(ax, x, y, kind):
    # Schematic gene heights, never observations. Swap entire profiles between lines.
    color = (TEAL, PURPLE, GREY)[kind]
    heights = [(7, 18, 12, 4, 8, 6, 20, 13, 4), (17, 5, 3, 10, 20, 14, 8, 4, 10)]
    if kind == 2:
        ax.text(x, y - 1, "0", color=GREY, ha="center", va="center", fontsize=10)
    else:
        for i, h in enumerate(heights[kind]):
            ax.add_patch(Rectangle((x - 26 + 6 * i, y + 10 - h), 4, h, fc=color, lw=0))
    ax.plot([x - 27, x + 27], [y + 10, y + 10], color=color, lw=0.9)


def strip(ax, scores, y, colour, marker):
    """One point per variant. Vertical offsets only prevent collisions."""
    placed = []
    for score in sorted(scores):
        x = 732 + score * 1480
        for offset in (0, -14, 14, -28, 28):
            if all(np.hypot(x - u, offset - v) >= 13 for u, v in placed):
                break
        else:
            raise ValueError("Check point spacing")
        ax.plot(x, y + offset, marker, color=colour, ms=7.6, mec="white", mew=0.7)
        placed.append((x, offset))


def draw(data):
    differences = pooled(data, PRIMARY, FREE)
    assert (differences < 0).all() and (pooled(data, PRIMARY, "Pair-CAL") < 0).all()
    delta_auc = pooled(data, PRIMARY, FREE)[:, 1]
    delta_c, _, _ = intervals(data, FREE)
    _, lo, hi = intervals(data, SHUFFLE)
    families = {r["family"] for r in data["Splits"]}
    if len(MODELS) != 8 or len(families) != 7:
        raise ValueError("Check family and variant counts for the graphical abstract.")
    if not (
        np.all((lo <= 0) & (hi >= 0))
        and np.all(delta_auc < 0)
        and np.all(delta_c > 0)
        and max(abs(delta_auc).max(), abs(delta_c).max()) <= 0.10
    ):
        raise ValueError("Revisit the conclusions and axis limits for this workbook.")
    fig = plt.figure(figsize=(9.2, 3))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 920), ylim=(300, 0))
    ax.set_axis_off()

    def t(x, y, label, size=10, color=DARK, bold=False, ha="left"):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            va="center",
            ha=ha,
            color=color,
            weight="bold" if bold else "normal",
        )

    def line(x1, y1, x2, y2, col=HAIR, width=0.8):
        ax.plot([x1, x2], [y1, y2], color=col, lw=width, solid_capstyle="butt")

    t(
        15,
        20,
        "Does gene expression improve cell-line discrimination in drug synergy models?",
        13.75,
        bold=True,
    )
    t(
        16,
        47,
        f"{len(families)} model families     ·     {len(MODELS)} variants retrained under 3 conditions     ·     Unseen cell lines     ·     Familiar drugs",
        11.4,
        GREY,
    )
    line(16, 65, 904, 65, DARK)
    line(278, 80, 278, 247)
    t(16, 90, "RNA input", 11.4, bold=True)
    t(16, 114, "Pretreatment", 9.5, GREY)
    for k, x in enumerate([153, 230]):
        cell(ax, x, 88, k)
        t(x, 115, f"Line {k + 1}", 9.6, ha="center")
    for j, (name, profiles) in enumerate(
        [("Matched", (0, 1)), ("RNA-free", (2, 2)), ("Reassigned", (1, 0))]
    ):
        y = 144 + 42 * j
        t(16, y, name, 10.1)
        for k, x in enumerate([153, 230]):
            profile(ax, x, y, profiles[k])

    t(300, 90, "Pooled ROC-AUC", 11.5, ORANGE, bold=True)
    t(300, 118, "RNA-free also led on macro-F1", 9.8)
    t(300, 139, "and average precision.", 9.8)
    line(300, 163, 904, 163)
    t(300, 182, "Within-pair concordance", 11.5, BLUE, True)
    t(300, 208, "Which line shows greater", 10)
    t(300, 228, "synergy for a given pair?", 10)

    t(732, 90, "Matched expression − RNA-free", 10.7, bold=True, ha="center")
    for value, label in [
        (-0.1, "−0.10"),
        (-0.05, "−0.05"),
        (0, "0"),
        (0.05, "+0.05"),
        (0.1, "+0.10"),
    ]:
        x = 732 + 1480 * value
        line(x, 104 if not value else 227, x, 231, GREY)
        t(x, 242, label, 9.6, ha="center")
    strip(ax, delta_auc, 133, ORANGE, "o")
    strip(ax, delta_c, 198, BLUE, "D")
    line(584, 227, 880, 227, GREY)
    for scores, x, y, colour, direction in [
        (delta_auc, 812, 132, ORANGE, "Lower"),
        (delta_c, 654, 196, BLUE, "Higher"),
    ]:
        label = f"{scores.min():+.3f} to {scores.max():+.3f}".replace("-", "−")
        t(x, y - 10, f"{direction} in all {len(scores)}", 10.2, colour, True, ha="center")
        t(x, y + 10, label, 9.4, GREY, ha="center")

    line(16, 261, 904, 261)
    t(16, 280, "Matched vs reassigned profiles", 10.2, bold=True)
    t(
        282,
        280,
        f"All {len(lo)} paired 95% resampling intervals for within-pair differences included zero.",
        10.2,
    )
    return fig


if __name__ == "__main__":
    args, data = inputs(
        __doc__, "Within pairs", "All models", "Pooled replay", "Paired intervals", "Splits"
    )
    save(draw(data), args, "GraphicalAbstract", graphical=True)
