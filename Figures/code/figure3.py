"""Figure 3. Effect sizes for four transfer settings and absolute scores for key comparisons."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

from common import (
    MODELS,
    METRICS,
    E,
    FREE,
    SHUFFLE,
    TRANSFER,
    MM,
    DARK,
    GREY,
    axes,
    inputs,
    pooled,
    index,
    same,
    text,
    panel,
    save,
)


def contrast(data, comparator):
    check = index(data["E minus controls"], "scenario", "variant")
    prefix = "E_minus_RNA_free_" if comparator == FREE else "E_minus_permuted_"
    columns = []
    for setting in TRANSFER:
        values = pooled(data, setting, comparator)
        for i, model in enumerate(MODELS):
            for j, metric in enumerate(METRICS):
                same(
                    values[i, j],
                    check[setting, model][prefix + metric],
                    (model, setting, comparator, metric),
                )
        columns.append(values)
    # Both matrices use the same units. Preserve the sign of very small contrasts.
    return 100 * np.concatenate(columns, axis=1)


def ink(background):
    """Use the text colour with greater contrast against each cell."""
    rgb = np.asarray(background[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    return "white" if luminance < 0.21 else DARK


def score_rows(data):
    """Use unrounded schedule means. Include all three-metric gains over both
    controls, plus the two-unseen-drug MatchMaker example in the Results."""
    scores = index(data["All models"], "model", "slice", "condition")
    replay = index(data["Pooled replay"], "model", "scenario", "condition")
    examples = []
    for setting in TRANSFER:
        for model in MODELS:
            levels = np.array(
                [
                    [scores[model, setting, arm][metric] for metric in METRICS]
                    for arm in (E, FREE, SHUFFLE)
                ]
            )
            if not (
                np.all(levels[0] > levels[1:])
                or (setting == "unseen_both_2_new_drugs" and model == "MatchMaker")
            ):
                continue
            for i, arm in enumerate((E, FREE, SHUFFLE)):
                for j, metric in enumerate(METRICS):
                    same(
                        levels[i, j],
                        replay[model, setting, arm][metric],
                        (model, setting, arm, metric),
                    )
            examples.append((setting, model, levels))
    if len(examples) != 6:
        raise ValueError("Check selection and layout for the absolute scores.")
    return examples


def draw(data):
    height = 204
    fig = plt.figure(figsize=(170 * MM, height * MM))
    cmap = LinearSegmentedColormap.from_list(
        "score", ["#9D3D17", "#E6A57E", "#FCFCFC", "#86BCD5", "#075383"], N=513
    )
    norm = Normalize(-18, 18)
    start, group, gap = 25.8, 34, 2.45
    step = group + gap
    h = 5.85

    def rule(x, end, y, color=GREY):
        fig.add_artist(
            Line2D(
                [x / 170, end / 170],
                [1 - y / height, 1 - y / height],
                color=color,
                lw=0.58,
                transform=fig.transFigure,
            )
        )

    for k, (tag, name, comparator) in enumerate(
        [
            ("a", "Matched expression − RNA-free", FREE),
            ("b", "Matched expression − reassigned expression", SHUFFLE),
        ]
    ):
        top = 70 * k
        panel(fig, 1.2, top + 3, tag, name)
        matrix = contrast(data, comparator)
        if abs(matrix).max() > norm.vmax or np.any((matrix != 0) & (matrix.round(2) == 0)):
            raise ValueError("Check colour limits and printed precision for this workbook.")
        for col, label in enumerate(["Familiar cell lines", "Unseen cell lines"]):
            x = start + 2 * step * col
            text(fig, x + group + gap / 2, top + 9.2, label, 8.15, ha="center", weight="bold")
            rule(x, x + 2 * group + gap, top + 11.7)
        for j in range(4):
            x = start + j * step
            text(
                fig,
                x + group / 2,
                top + 14.4,
                ("One unseen drug", "Two unseen drugs")[j % 2],
                7.4,
                ha="center",
            )
            for t, title in enumerate(("F1", "AUC", "AP")):
                text(
                    fig,
                    x + (t + 0.5) * group / 3,
                    top + 19.2,
                    title,
                    7.3,
                    weight="bold",
                    ha="center",
                )
            for i, model in enumerate(MODELS):
                y = top + 21.8 + i * h
                if j == 0:
                    text(fig, start - 1.6, y + h / 2, model, 7.65, ha="right")
                for t in range(3):
                    v = matrix[i, 3 * j + t]
                    colour = cmap(norm(v))
                    x0 = x + t * group / 3
                    rect = Rectangle(
                        ((x0 + 0.055) / 170, 1 - (y + h - 0.055) / height),
                        (group / 3 - 0.11) / 170,
                        (h - 0.11) / height,
                        transform=fig.transFigure,
                        fc=colour,
                        ec="none",
                        zorder=-1,
                    )
                    fig.add_artist(rect)
                    label = f"{v:+.2f}".replace("-", "−") if v else "0.00"
                    text(
                        fig,
                        x0 + group / 6,
                        y + h / 2,
                        label,
                        size=7.15,
                        ha="center",
                        color=ink(colour),
                    )
    bar = axes(fig, 72, 145, 92, 3.1)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=bar,
        orientation="horizontal",
        ticks=[-18, -12, -6, 0, 6, 12, 18],
    )
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.1, length=2)
    text(fig, 26, 146.5, "Score difference × 100", 8)
    panel(fig, 1.2, 158.7, "c", "Absolute scores for five gains over both controls and one mixed result")
    left, width, spacing = 49.2, 38.6, 2.0
    for j, title in enumerate(("Matched expression", "RNA-free", "Reassigned expression")):
        x = left + j * (width + spacing)
        text(fig, x + width / 2, 164.5, title, 7.8, weight="bold", ha="center")
        rule(x, x + width, 167)
        for t, metric in enumerate(("F1", "AUC", "AP")):
            text(fig, x + (t + 0.5) * width / 3, 169.6, metric, 7.2, ha="center", weight="bold")
    text(fig, 1.3, 169.6, "Cell lines", 7.1, weight="bold")
    text(fig, 22.8, 166.1, "Unseen", 7.1, weight="bold", ha="center")
    text(fig, 22.8, 169.6, "drugs", 7.1, weight="bold", ha="center")
    text(fig, 32, 169.6, "Model", 7.1, weight="bold")
    rule(1.2, 169, 172.1)
    prev = None
    for i, (setting, model, levels) in enumerate(score_rows(data)):
        row_y = 174.8 + i * 5.0
        if i == 5:
            assert model == "MatchMaker" and setting == "unseen_both_2_new_drugs"
            rule(1.2, 169, row_y - 2.5)
        elif prev is not None and setting != prev:
            rule(1.2, 169, row_y - 2.5, "#CBD3D9")
        prev = setting
        text(fig, 1.3, row_y, "Unseen" if setting in TRANSFER[2:] else "Familiar", 7.3)
        text(fig, 22.8, row_y, str(1 + TRANSFER.index(setting) % 2), 7.3, ha="center")
        text(fig, 32, row_y, model, 7.05)
        for j, arm_values in enumerate(levels):
            x = left + j * (width + spacing)
            for t, value in enumerate(arm_values):
                text(fig, x + (t + 0.5) * width / 3, row_y, f"{value:.4f}", 7.2, ha="center")
    rule(1.2, 169, 202.45)
    return fig


if __name__ == "__main__":
    args, data = inputs(__doc__, "All models", "Pooled replay", "E minus controls")
    save(draw(data), args, "Figure3")
