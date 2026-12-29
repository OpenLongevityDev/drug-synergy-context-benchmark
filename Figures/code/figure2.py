"""Figure 2. Within-pair concordance with uncertainty and recovery of observed reversals."""

from statistics import mean
import matplotlib.pyplot as plt
import numpy as np

from common import (
    MODELS,
    MM,
    BLUE,
    ORANGE,
    GREY,
    DARK,
    E,
    FREE,
    SHUFFLE,
    inputs,
    index,
    intervals,
    same,
    axes,
    rows,
    panel,
    text,
    reference,
    marker,
    legend,
    save,
)


def by_fold(data):
    # Average the three schedule-specific concordances, not the prediction scores.
    result = []
    summary = index(data["Within pairs"], "model")
    for model in MODELS:
        vals = []
        for f in range(5):
            r = [
                a
                for a in data["Within folds"]
                if a["model"] == model and a["condition"] == E and a["fold"] == f
            ]
            if len(r) != 3 or len({a["schedule"] for a in r}) != 3:
                raise ValueError(f"{model}, fold {f}: expected three distinct schedules")
            vals.append(mean(a["exact"] for a in r))
        same(mean(vals), summary[model,]["E"], model)
        result.append(vals)
    return np.array(result)


def label(x):
    return f"{x:.4f}".replace("-", "−")


def draw(data):
    folds = by_fold(data)
    fig = plt.figure(figsize=(170 * MM, 227 * MM))
    panel(fig, 1, 4.4, "a", "Matched expression")
    panel(fig, 73, 4.4, "b", "Matched expression − comparator")
    legend(
        fig,
        [marker("o", "white", GREY, "Fold", 3.2), marker("D", DARK, DARK, "Mean", 4.2)],
        43,
        12,
        7.7,
    )
    legend(
        fig,
        [
            marker("o", BLUE, BLUE, "RNA-free", 4.6),
            marker("s", "white", ORANGE, "Reassigned", 4.5),
        ],
        98,
        12,
        7.7,
    )
    text(fig, 148, 12, "Difference [95% interval]", 7.1, ha="center", weight="bold")
    y = np.arange(len(MODELS))
    left = axes(fig, 26.5, 17.5, 40, 70)
    right = axes(fig, 73, 17.5, 53, 70)
    rows(left)
    rows(right, labels=False)
    reference(left, 0.5)
    reference(right, 0)
    if folds.min() < 0.38 or folds.max() > 0.78:
        raise ValueError("Review concordance limits for this workbook.")
    left.set_xlim(0.38, 0.78)
    left.set_xticks([0.4, 0.5, 0.6, 0.7], ["0.4", "0.5", "0.6", "0.7"])
    left.set_xlabel("Concordance")
    # Fold order runs top to bottom within a row. Leave space below for the mean.
    for f in range(5):
        left.plot(
            folds[:, f],
            y - 0.363 + f * 0.14,
            "o",
            mfc="white",
            mec=GREY,
            mew=0.75,
            ms=3.0,
            zorder=2,
        )
    left.plot(folds.mean(axis=1), y + 0.366, "D", color=DARK, mec="white", mew=0.45, ms=4.2)
    right.set_xlim(-0.11, 0.25)
    right.set_xticks([-0.1, 0, 0.1, 0.2], ["−0.1", "0", "+0.1", "+0.2"])
    right.set_xlabel("Concordance difference")
    for arm, dy, symbol, color, face in [
        (FREE, -0.195, "o", BLUE, BLUE),
        (SHUFFLE, 0.195, "s", ORANGE, "white"),
    ]:
        effect, low, high = intervals(data, arm)
        if low.min() < -0.11 or high.max() > 0.25:
            raise ValueError("Review interval axis limits for this workbook.")
        right.hlines(y + dy, low, high, color=color, lw=1.05)
        right.plot(effect, y + dy, symbol, mfc=face, mec=color, mew=1, ms=4.2)
        for i, (v, a, b) in enumerate(zip(effect, low, high)):
            # Align the three numerical columns on their decimal points.
            for x, value in [
                (1.26, label(v)),
                (1.555, "[" + label(a) + ","),
                (1.817, label(b) + "]"),
            ]:
                right.text(
                    x,
                    i + dy,
                    value,
                    fontsize=7.15,
                    ha="right",
                    va="center",
                    transform=right.get_yaxis_transform(),
                )
    panel(
        fig,
        1,
        105,
        "c",
        "Reversal recovery when the preferred line changes across drug combinations",
    )
    # The null depends on the strict orderings and ties of each fitted arm.
    # A reassigned expression profile is itself an input control, not that null.
    legend(
        fig,
        [
            marker("D", DARK, DARK, "Matched", 3.8),
            marker("x", GREY, GREY, "Expected (matched)", 4.5),
            marker("s", "white", ORANGE, "Reassigned", 3.8),
            marker("+", ORANGE, ORANGE, "Expected (reassigned)", 5),
            marker("o", BLUE, BLUE, "RNA-free", 4),
        ],
        85,
        112.3,
        7.4,
    )
    for x, title in [(90.2, "Matched"), (127, "Reassigned")]:
        text(fig, x, 117.6, title, 7.55, weight="bold", ha="center")
    for x, title in [(149.3, "Excess"), (163.5, "Eligible")]:
        text(fig, x, 117.6, title, 7.1, weight="bold", ha="center")
    headings = [
        (83.5, "Obs."),
        (95.1, "Exp."),
        (108, "Excess"),
        (120.1, "Obs."),
        (131.7, "Exp."),
        (144.6, "Excess"),
        (157.0, "diff."),
        (169.2, "dyads"),
    ]
    for x, title in headings:
        text(fig, x, 122, title, 7.1, ha="right", weight="bold")
    top, height = 124.5, 43.5
    ax = axes(fig, 26.5, top, 44.8, height)
    rows(ax)
    ax.set_xlim(-1, 31)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Both orders correct (%)")
    vals = index([r for r in data["Reversals"] if r["tolerance"] == 0], "model", "condition")
    joint = index(data["Joint deletions"], "model")
    symmetric = index([r for r in data["Order replay"] if r["scoring"] == "Cached symmetric"],
                      "model", "condition")
    for i, m in enumerate(MODELS):
        matched, reassigned = vals[m, E], vals[m, SHUFFLE]
        for r in (matched, reassigned, vals[m, FREE]):
            same(sum(r[key] for key in ("correct", "opposite", "unchanged", "tie")), 1, m)
            for key in ("eligible_dyads", "comparisons"):
                same(r[key], matched[key], (m, key))
        yy = top + height * (i + 0.5) / len(MODELS)
        contributions = []
        for r, x in [(matched, 83.5), (reassigned, 120.1)]:
            observed = 100 * r["correct"]
            expected = 100 * r["random_assignment"]
            excess = observed - expected
            contributions.append(excess)
            text(fig, x, yy, f"{observed:.2f}", 7.15, ha="right")
            text(fig, x + 11.6, yy, f"{expected:.2f}", 7.15, ha="right")
            text(fig, x + 24.5, yy, f"{excess:+.2f}".replace("-", "−"), 7.15, ha="right")
        change = contributions[0] - contributions[1]
        text(fig, 156.5, yy, f"{change:+.2f}".replace("-", "−"), 7.15, ha="right")
        if joint[m,]["p025"] <= 0 <= joint[m,]["p975"]:
            text(fig, 156.8, yy - 0.3, "†", 6.8, ha="left")
        if (m, E) in symmetric:
            contrast = symmetric[m, E]["excess"] - symmetric[m, "Reassigned"]["excess"]
            if contrast * change < 0:
                text(fig, 158.3, yy - 0.3, "‡", 6.8, ha="left")
        text(fig, 169.2, yy, f"{matched['eligible_dyads']:,}", 7.15, ha="right")
    text(
        fig,
        122,
        173.0,
        "Observed and expected in %. Excess and difference in percentage points.",
        7.15,
        ha="center",
    )
    text(fig, 122, 176.5, "† Joint deletion range includes zero.", 7.1, ha="center")
    text(fig, 122, 180.0, "‡ Sign changes after consistent scoring in both drug orders.", 7.1, ha="center")
    # Separate observations from their expectations even if the two values coincide.
    for arm, dy, shape, colour, face, field, size in [
        (E, -0.355, "D", DARK, DARK, "correct", 2.85),
        (E, -0.095, "x", GREY, GREY, "random_assignment", 3.15),
        (SHUFFLE, 0.105, "s", ORANGE, "white", "correct", 3.0),
        (SHUFFLE, 0.355, "+", ORANGE, ORANGE, "random_assignment", 3.65),
        (FREE, 0, "o", BLUE, BLUE, "correct", 3.3),
    ]:
        pts = [100 * vals[m, arm][field] for m in MODELS]
        if min(pts) < 0 or max(pts) > 30:
            raise ValueError("Check reversal axis")
        ax.plot(pts, y + dy, shape, mec=colour, mfc=face, mew=0.87, ms=size, zorder=3)
    panel(fig, 1, 184, "d", "Continuous responses   ·   Matched expression − reassigned expression")
    text(fig, 168.5, 191, "Difference [95% interval]", 7.3, weight="bold", ha="right")
    ci = index(
        [
            r
            for r in data["Continuous intervals"]
            if r["gap"] == 0 and r["measure"] == "E_minus_reassigned"
        ],
        "model",
    )
    main = index([r for r in data["Continuous ranking"] if r["gap"] == 0], "model")
    models = [m for m in MODELS if (m,) in ci]
    assert len(models) == len(ci) == 5
    bottom = axes(fig, 26.5, 193, 90, 22)
    bottom.set_xlim(-0.025, 0.095)
    bottom.set_ylim(4.5, -0.5)
    bottom.set_yticks(range(5), models)
    bottom.set_xticks(
        [-0.02, 0, 0.02, 0.04, 0.06, 0.08], ["−0.02", "0", "+0.02", "+0.04", "+0.06", "+0.08"]
    )
    bottom.set_xlabel("Continuous concordance difference")
    reference(bottom, 0)
    for i, m in enumerate(models):
        r = ci[m,]
        s = main[m,]
        v, a, b = [r[k] for k in ("estimate", "p025", "p975")]
        same(v, s["E"] - s["reassigned"], m)
        same(r["draws"], 5000, m)
        same(r["comparisons"], s["comparisons"], m)
        assert -0.025 < a < b < 0.095
        bottom.hlines(i, a, b, color=ORANGE, lw=1.1)
        bottom.plot(v, i, "s", mec=ORANGE, mfc="white", mew=1, ms=4.4)
        for x, value in [(129, label(v)), (149.3, "[" + label(a) + ","), (168.5, label(b) + "]")]:
            text(fig, x, 193 + 22 * (i + 0.5) / 5, value, 7.45, ha="right")
    return fig


if __name__ == "__main__":
    args, data = inputs(
        __doc__,
        "Within pairs",
        "Within folds",
        "Paired intervals",
        "Reversals",
        "Joint deletions",
        "Order replay",
        "Continuous intervals",
        "Continuous ranking",
    )
    save(draw(data), args, "Figure2")
