"""Small matplotlib helpers shared by the Phase 5 · Part 2 experiments.

Style: white surface, recessive grid, 2px lines, 8px markers with a white
ring, a shaded 95% interval, and a direct label at the end of every line
(two of the colours are below 3:1 contrast on white, so the label, not the
colour alone, says which line is which). The terminal tables printed by each
script are the table view of the same numbers.
"""

import math

import matplotlib

matplotlib.use("Agg")  # write PNG files, no window
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def wilson(successes, n, z=1.96):
    """95% interval for a proportion (better than +-2 SE when p is near 0 or 1)."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mean_ci(values, z=1.96):
    """Mean and 95% interval (normal approximation) of a list of numbers."""
    values = [v for v in values if not math.isnan(v)]
    n = len(values)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    m = sum(values) / n
    if n == 1:
        return (m, m, m)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    half = z * sd / math.sqrt(n)
    return (m, m - half, m + half)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)


def line(ax, x, y, lo, hi, color, label):
    """One series: line + ringed markers + shaded 95% band.
    Returns (x, y, label) for label_ends()."""
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label=label, zorder=3)
    return (x[-1], y[-1], label)


def reference(ax, y, color, label, x_start, x_end):
    """A dashed line for a value that has no x (e.g. a strategy), drawn over
    the same x-range as the data so its end label has free space.
    Returns (x, y, label) for label_ends()."""
    ax.plot([x_start, x_end], [y, y], color=color, linewidth=2, linestyle=(0, (4, 3)),
            label=label, zorder=2)
    return (x_end, y, label)


def label_ends(ax, items, min_gap=0.07):
    """Write each series' name just right of its last point, nudging labels
    apart so they never overlap. Call it after setting the y-limits.
    *min_gap* is a fraction of the y-axis height."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    items = sorted(items, key=lambda it: it[1])
    placed = []
    for x, y, text in items:
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
    # if the top label ran past the axis, shift the whole stack down
    overflow = placed[-1] - (hi - gap / 2) if placed else 0
    for (x, _, text), y in zip(items, placed):
        ax.annotate(text, (x, y - max(0, overflow)), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)


def figure(n_panels):
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.6), squeeze=False)
    fig.patch.set_facecolor("white")
    return fig, list(axes[0])


def save(fig, path, title, note, legend_ax=None):
    """Title top-left, one legend row under it (taken from *legend_ax*),
    a note at the bottom, then write the PNG."""
    fig.suptitle(title, x=0.01, y=0.98, ha="left", fontsize=12, color=TEXT)
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93),
                   ncol=len(labels), frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.text(0.01, 0.005, note, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))
    fig.savefig(path, dpi=150)
    plt.close(fig)
