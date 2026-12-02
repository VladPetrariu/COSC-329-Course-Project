"""Draw the result charts for the README and the report.

Reads the committed results in evaluation/results/ and writes four PNGs to
report/figures/:

    ngram_accuracy.png    accuracy vs n for the letter and word n-grams
    model_comparison.png  the best model of each type
    ast_parts.png         what each part of the AST model adds, for keywords and names
    typing_robot.png      keystrokes the typing robot saved with each editor model

Colors come from a validated categorical palette (blue, orange). Every chart has
a table with the same numbers in the README.

Usage (from the repository root):
    python -m evaluation.plots
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as BarPath  # noqa: E402

from evaluation.prediction_points import load_points  # noqa: E402
from evaluation.run_eval import RESULTS_DIR  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent.parent / "report" / "figures"
DPI = 200
PX = DPI / 96  # one screen pixel, in image pixels

# Validated palette (categorical slots 1 and 2) and chart ink.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, DE_EMPHASIS = "#e1e0d9", "#c3c2b7", "#c3c2b7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def read_csv(name):
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def keyword_name_accuracy(predictions, column):
    """Return (accuracy on keyword targets, accuracy on name targets) for one model."""
    is_keyword = {p.id: p.is_keyword for p in load_points()}
    hits = {True: [0, 0], False: [0, 0]}
    for row in predictions:
        group = hits[is_keyword[int(row["id"])]]
        group[0] += row[column] == row["target"]
        group[1] += 1
    return hits[True][0] / hits[True][1], hits[False][0] / hits[False][1]


# --- drawing helpers ---------------------------------------------------------

def _figure(width, height, title, subtitle, left, bottom):
    """A figure with a title and subtitle at the top left; margins in inches."""
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    fig.text(0.18 / width, 1 - 0.16 / height, title, ha="left", va="top",
             fontsize=13, color=INK, weight="bold")
    fig.text(0.18 / width, 1 - 0.50 / height, subtitle, ha="left", va="top",
             fontsize=9.5, color=INK_2)
    fig.subplots_adjust(left=left / width, right=1 - 0.35 / width,
                        top=1 - 1.0 / height, bottom=bottom / height)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def _percent_ticks(axis, top):
    ticks = [t / 100 for t in range(0, round(top * 100) + 1, 10)]
    axis.set_ticks(ticks)
    axis.set_ticklabels([f"{t:.0%}" for t in ticks])


def _bar_path(y, value, height, rx, ry):
    """Outline of a horizontal bar: square at the baseline (x = 0), rounded at the end."""
    rx, ry = min(rx, value / 2), min(ry, height / 2)
    k = 0.5523  # control-point distance for a quarter circle
    end = value
    vertices = [
        (0, y), (end - rx, y),
        (end - rx + k * rx, y), (end, y + ry - k * ry), (end, y + ry),
        (end, y + height - ry),
        (end, y + height - ry + k * ry), (end - rx + k * rx, y + height), (end - rx, y + height),
        (0, y + height), (0, y),
    ]
    codes = [BarPath.MOVETO, BarPath.LINETO,
             BarPath.CURVE4, BarPath.CURVE4, BarPath.CURVE4,
             BarPath.LINETO,
             BarPath.CURVE4, BarPath.CURVE4, BarPath.CURVE4,
             BarPath.LINETO, BarPath.CLOSEPOLY]
    return BarPath(vertices, codes)


class _HBars:
    """Horizontal bars on rows 0..n-1 (top to bottom), sized in screen pixels:
    a 4px rounded end and the value printed 6px past the tip."""

    def __init__(self, ax, labels, top):
        self.ax = ax
        ax.set_xlim(0, top)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        _percent_ticks(ax.xaxis, top)
        ax.grid(axis="x", color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)
        ax.figure.canvas.draw()  # fix the layout so pixel sizes are known
        box = ax.get_window_extent()
        self.px_x = box.width / top
        self.px_y = box.height / len(labels)

    def bar(self, center, value, thickness_px, color):
        height = thickness_px * PX / self.px_y
        path = _bar_path(center - height / 2, value, height, 4 * PX / self.px_x, 4 * PX / self.px_y)
        self.ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))
        self.ax.text(value + 6 * PX / self.px_x, center, f"{value:.1%}", va="center",
                     ha="left", color=INK, fontsize=9.5)

    def row_height_px(self):
        return self.px_y / PX


def _axis_top(values):
    """The axis end: the next 10% step with room for the value labels."""
    return math.ceil((max(values) + 0.07) * 10) / 10


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- the charts --------------------------------------------------------------

def plot_ngram_accuracy(path):
    rows = read_csv("ngram_results.csv")
    fig, ax = _figure(8, 4.6, "N-gram accuracy by context length",
                      "Share of the 2,000 test words predicted exactly. Solid: with back-off; "
                      "dashed: without.", left=0.65, bottom=0.6)
    fig.subplots_adjust(right=1 - 1.75 / 8)  # room for the end labels
    ns = list(range(1, 11))
    series = [
        ("word", "yes", BLUE, "-", "Word, back-off"),
        ("word", "no", BLUE, (0, (4, 2.5)), "Word, no back-off"),
        ("letter", "yes", ORANGE, "-", "Letter, back-off"),
        ("letter", "no", ORANGE, (0, (4, 2.5)), "Letter, no back-off"),
    ]
    handles = []
    for model, backoff, color, style, label in series:
        acc = [float(next(r["accuracy"] for r in rows if r["model"] == model
                          and r["n"] == str(n) and r["backoff"] == backoff)) for n in ns]
        ax.plot(ns, acc, color=color, linestyle=style, linewidth=1.5, solid_capstyle="round",
                dash_capstyle="round", marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"{label}  {acc[-1]:.1%}", (10, acc[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
        handles.append(Line2D([0], [0], color=color, linestyle=style, linewidth=1.5))
    ax.set_xticks(ns)
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(0, 0.32)
    _percent_ticks(ax.yaxis, 0.30)
    ax.set_xlabel("n (the model sees the previous n − 1 tokens or characters)")
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.legend(handles, [s[4] for s in series], loc="upper left", frameon=False, fontsize=9,
              labelcolor=INK_2, handlelength=3.2)
    _save(fig, path)


def plot_model_comparison(path):
    ngram = read_csv("ngram_results.csv")
    ast = {r["variant"]: r for r in read_csv("ast_results.csv")}

    def ngram_acc(model):
        return float(next(r["accuracy"] for r in ngram
                          if r["model"] == model and r["n"] == "10" and r["backoff"] == "yes"))

    labels = ["Letter 10-gram", "Word 10-gram", "AST model"]
    values = [ngram_acc("letter"), ngram_acc("word"),
              float(ast["file_names+syntax_check"]["accuracy"])]
    fig, ax = _figure(8, 3.0, "The AST model predicts the most words",
                      "Best model of each type (n-grams with back-off): share of the 2,000 test "
                      "words predicted exactly.", left=1.35, bottom=0.45)
    bars = _HBars(ax, labels, _axis_top(values))
    for i, (value, color) in enumerate(zip(values, [DE_EMPHASIS, DE_EMPHASIS, BLUE])):
        bars.bar(i, value, 24, color)
    _save(fig, path)


def plot_ast_parts(path):
    preds = read_csv("ast_predictions.csv")
    variants = [
        ("ngram_only", "Word 10-gram only"),
        ("syntax_check", "+ syntax check"),
        ("file_names", "+ names from the file"),
        ("file_names+syntax_check", "AST model (both)"),
    ]
    values = [keyword_name_accuracy(preds, column) for column, _ in variants]
    fig, ax = _figure(8, 4.4, "What each part of the AST model adds",
                      "Accuracy on keywords (504 test words) and on names (1,496), "
                      "with each part switched on or off.", left=1.75, bottom=0.95)
    bars = _HBars(ax, [label for _, label in variants], _axis_top([v for pair in values for v in pair]))
    thickness, gap = 16, 2  # px: two bars per row with a 2px surface gap
    offset = (thickness + gap) / 2 * PX / bars.px_y
    for i, (keywords, names) in enumerate(values):
        bars.bar(i - offset, keywords, thickness, BLUE)
        bars.bar(i + offset, names, thickness, ORANGE)
    ax.legend([Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=ORANGE)],
              ["Keywords", "Names"], loc="upper left", bbox_to_anchor=(0, -0.12),
              ncol=2, frameon=False, fontsize=9, labelcolor=INK_2)
    _save(fig, path)


def plot_typing_robot(path):
    rows = read_csv("typing_simulation.csv")
    labels = [r["model"].replace(" (most accurate)", "") for r in rows]
    values = [float(r["saved_word_share"]) for r in rows]
    colors = [BLUE if "AST" in label else DE_EMPHASIS for label in labels]
    fig, ax = _figure(8, 3.4, "Keystrokes the typing robot saved in the editor",
                      "Share of the letters inside words that suggestions typed instead "
                      "(1,000 lines from 10 test files).", left=1.35, bottom=0.45)
    bars = _HBars(ax, labels, _axis_top(values))
    for i, (value, color) in enumerate(zip(values, colors)):
        bars.bar(i, value, 24, color)
    _save(fig, path)


CHARTS = {
    "ngram_accuracy.png": plot_ngram_accuracy,
    "model_comparison.png": plot_model_comparison,
    "ast_parts.png": plot_ast_parts,
    "typing_robot.png": plot_typing_robot,
}


def main(out_dir=FIGURES_DIR):
    for name, draw in CHARTS.items():
        draw(Path(out_dir) / name)
        print(f"Saved {Path(out_dir) / name}")


if __name__ == "__main__":
    main()
