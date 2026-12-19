"""Shared matplotlib style so every figure in the report/PPT looks consistent."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots (fixed order, never cycled) + ink/surface colours
C = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
    "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb",
    "muted": "#b9b8b2",
}
SERIES = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"]]


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"],
        "axes.titlecolor": C["ink"], "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": C["grid"],
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": C["ink2"], "ytick.color": C["ink2"], "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 1.6, "axes.prop_cycle": plt.cycler(color=SERIES),
        "font.family": "DejaVu Sans",
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")
