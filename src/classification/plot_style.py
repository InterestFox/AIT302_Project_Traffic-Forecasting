"""Shared publication-style settings for Member C figures."""
import matplotlib.pyplot as plt

BLUE = "#4477AA"
ROSE = "#CC6677"
GOLD = "#DDCC77"
GREY = "#BBBBBB"
SKY = "#88CCEE"

def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "medium",
        "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": "#E2E6EA", "grid.linewidth": 0.6,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.bbox": "tight",
        "axes.prop_cycle": plt.cycler(color=[BLUE, ROSE, GOLD, GREY, SKY]),
    })
