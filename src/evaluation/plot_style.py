"""Static diagnostic figures, blue-led publication-style diagnostic figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import matplotlib.dates as mdates
from textwrap import fill
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, confusion_matrix
from config import EVALUATION
from src.enhancement.config import R, D, Y, Z, SCENES, STATES, timed

BLUE, ORANGE, AQUA, VIOLET, NEUTRAL = "#2166AC", "#D99512", "#4F91C5", "#6963A6", "#A9AFB7"
INK, GRID, RED = "#000000", "#D9D9D9", ORANGE
GOLD = NEUTRAL
PAL = [BLUE, ORANGE, AQUA, VIOLET, NEUTRAL]
SEQUENTIAL = LinearSegmentedColormap.from_list("eda_blue", ["#F5F8FC", "#C6DDF0", "#6CA6D3", "#2166AC", "#08306B"])
DIVERGING = LinearSegmentedColormap.from_list("soft_diverging", [ORANGE, "#FAFAFA", BLUE])
MODEL_COLORS = {"M2": ORANGE, "M3": NEUTRAL, "M4-AR2": AQUA,
                "M5-4-R100": VIOLET, "M6-Adaptive": BLUE}
FLOW = ["M2", "M3", "M4-AR2", "M5-4-R100", "M6-Adaptive"]
CLS = ["C1", "C2-U-0.01", "C4-0.25", "C6-Local"]


def csv(name):
    folder = R if "/" in name else EVALUATION
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")


def apply_style():
    candidates = ["Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"]
    available = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in candidates if f in available), "DejaVu Serif")
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": font, "font.serif": candidates, "mathtext.fontset": "stix",
        "font.size": 12, "font.weight": "normal", "axes.titlesize": 14,
        "axes.titleweight": "semibold", "axes.labelsize": 12,
        "figure.titlesize": 14, "figure.titleweight": "semibold",
        "axes.titlepad": 10, "axes.labelpad": 6,
        "axes.prop_cycle": plt.cycler(color=PAL), "figure.facecolor": "white",
        "axes.facecolor": "white", "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#000000", "axes.linewidth": 0.9, "axes.axisbelow": True,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 4, "ytick.major.size": 4,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.color": INK, "ytick.color": INK,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.5, "lines.markersize": 5, "lines.markeredgewidth": 0.65,
        "patch.edgecolor": INK, "patch.linewidth": 0.7, "patch.force_edgecolor": False,
        "hatch.color": INK, "hatch.linewidth": 0.55,
        "legend.fontsize": 11, "legend.title_fontsize": 11, "legend.frameon": False,
        "figure.dpi": 160, "savefig.dpi": 600, "savefig.facecolor": "white",
        "savefig.transparent": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path",
    })
    print(f"Publication font: {font}")


def style_axis(ax, grid=None):
    for name, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(0.9)
    ax.tick_params(direction="in", length=4, top=False, right=False, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid in ("x", "y"):
        ax.grid(True, axis=grid, color=GRID, linewidth=0.5, alpha=0.8)
    return ax


def canvas(title, cols=1, width=9.6, height=4.6, rows=1):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height),
                             layout="constrained", squeeze=False)
    fig.suptitle(fill(title, 85), fontsize=15, fontweight="semibold", x=0.04, ha="left")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.16, wspace=0.12, hspace=0.14)
    for ax in axes.ravel():
        style_axis(ax)
    return fig, *axes.ravel()


def save(fig, name):
    # Render to memory first, then atomically replace the destination.
    from io import BytesIO
    import os
    import tempfile

    output = EVALUATION / "figures"
    output.mkdir(parents=True, exist_ok=True)
    try:
        for ext in ("png", "pdf", "svg"):
            path = output / f"{name}.{ext}"
            temp = None
            try:
                with BytesIO() as buffer:
                    fig.savefig(buffer, format=ext, dpi=300, bbox_inches="tight",
                                pad_inches=0.10, facecolor="white")
                    with tempfile.NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as f:
                        temp = f.name
                        f.write(buffer.getbuffer())
                os.replace(temp, path)
                print(f"Saved: {path.name}")
            except OSError as exc:
                raise OSError(f"Cannot save {path}. Check file locks, permissions and disk space: {exc}") from exc
            finally:
                if temp is not None and os.path.exists(temp):
                    os.unlink(temp)
    finally:
        plt.close(fig)


def heat(ax, z, labels, ylabels, fmt=".2f", lower=0, upper=1, cmap=SEQUENTIAL):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(0.9)
        spine.set_zorder(5)
    im = ax.imshow(z, cmap=cmap, vmin=lower, vmax=upper, aspect="equal")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ylabels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)
    for (i, j), v in np.ndenumerate(z):
        r, g, b, _ = im.cmap(im.norm(v))
        ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=12,
                color="white" if .299*r + .587*g + .114*b < .5 else INK)
    return im


def charts():
    apply_style()
    flow = csv("overall_flow_metrics")
    test = flow[flow.split == "test"].set_index("model")
    f = timed(EVALUATION / "aligned_flow_test.csv", "origin_time_utc")
    c = timed(EVALUATION / "aligned_classification_test.csv")
    fig, a, b = canvas("Flow forecast errors", 2, 10.5, 7.0)
    for ax, key in [(a, "MAE"), (b, "RMSE")]:
        vals = test[key]
        colors = [BLUE if n == "M6-Adaptive" else ORANGE if n == "M2" else NEUTRAL for n in vals.index]
        ax.hlines(vals.index, 0, vals, color=colors, linewidth=3, alpha=1)
        ax.scatter(vals, vals.index, c=colors, s=42, zorder=3)
        ax.set_title("(a) MAE" if key == "MAE" else "(b) RMSE")
        style_axis(ax, "x")
        ax.invert_yaxis()
        ax.set(xlabel=f"{key} (vehicles / 15 min)", xlim=(0, vals.max() * 1.23))
        for n, value in vals.items():
            ax.annotate(f"{value:.2f}", (value, n), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
    save(fig, "01_flow_errors")
    fig, a, b = canvas(
        "Validation-based model selection", 2, 9.6, 4.4
    )
    v = csv("M4/flow_val_metrics")
    a.plot([1, 2, 3], v.RMSE, "o-", color=BLUE, markeredgecolor="white", markersize=6)
    a.axhline(
        flow.query("model=='M2' and split=='val'").RMSE.iloc[0],
        ls="--",
        color=ORANGE,
        label="M2",
    )
    a.set(
        xticks=[1, 2, 3], xlabel="Residual AR order", ylabel="RMSE (vehicles / 15 min)"
    )
    a.scatter([int(np.argmin(v.RMSE))+1], [v.RMSE.min()], s=95, facecolors="none", edgecolors=BLUE, linewidth=1.5, zorder=5)
    a.legend()
    vl = csv("LDA/validation_candidates")
    z = vl[vl.model.str.startswith("C4")]
    b.plot(z.model.str[3:], z.Brier, "o-", color=BLUE, markeredgecolor="white", markersize=6)
    b.axhline(vl.Brier.iloc[0], ls="--", color=ORANGE, label="C1")
    b.set(xlabel="Covariance shrinkage", ylabel="Brier score")
    b.scatter([z.model.str[3:].iloc[int(np.argmin(z.Brier))]], [z.Brier.min()], s=95, facecolors="none", edgecolors=BLUE, linewidth=1.5, zorder=5)
    b.legend()
    a.set_title("(a) Residual AR order")
    b.set_title("(b) LDA covariance shrinkage")
    for ax in (a, b): style_axis(ax, "y")
    save(fig, "02_validation")
    fig, a = canvas(
        "Relative improvement in forecast RMSE", width=9, height=5.2
    )
    z = csv("enhancement_comparison").pivot(
        index="model", columns="split", values="RMSE_improvement_pct"
    )
    fixed = next(k for k in z.index if k in ("M6-AR", "M6-ARIMA", "M6-Triple"))
    lasso = next(k for k in z.index if k.startswith("M2-Lasso-"))
    z.loc[FLOW[1:] + [fixed, lasso], ["val", "test"]].plot.barh(
        ax=a, color=[BLUE, ORANGE], edgecolor=INK, linewidth=0.55, width=0.72
    )
    a.axvline(0, color=INK, lw=0.9, ls=":")
    a.legend(a.containers[:2], ["Validation", "Test"], loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    a.set(xlabel="RMSE reduction relative to M2 (%)", ylabel="")
    style_axis(a, "x")
    save(fig, "03_improvement")
    fig, a = canvas("Observed and predicted flow", width=12, height=4.2)
    r = f.asfreq("15min")
    for k, name, color, ls, lw, alpha in [
        ("M2", "M2", ORANGE, "--", 1.0, .85),
        ("M6-Adaptive", "M6 adaptive", MODEL_COLORS["M6-Adaptive"], "-", 1.5, 1.0),
        (Y, "Observed", INK, "-", .85, .8),
    ]:
        a.plot(r.index, r[k], lw=lw, label=name, color=color, ls=ls, alpha=alpha)
    a.set(ylabel="Vehicles / 15 min", xlabel="Forecast origin (UTC, November 2011)\nGaps indicate unevaluated origins")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    a.xaxis.set_major_locator(locator)
    a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    style_axis(a, "y")
    a.set_ylim(top=1.18 * r[Y].max())
    save(fig, "04_test_trace")
    fig, a, b = canvas("Residual autocorrelation (exact UTC lags)", 2, 9.6, 4.3)
    z = csv("M4/training_dependence")
    for k, h in z.groupby("minutes"):
        a.plot(k * h.lag, h.ACF, "o--", markeredgecolor="white", label=f"{k} min grid")
    a.set(
        xlim=(0, 62),
        xlabel="Elapsed time (min)",
        title="(a) Expanding training forecasts",
        ylabel="Residual autocorrelation",
    )
    for k, h in csv("M4/test_dependence").groupby("series"):
        b.plot(h.lag, h.ACF, "o--", markeredgecolor="white", label=k)
    b.set(
        xlabel="Lag (15 min)",
        title="(b) Before and after correction",
        ylabel="Residual autocorrelation",
    )
    for ax in [a, b]:
        style_axis(ax, "y")
        ax.legend()
        ax.axhline(0, lw=0.7, color=INK)
    save(fig, "05_residual_acf")
    fig, a = canvas(
        "Test errors by traffic period  |  Portland local time", width=10, height=4.5
    )
    z = csv("scenario_performance_comparison").query(
        "split=='test' and grouping=='scene'"
    )
    counts = z.groupby("segment").n.first()
    z.pivot(index="segment", columns="model", values="RMSE").loc[SCENES, FLOW].plot.bar(
        ax=a, rot=0, width=0.78, color=[MODEL_COLORS[m] for m in FLOW], edgecolor="white", linewidth=0.6
    )
    a.set(ylabel="RMSE (vehicles / 15 min)", xlabel="", ylim=(0, max(160, z.RMSE.max()*1.12)))
    a.set_xticklabels([f"{k}\n(n = {counts[k]})" for k in SCENES])
    a.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=10)
    style_axis(a, "y")
    save(fig, "06_period_errors")
    fig, *axes = canvas("Classification outcomes", cols=2, rows=2, width=7.6, height=7.2)
    matrices = [confusion_matrix(c[Z], c[k], labels=[0, 1]) for k in CLS]
    vmax = max(mat.max() for mat in matrices)
    for i, (ax, k, mat) in enumerate(zip(axes, CLS, matrices)):
        im = heat(ax, mat, ["Free", "Busy"], ["Free", "Busy"], "d", 0, vmax)
        ax.set(title=f"({chr(97+i)}) {k}", xlabel="Predicted state", ylabel="Observed state")
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.04, label="Number of observations")
    save(fig, "07_confusion")
    fig, a = canvas(
        "Precision–recall trade-off",
        width=7.8,
        height=5.0,
    )
    metrics = (
        csv("overall_classification_metrics").query("split=='test'").set_index("model")
    )
    cls_colors = dict(zip(CLS, ["#163F70", ORANGE, VIOLET, "#3989C4"]))
    line_styles = dict(zip(CLS, ["-", "--", "-.", ":"]))
    for k, color in cls_colors.items():
        r = metrics.loc[k]
        if k.startswith("C2"):
            a.scatter(
                r.Recall,
                r.Precision,
                s=65,
                marker="x",
                label="C2 uniform on C1 curve",
                color=color,
                zorder=4,
            )
        else:
            p, rec, _ = precision_recall_curve(c[Z], c[k + "_p"])
            a.step(rec, p, where="post", label=f"{k} (AP = {r.AP:.3f})", color=color, linestyle=line_styles[k], linewidth=1.7)
            a.scatter(r.Recall, r.Precision, color=color, s=36, edgecolor="white", linewidth=0.65, zorder=3)
    a.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03))
    a.legend(loc="lower left", frameon=False)
    style_axis(a, "y")
    save(fig, "08_precision_recall")
    fig, a, b = canvas(
        "Transition detection and false alarms", 2, 12, 5.5
    )
    ids = CLS[:2] + ["C2-S-0.005-0.95", "C3-Both", "C4-0.25", "C5", "C6-Local"]
    idx = np.arange(len(ids))
    for offset, key, name in [
        (-0.18, "Onset", "New congestion"),
        (0.18, "Recovery", "Recovery"),
    ]:
        m = metrics.loc[ids]
        bars = a.barh(idx + offset, 100 * m[key + "_rate"], 0.33, label=name, color=BLUE if key == "Onset" else AQUA, edgecolor=INK, linewidth=0.55)
        a.bar_label(
            bars,
            labels=[f"{u}/{v}" for u, v in zip(m[key + "_correct"], m[key + "_n"])],
            padding=3,
            fontsize=10,
        )
    a.set(
        yticks=idx,
        yticklabels=ids,
        xlim=(0, max(58, 100 * max(m.Onset_rate.max(), m.Recovery_rate.max()) + 14)),
        xlabel="Correct within transition (%)",
    )
    a.legend(loc="upper right", fontsize=10)
    a.invert_yaxis()
    bars = b.barh(
        idx,
        100 * m.FPR,
        color=[BLUE if x <= 0.01 else ORANGE for x in m.FPR],
        height=0.58, edgecolor=INK, linewidth=0.55,
    )
    b.bar_label(
        bars,
        labels=[f"{n} FP" for n in m.FP],
        label_type="edge", padding=3, color=INK, fontsize=10,
    )
    b.axvline(1, color=INK, ls="--", label="Validation limit (1%)")
    b.set(yticks=[], xlim=(0, max(2.05, 100 * m.FPR.max() + 0.5)), xlabel="False positives / actual free (%)")
    b.invert_yaxis()
    b.legend(loc="upper right", fontsize=10)
    a.set_title("(a) Transition detection")
    b.set_title("(b) False-positive rate")
    for ax in (a, b): style_axis(ax, "x")
    save(fig, "09_transitions")
    fig, a, b = canvas(
        "Validation threshold sensitivity", 2, 11
    )
    z = vl[vl.model.str.startswith("C2-U")]
    for k, color, marker in zip(["Recall", "Precision", "MCC"], PAL, ["o", "D", "^"]):
        a.plot(z.threshold_free, z[k], marker=marker, color=color, markeredgecolor="white", label=k)
    a.set(
        xscale="log",
        xlabel="Uniform threshold (log scale)",
        ylabel="Score",
        ylim=(0.70, 0.96),
    )
    a.legend()
    for k, h in vl[vl.model.str.startswith("C2-S")].groupby("threshold_busy"):
        b.plot(h.FP, h.Onset_correct, "o-", markeredgecolor="white", label=f"Busy threshold {k}")
    b.set(
        xlabel="False positives",
        ylabel="New congestion correctly detected",
        xlim=(5, 18),
    )
    b.legend()
    a.set_title("(a) Uniform threshold")
    b.set_title("(b) State-dependent threshold")
    for ax in (a, b): style_axis(ax, "y")
    b.xaxis.set_major_locator(MaxNLocator(integer=True))
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, "10_thresholds")
    fig, a, b = canvas("Validation feature ablation (threshold = 0.5)", 2, 10.5, 4.8)
    z = csv("LDA/ablation")
    for i, (ax, metric) in enumerate([(a, "AP"), (b, "MCC")]):
        y = np.arange(len(z))
        ax.hlines(y, z[metric].min(), z[metric], color=NEUTRAL, linewidth=2)
        ax.scatter(z[metric], y, s=65, c=[BLUE if v == z[metric].max() else VIOLET for v in z[metric]], edgecolor="white", linewidth=.8, zorder=3)
        for yy, value in zip(y, z[metric]):
            ax.annotate(f"{value:.3f}", (value, yy), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
        ax.margins(x=.22, y=.15)
        ax.set_yticks(y, z.model)
        ax.invert_yaxis()
        ax.set(xlabel=metric, title=f"({chr(97+i)}) {metric}")
        style_axis(ax, "x")
    save(fig, "11_ablation")
    fig, a, b = canvas(
        "Probability calibration (bubble area scales with bin size)",
        2,
        10,
        5.6,
    )
    for ax, s, title in [(a, "val", "Validation"), (b, "test", "Test")]:
        z = csv("LDA/reliability_" + s)
        ax.plot([0, 1], [0, 1], ls=":", color=INK, linewidth=1, label="Perfect calibration")
        for k in ["C1", "C4-0.25", "C6-Local"]:
            color = cls_colors[k]
            sub = z[z.model == k]
            ax.scatter(
                sub.predicted,
                sub.observed,
                s=14 + 4 * np.sqrt(sub.n),
                alpha=0.95,
                color=color, edgecolor="white", linewidth=0.65,
                label=k,
            )
        ax.set(
            title=f"(a) {title}" if s == "val" else f"(b) {title}",
            xlabel="Mean predicted probability",
            ylabel="Observed congestion fraction",
        )
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal", adjustable="box")
        style_axis(ax, "y")
        ax.legend(loc="lower right", fontsize=10)
    save(fig, "12_reliability")
    fig, a = canvas("Validation forecast error correlation", width=6.2, height=4.8)
    z = csv("M6/error_correlations").set_index("model")
    im = heat(a, z.to_numpy(), z.columns, z.index, ".3f", 0.7, 1, cmap=SEQUENTIAL)
    fig.colorbar(im, ax=a, shrink=.85, ticks=[.7, .8, .9, 1], label="Correlation coefficient")
    save(fig, "13_error_correlation")
    fig, a = canvas("Scenario weights learned on validation data", width=9)
    z = csv("M6/scene_weights")
    z[["M2", "AR", "ARIMA"]].plot.barh(stacked=True, ax=a, color=[ORANGE, BLUE, AQUA], edgecolor=INK, linewidth=.55, width=.65)
    for container, color in zip(a.containers, [INK, "white", INK]):
        a.bar_label(container, labels=[f"{v:.0%}" if v >= .10 else "" for v in container.datavalues], label_type="center", fontsize=10, color=color)
    a.set_yticklabels(
        [
            f"{r.scene}  (n={r.n})" + ("  fallback" if r.fallback else "")
            for r in z.itertuples()
        ]
    )
    a.set(xlim=(0, 1), xlabel="Forecast weight")
    a.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    a.invert_yaxis()
    save(fig, "14_weights")
    fig, a = canvas("Daily contribution to forecast error reduction (M6 adaptive vs M2)", width=10)
    se = (f.M2 - f[Y]) ** 2 - (f["M6-Adaptive"] - f[Y]) ** 2
    z = se.groupby(f.time_local.str[:10]).sum() / 1000
    a.vlines(z.index.str[5:], 0, z, color=np.where(z >= 0, BLUE, ORANGE), linewidth=3)
    a.scatter(z.index.str[5:], z, c=np.where(z >= 0, BLUE, ORANGE), s=55, zorder=3)
    a.axhline(0, color=INK, lw=0.8)
    a.set(
        xlabel="Portland date in 2011   •   Positive values favour M6",
        ylabel="SSE reduction (thousand vehicles²)",
    )
    a.tick_params(axis="x", rotation=35)
    style_axis(a, "y")
    save(fig, "15_daily_contribution")
