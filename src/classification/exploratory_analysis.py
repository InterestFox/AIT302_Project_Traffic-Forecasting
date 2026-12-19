
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .plot_style import BLUE, ROSE, GOLD
from .data_preprocessing import (
    TARGET,
    SPEED_THRESHOLD,
    NUMERIC_FEATURES
)


def plot_speed_distribution(train, figures_dir, results_dir):
    """Analyse the training speed distribution."""

    speed = train["target_speed_next15"]

    median_speed = speed.median()
    mean_speed = speed.mean()

    reference_share = speed.between(
        55, 65, inclusive="both"
    ).mean()

    congested_share = (
        speed < SPEED_THRESHOLD
    ).mean()

    summary = pd.DataFrame([{
        "Mean Speed (mph)": mean_speed,
        "Median Speed (mph)": median_speed,
        "Reference Speed (mph)": 60,
        "Congestion Threshold (mph)": SPEED_THRESHOLD,
        "Speed 55-65 mph (%)": reference_share * 100,
        "Congested (%)": congested_share * 100
    }])

    summary.to_csv(
        results_dir / "speed_summary.csv",
        index=False
    )

    print("\nTraining Speed Analysis")
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        speed,
        bins=40,
        color=BLUE,
        edgecolor="white"
    )

    ax.axvspan(
        55,
        65,
        color="green",
        alpha=0.12,
        label="Reference range: 55-65 mph"
    )

    ax.axvline(
        SPEED_THRESHOLD,
        color=ROSE,
        linestyle="--",
        linewidth=2,
        label="Congestion threshold: 45 mph"
    )

    ax.axvline(
        median_speed,
        color="#9A762D",
        linestyle=":",
        linewidth=2,
        label=f"Median: {median_speed:.2f} mph"
    )

    ax.set_title("Training Set: Future 15-Minute Speed")
    ax.set_xlabel("Average Speed (mph)")
    ax.set_ylabel("Frequency")

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        figures_dir / "01_speed_distribution.png",
        dpi=300
    )

    plt.close(fig)


def analyse_class_distribution(df, figures_dir, results_dir):
    """Calculate and visualise congestion class imbalance."""

    counts = pd.crosstab(
        df["split"],
        df[TARGET]
    )

    counts = counts.reindex(
        index=["train", "val", "test"],
        columns=[0, 1],
        fill_value=0
    )

    counts.columns = [
        "Non-Congested",
        "Congested"
    ]

    summary = counts.copy()

    summary["Total"] = summary.sum(axis=1)

    summary["Congested (%)"] = (
        summary["Congested"]
        / summary["Total"]
        * 100
    )

    summary["Non-Congested (%)"] = (
        summary["Non-Congested"]
        / summary["Total"]
        * 100
    )

    summary.to_csv(
        results_dir / "class_distribution.csv"
    )

    print("\nClass Distribution")
    print(summary.to_string())

    ax = counts.plot(
        kind="bar",
        figsize=(9, 6),
        color=[BLUE, ROSE],
        width=0.7
    )

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    ax.set_title("Congestion Class Distribution")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Number of Samples")

    ax.set_xticklabels(
        ["Training", "Validation", "Testing"],
        rotation=0
    )

    ax.set_ylim(0, counts.to_numpy().max() * 1.15)

    ax.legend()

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        figures_dir / "02_class_distribution.png",
        dpi=300
    )

    plt.close(fig)

    # Percentage-based class distribution
    proportions = counts.div(
        counts.sum(axis=1),
        axis=0
    ) * 100

    ax = proportions.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5),
        color=[BLUE, ROSE]
    )

    ax.set_title("Congestion Class Proportions")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)

    ax.set_xticklabels(
        ["Training", "Validation", "Testing"],
        rotation=0
    )

    for i, (non, con) in enumerate(proportions.to_numpy()):
        ax.text(i, non/2, f"{non:.2f}%", ha="center", va="center", color="white", weight="medium")
        ax.text(i, 102, f"{con:.2f}% congested\n(n={counts.iloc[i, 1]:,})", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        figures_dir / "03_class_proportions.png",
        dpi=300
    )

    plt.close(fig)

    return summary


def plot_correlation(train, figures_dir, results_dir):
    """Examine numerical feature correlations on training data."""

    correlation = train[NUMERIC_FEATURES].corr()

    correlation.to_csv(
        results_dir / "feature_correlation.csv"
    )

    fig, ax = plt.subplots(figsize=(15, 12))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9},
        square=True,
        ax=ax
    )

    ax.set_title("Training Feature Correlation Matrix")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "04_feature_correlation.png",
        dpi=300
    )

    plt.close(fig)


def run_eda(df, train, figures_dir, results_dir):
    """Run all exploratory data analysis functions."""

    plot_speed_distribution(
        train, figures_dir, results_dir
    )

    analyse_class_distribution(
        df, figures_dir, results_dir
    )

    plot_correlation(
        train, figures_dir, results_dir
    )

    print("\nExploratory data analysis completed.")
