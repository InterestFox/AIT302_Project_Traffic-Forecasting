import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from .data_preprocessing import SPEED_THRESHOLD
from .evaluation import calculate_metrics
from .plot_style import BLUE, ROSE, GOLD, GREY, SKY


def build_persistence_baseline(test):
    """Predict future congestion based only on current speed."""
    y_true = test["target_congested_next15"].to_numpy()
    y_pred = (test["speed_t0"].to_numpy() < SPEED_THRESHOLD).astype(int)

    # Binary score version
    y_score_binary = y_pred.astype(float)

    # Continuous score version for AP comparison:
    # lower current speed => higher congestion risk
    y_score_continuous = -test["speed_t0"].to_numpy()

    return y_true, y_pred, y_score_binary, y_score_continuous


def compare_baselines(
    test,
    fisher_pred,
    fisher_prob,
    majority_df,
    results_dir,
    figures_dir
):
    """Compare Majority, Persistence and Fisher LDA."""

    y_true, persistence_pred, persistence_score_binary, persistence_score_cont = \
        build_persistence_baseline(test)

    fisher_metrics = calculate_metrics(
        y_true, fisher_pred, fisher_prob
    )

    persistence_metrics = calculate_metrics(
        y_true, persistence_pred, persistence_score_binary
    )

    # Additional AP comparison using continuous speed
    persistence_cont_ap = average_precision_score(
        y_true, persistence_score_cont
    )

    persistence_row = {
        "Model": "Persistence Baseline",
        "Split": "test",
        "Samples": len(y_true),
        **persistence_metrics
    }

    fisher_row = {
        "Model": "Fisher LDA",
        "Split": "test",
        "Samples": len(y_true),
        **fisher_metrics
    }

    comparison = pd.concat(
        [
            majority_df,
            pd.DataFrame([persistence_row]),
            pd.DataFrame([fisher_row])
        ],
        ignore_index=True
    )

    comparison.to_csv(
        results_dir / "baseline_comparison.csv",
        index=False
    )

    # Save AP comparison with continuous speed
    ap_comparison = pd.DataFrame([
        {
            "Method": "Class Prevalence (Random Reference)",
            "Average Precision": np.mean(y_true)
        },
        {
            "Method": "Persistence Baseline (Binary Score)",
            "Average Precision": persistence_metrics["Average Precision"]
        },
        {
            "Method": "Current Speed Risk Score (Continuous)",
            "Average Precision": persistence_cont_ap
        },
        {
            "Method": "Fisher LDA Probability",
            "Average Precision": fisher_metrics["Average Precision"]
        }
    ])

    ap_comparison.to_csv(
        results_dir / "average_precision_comparison.csv",
        index=False
    )

    # Save persistence confusion matrix
    cm = confusion_matrix(y_true, persistence_pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["Actual Non-Congested", "Actual Congested"],
        columns=["Predicted Non-Congested", "Predicted Congested"]
    ).to_csv(
        results_dir / "persistence_confusion_matrix.csv"
    )

    # Grouped bars: metrics that expose minority-class performance.
    metrics = ["Precision", "Recall", "F1-score", "Balanced Accuracy", "MCC"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(metrics))
    for i, (name, color) in enumerate(zip(["Majority", "Persistence", "Fisher LDA"], [GREY, GOLD, BLUE])):
        vals = comparison.iloc[i][metrics].to_numpy(dtype=float)
        ax.bar(x + (i-1)*0.24, vals, width=0.23, label=name, color=color)
    ax.set_xticks(x, ["Precision", "Recall", "F1", "Balanced\naccuracy", "MCC"])
    ax.set_ylim(min(0, comparison[metrics].min().min()-0.05), 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Test-set classification performance")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_baseline_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = ["Class prevalence", "Persistence (binary)", "Current speed (continuous)", "Fisher LDA"]
    vals = ap_comparison["Average Precision"].to_numpy()
    bars = ax.barh(names, vals, color=[GREY, GOLD, SKY, BLUE])
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Average precision")
    ax.set_title("Average precision comparison | Test set")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_average_precision_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for score, name, color in [(fisher_prob, "Fisher LDA", BLUE), (persistence_score_cont, "Current speed", ROSE)]:
        precision, recall, _ = precision_recall_curve(y_true, score)
        ap = average_precision_score(y_true, score)
        ax.step(recall, precision, where="post", color=color, label=f"{name} (AP={ap:.3f})")
    ax.axhline(np.mean(y_true), color="gray", linestyle="--", label="Class prevalence")
    ax.set(xlim=(0,1), ylim=(0,1.03), xlabel="Recall", ylabel="Precision", title="Precision–recall comparison | Test set")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "test_precision_recall_comparison.png", dpi=300)
    plt.close(fig)

    return comparison, ap_comparison


def analyse_congestion_transitions(
    test,
    fisher_pred,
    results_dir,
    figures_dir
):
    """
    Analyse transition groups:
    current non-congested -> future non-congested
    current non-congested -> future congested
    current congested -> future non-congested
    current congested -> future congested
    """

    current_congested = (test["speed_t0"] < SPEED_THRESHOLD).astype(int).to_numpy()
    future_congested = test["target_congested_next15"].to_numpy()

    transition_df = test[[
        "time_utc",
        "station_id",
        "speed_t0",
        "target_speed_next15",
        "target_congested_next15"
    ]].copy()

    transition_df["current_congested"] = current_congested
    transition_df["future_congested"] = future_congested
    transition_df["predicted_congested"] = fisher_pred

    transition_labels = []
    for curr, fut in zip(current_congested, future_congested):
        if curr == 0 and fut == 0:
            transition_labels.append("Non-Congested -> Non-Congested")
        elif curr == 0 and fut == 1:
            transition_labels.append("Non-Congested -> Congested")
        elif curr == 1 and fut == 0:
            transition_labels.append("Congested -> Non-Congested")
        else:
            transition_labels.append("Congested -> Congested")

    transition_df["transition_type"] = transition_labels
    transition_df["correct_prediction"] = (
        transition_df["future_congested"] == transition_df["predicted_congested"]
    ).astype(int)

    transition_df.to_csv(
        results_dir / "test_transition_predictions.csv",
        index=False
    )

    summary = (
        transition_df
        .groupby("transition_type")
        .agg(
            Samples=("correct_prediction", "size"),
            Correct=("correct_prediction", "sum")
        )
        .reset_index()
    )
    summary["Recall / Accuracy Within Group"] = (
        summary["Correct"] / summary["Samples"]
    )

    summary.to_csv(
        results_dir / "congestion_transition_summary.csv",
        index=False
    )

    # Specific focus: future congested cases
    future_congested_subset = transition_df[
        transition_df["future_congested"] == 1
    ].copy()

    subgroup = (
        future_congested_subset
        .groupby("transition_type")
        .agg(
            Samples=("correct_prediction", "size"),
            Correct=("correct_prediction", "sum")
        )
        .reset_index()
    )
    subgroup["Recall"] = subgroup["Correct"] / subgroup["Samples"]

    subgroup.to_csv(
        results_dir / "future_congested_subgroup_recall.csv",
        index=False
    )

    # Plot all four transition groups; accuracy within group, not event recall.
    order = ["Non-Congested -> Non-Congested", "Non-Congested -> Congested", "Congested -> Non-Congested", "Congested -> Congested"]
    ordered = summary.set_index("transition_type").reindex(order)
    names = ["Stable non-congested", "New congestion", "Recovery", "Persistent congestion"]
    vals = ordered["Recall / Accuracy Within Group"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(names, vals, color=[BLUE, ROSE, ROSE, BLUE])
    labels = [f"{v:.1%} ({int(k)}/{int(n)})" if n > 0 else "N/A" for v,k,n in zip(vals, ordered.Correct, ordered.Samples)]
    ax.bar_label(bars, labels=labels, padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.35)
    ax.set_xticks(np.linspace(0,1,6), [f"{x:.0%}" for x in np.linspace(0,1,6)])
    ax.set_xlabel("Within-group correct classification rate")
    ax.set_title("Traffic state transitions | Test set")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_congestion_transition.png", dpi=300)
    plt.close(fig)

    # Save false negatives
    false_negatives = transition_df[
        (transition_df["future_congested"] == 1) &
        (transition_df["predicted_congested"] == 0)
    ].copy()

    false_negatives.to_csv(
        results_dir / "test_false_negatives.csv",
        index=False
    )

    return summary, subgroup


def analyse_selection_bias(
    full_df,
    results_dir,
    figures_dir
):
    """
    Compare excluded vs retained rows.
    Only use rows with available target labels.
    """

    bias_df = full_df.copy()

    bias_df["has_target"] = bias_df["target_congested_next15"].isin([0, 1]).astype(int)
    bias_df = bias_df[bias_df["has_target"] == 1].copy()

    bias_df["Retained"] = np.where(
        bias_df["model_row"] == 1,
        "Retained (model_row=1)",
        "Excluded (model_row=0)"
    )

    summary = (
        bias_df
        .groupby(["split", "Retained"])
        .agg(
            Samples=("target_congested_next15", "size"),
            Congested=("target_congested_next15", "sum")
        )
        .reset_index()
    )

    summary["Congested (%)"] = (
        summary["Congested"] / summary["Samples"] * 100
    )

    summary.to_csv(
        results_dir / "selection_bias_summary.csv",
        index=False
    )

    # Plot congestion rate comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=summary,
        x="split",
        y="Congested (%)",
        hue="Retained",
        order=["train", "val", "test"],
        hue_order=["Retained (model_row=1)", "Excluded (model_row=0)"],
        palette=[BLUE, ROSE],
        ax=ax
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=3)
    ax.set_ylim(0, summary["Congested (%)"].max()*1.22)
    ax.set_xticks(range(3), ["Training", "Validation", "Testing"])
    ax.set_title("Congestion prevalence by sample retention")
    ax.legend(title=None)
    ax.set_ylabel("Congested (%)")
    ax.set_xlabel("Dataset Split")
    fig.tight_layout()
    fig.savefig(
        figures_dir / "selection_bias_congestion_rate.png",
        dpi=300
    )
    plt.close(fig)

    return summary


def run_additional_analysis(
    full_df,
    test,
    fisher_pred,
    fisher_prob,
    majority_df,
    results_dir,
    figures_dir
):
    """Run all additional analyses."""

    comparison, ap_comparison = compare_baselines(
        test=test,
        fisher_pred=fisher_pred,
        fisher_prob=fisher_prob,
        majority_df=majority_df,
        results_dir=results_dir,
        figures_dir=figures_dir
    )

    transition_summary, future_congested_subgroup = analyse_congestion_transitions(
        test=test,
        fisher_pred=fisher_pred,
        results_dir=results_dir,
        figures_dir=figures_dir
    )

    selection_bias_summary = analyse_selection_bias(
        full_df=full_df,
        results_dir=results_dir,
        figures_dir=figures_dir
    )

    print("\nAdditional analysis completed.")
    print("\nBaseline comparison:")
    print(comparison.round(4).to_string(index=False))

    print("\nAverage precision comparison:")
    print(ap_comparison.round(4).to_string(index=False))

    print("\nCongestion transition summary:")
    print(transition_summary.round(4).to_string(index=False))

    print("\nSelection bias summary:")
    print(selection_bias_summary.round(4).to_string(index=False))

    return {
        "baseline_comparison": comparison,
        "average_precision_comparison": ap_comparison,
        "transition_summary": transition_summary,
        "future_congested_subgroup": future_congested_subgroup,
        "selection_bias_summary": selection_bias_summary
    }
