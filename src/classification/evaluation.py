import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score
)

from .fisher_lda import get_lda_projection


def calculate_metrics(y_true, y_pred, y_prob):
    """Calculate binary classification metrics."""

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "Average Precision": average_precision_score(
            y_true, y_prob
        ),
        "MCC": matthews_corrcoef(y_true, y_pred)
    }

    # ROC-AUC requires both classes to be present
    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["ROC-AUC"] = np.nan

    return metrics


def plot_confusion_matrix(
    y_true,
    y_pred,
    split_name,
    figures_dir,
    results_dir
):
    """Generate and save raw and normalized confusion matrices."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Non-Congested",
            "Actual Congested"
        ],
        columns=[
            "Predicted Non-Congested",
            "Predicted Congested"
        ]
    )

    cm_df.to_csv(
        results_dir / f"{split_name}_confusion_matrix.csv"
    )

    # Raw confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Congested", "Congested"],
        yticklabels=["Non-Congested", "Congested"],
        annot_kws={"size": 16},
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(
        f"Fisher LDA Confusion Matrix - {split_name.title()}"
    )

    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{split_name}_confusion_matrix.png",
        dpi=300
    )
    plt.close(fig)

    # Normalized confusion matrix (row-normalized)
    cm_normalized = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) != 0)

    cm_normalized_df = pd.DataFrame(
        cm_normalized,
        index=[
            "Actual Non-Congested",
            "Actual Congested"
        ],
        columns=[
            "Predicted Non-Congested",
            "Predicted Congested"
        ]
    )

    cm_normalized_df.to_csv(
        results_dir / f"{split_name}_normalized_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    labels = np.array([[f"{cm_normalized[i,j]:.2%}\n({cm[i,j]:,})" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm_normalized,
        annot=labels,
        fmt="",
        cmap="Blues",
        xticklabels=["Non-Congested", "Congested"],
        yticklabels=["Non-Congested", "Congested"],
        annot_kws={"size": 14},
        vmin=0,
        vmax=1,
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(
        f"Fisher LDA Normalized Confusion Matrix - {split_name.title()}"
    )

    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{split_name}_normalized_confusion_matrix.png",
        dpi=300
    )
    plt.close(fig)

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{split_name.title()} Confusion Matrix")
    print(f"True Negative:  {tn}")
    print(f"False Positive: {fp}")
    print(f"False Negative: {fn}")
    print(f"True Positive:  {tp}")


def plot_metrics(
    metrics,
    split_name,
    figures_dir
):
    """Visualise classification performance metrics."""

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Balanced Accuracy",
        "Average Precision",
        "MCC"
    ]

    values = [metrics[name] for name in metric_names]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(metric_names, values)

    ax.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in values],
        padding=3
    )

    ax.set_ylim(min(0, min(values)-0.05), 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Fisher LDA Performance - {split_name.title()}"
    )
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{split_name}_classification_metrics.png",
        dpi=300
    )
    plt.close(fig)


def plot_lda_projection(
    model,
    X,
    y,
    split_name,
    figures_dir
):
    """Visualise class separation along the Fisher axis."""

    projection = get_lda_projection(model, X)
    y_array = np.asarray(y)

    class_zero = projection[y_array == 0]
    class_one = projection[y_array == 1]

    bins = np.histogram_bin_edges(
        projection,
        bins=40
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        class_zero,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Non-Congested (0)"
    )

    ax.hist(
        class_one,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Congested (1)"
    )

    ax.set_title(
        f"Fisher LDA Projection - {split_name.title()}"
    )
    ax.set_xlabel("Linear Discriminant 1 (LD1)")
    ax.set_ylabel("Probability Density")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{split_name}_lda_projection.png",
        dpi=300
    )
    plt.close(fig)


def plot_precision_recall(
    y_true,
    y_prob,
    split_name,
    figures_dir
):
    """Generate a precision-recall curve."""

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_prob
    )

    ap = average_precision_score(y_true, y_prob)
    positive_rate = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.step(
        recall,
        precision,
        where="post",
        linewidth=2,
        label=f"Fisher LDA (AP = {ap:.3f})"
    )

    ax.axhline(
        positive_rate,
        linestyle="--",
        color="gray",
        label=f"Class prevalence = {positive_rate:.3f}"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        f"Precision-Recall Curve - {split_name.title()}"
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{split_name}_precision_recall.png",
        dpi=300
    )
    plt.close(fig)


def save_predictions(
    dataset,
    y_pred,
    y_prob,
    split_name,
    results_dir
):
    """Export predictions for further comparison."""

    predictions = pd.DataFrame({
        "time_utc": dataset["time_utc"].to_numpy(),
        "station_id": dataset["station_id"].to_numpy(),
        "actual_congested": dataset["target_congested_next15"].to_numpy(),
        "predicted_congested": y_pred,
        "prob_congested": y_prob
    })

    predictions.to_csv(
        results_dir / f"{split_name}_predictions.csv",
        index=False
    )


def evaluate_model(
    model,
    X,
    y_true,
    y_pred,
    y_prob,
    dataset,
    split_name,
    figures_dir,
    results_dir
):
    """Run the complete classification evaluation."""

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    metrics_df = pd.DataFrame([{
        "Model": "Fisher LDA",
        "Split": split_name,
        "Samples": len(y_true),
        **metrics
    }])

    metrics_df.to_csv(
        results_dir / f"{split_name}_metrics.csv",
        index=False
    )

    print(f"\n{split_name.title()} Classification Metrics")
    print("-" * 45)
    for name, value in metrics.items():
        print(f"{name:<20}: {value:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non-Congested",
            "Congested"
        ],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        results_dir / f"{split_name}_classification_report.csv"
    )

    plot_confusion_matrix(
        y_true,
        y_pred,
        split_name,
        figures_dir,
        results_dir
    )

    plot_metrics(
        metrics,
        split_name,
        figures_dir
    )

    plot_lda_projection(
        model,
        X,
        y_true,
        split_name,
        figures_dir
    )

    plot_precision_recall(
        y_true,
        y_prob,
        split_name,
        figures_dir
    )

    save_predictions(
        dataset,
        y_pred,
        y_prob,
        split_name,
        results_dir
    )

    return metrics_df
