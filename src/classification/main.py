from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from .plot_style import apply_style
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from .data_preprocessing import (
    load_data,
    check_data_leakage,
    split_data,
    get_xy,
    FEATURES
)

from .exploratory_analysis import run_eda

from .fisher_lda import (
    build_model,
    train_model,
    predict_model,
    save_model,
    export_coefficients
)

from .evaluation import (
    evaluate_model,
    calculate_metrics
)

from .additional_analysis import (
    run_additional_analysis
)

from config import PROJECT_DIR as ROOT, CLASSIFICATION, SHARED_5MIN_FILE

FIGURES_DIR = CLASSIFICATION / "figures"
RESULTS_DIR = CLASSIFICATION


def main():
    apply_style()

    print("=" * 60)
    print("MEMBER C - TRAFFIC CONGESTION CLASSIFICATION")
    print("Fisher Linear Discriminant Analysis")
    print("=" * 60)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    packages = ["pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "joblib", "scipy"]
    (RESULTS_DIR / "runtime_versions.txt").write_text(
        "Python " + platform.python_version() + "\n" +
        "\n".join(f"{name}=={version(name)}" for name in packages) + "\n",
        encoding="utf-8"
    )

    # Step 1: Load and validate data
    print("\n[Step 1] Loading dataset")
    df = load_data()
    check_data_leakage()
    print(f"Number of input features: {len(FEATURES)}")

    # Step 2: Chronological split
    print("\n[Step 2] Splitting dataset")
    train, val, test = split_data(df)

    X_train, y_train = get_xy(train)
    X_val, y_val = get_xy(val)
    X_test, y_test = get_xy(test)

    # Step 3: Exploratory data analysis
    print("\n[Step 3] Exploratory data analysis")
    run_eda(
        df=df,
        train=train,
        figures_dir=FIGURES_DIR,
        results_dir=RESULTS_DIR
    )

    # Step 4: Build Fisher LDA pipeline
    print("\n[Step 4] Building Fisher LDA pipeline")
    model = build_model()

    # Step 5: Fit training data
    print("\n[Step 5] Training model")
    model = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train
    )

    # Step 6: Validation predictions
    print("\n[Step 6] Evaluating validation set")
    val_pred, val_prob = predict_model(model, X_val)

    val_metrics = evaluate_model(
        model=model,
        X=X_val,
        y_true=y_val,
        y_pred=val_pred,
        y_prob=val_prob,
        dataset=val,
        split_name="validation",
        figures_dir=FIGURES_DIR,
        results_dir=RESULTS_DIR
    )

    # Step 7: Final test predictions
    print("\n[Step 7] Evaluating test set")
    test_pred, test_prob = predict_model(model, X_test)

    test_metrics = evaluate_model(
        model=model,
        X=X_test,
        y_true=y_test,
        y_pred=test_pred,
        y_prob=test_prob,
        dataset=test,
        split_name="test",
        figures_dir=FIGURES_DIR,
        results_dir=RESULTS_DIR
    )

    # Step 8: Majority-class baseline comparison
    print("\n[Step 8] Comparing with majority-class baseline")
    majority_class = int(y_train.mode().iloc[0])

    baseline_pred = np.full(len(y_test), majority_class)
    training_positive_rate = y_train.mean()
    baseline_prob = np.full(len(y_test), training_positive_rate)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_pred,
        baseline_prob
    )

    majority_df = pd.DataFrame([{
        "Model": "Majority Class Baseline",
        "Split": "test",
        "Samples": len(y_test),
        **baseline_metrics
    }])

    majority_df.to_csv(
        RESULTS_DIR / "majority_baseline_metrics.csv",
        index=False
    )

    print("\nMajority baseline metrics:")
    print(majority_df.round(4).to_string(index=False))

    # Step 9: Additional analysis
    print("\n[Step 9] Running additional analysis")
    run_additional_analysis(
        full_df=pd.read_csv(SHARED_5MIN_FILE),
        test=test,
        fisher_pred=test_pred,
        fisher_prob=test_prob,
        majority_df=majority_df,
        results_dir=RESULTS_DIR,
        figures_dir=FIGURES_DIR
    )

    # Step 10: Export combined results
    print("\n[Step 10] Exporting results")
    combined_metrics = pd.concat(
        [val_metrics, test_metrics],
        ignore_index=True
    )

    combined_metrics.to_csv(
        RESULTS_DIR / "lda_metrics_summary.csv",
        index=False
    )

    pd.DataFrame({
        "Feature": FEATURES
    }).to_csv(
        RESULTS_DIR / "selected_features.csv",
        index=False
    )

    export_coefficients(
        model,
        RESULTS_DIR
    )

    save_model(
        model,
        RESULTS_DIR
    )

    print("\n" + "=" * 60)
    print("CLASSIFICATION COMPLETED")
    print("=" * 60)

    print(f"Training samples:   {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Test samples:       {len(test)}")

    print("\nFinal Classification Results")
    print(
        combined_metrics.round(4).to_string(index=False)
    )

    print(f"\nFigures saved to: {FIGURES_DIR}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
