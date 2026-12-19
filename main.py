"""Fit and evaluate the models from the four processed CSVs. No raw files needed."""
import argparse
import os
import subprocess
import sys

import config as cfg


def require(paths, hint):
    missing = [str(p.relative_to(cfg.PROJECT_DIR)) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("Missing files:\n  " + "\n  ".join(missing) + "\n" + hint)


def execute(module, *args):
    print(f"\n>>> {module} {' '.join(args)}", flush=True)
    # Each experiment gets its own plotting state and releases memory on exit.
    subprocess.run([sys.executable, "-u", "-m", module, *args],
                   cwd=cfg.PROJECT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=[
        "all", "regression", "time_series", "classification", "enhancement", "evaluation"
    ], help="Run all models by default, or a single stage (see README for dependencies).")
    parser.add_argument("--replay", action="store_true",
                        help="Use the original AR/ARIMA coefficients on the verified study data.")
    args = parser.parse_args()
    if args.replay and args.stage not in ("all", "time_series"):
        parser.error("--replay applies only to all or time_series")
    if not __debug__:
        parser.error("Run without -O so model checks stay active.")
    os.environ.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", PYTHONUTF8="1")
    require(cfg.PROCESSED, "Restore data/processed or run python preprocess.py with the raw files.")
    stage = args.stage
    if stage in ("all", "regression"):
        execute("src.regression.regression")
    if stage in ("all", "time_series"):
        require([cfg.REGRESSION / "common_eval_predictions_mlr.csv"],
                "Run python main.py --stage regression first for the common comparison.")
        execute("src.time_series.run_b", "--stage", "replay" if args.replay else "all")
    if stage in ("all", "classification"):
        for name in ("main", "lda_supplementary_analysis", "generate_report_figures"):
            execute("src.classification." + name)
    if stage in ("all", "enhancement"):
        require([cfg.REGRESSION / "common_eval_predictions_mlr.csv",
                 cfg.TIME_SERIES / "predictions_val_test.csv",
                 cfg.CLASSIFICATION / "test_predictions.csv"],
                "Run regression, time_series and classification first, or use python main.py.")
        execute("src.enhancement.m3_enhancement")
        execute("src.enhancement.run", "validate")
        execute("src.enhancement.run", "test")
    if stage in ("all", "evaluation"):
        require([cfg.ENHANCEMENT / "final/flow_test_predictions.csv",
                 cfg.ENHANCEMENT / "LDA/classification_test_predictions.csv"],
                "Run the enhancement stage first.")
        execute("src.evaluation.final_comparison")
        print(f"\nComparison tables and figures: {cfg.EVALUATION}")
    print(f"Completed stage: {stage}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
