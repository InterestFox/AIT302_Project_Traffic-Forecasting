# I-205 Northbound Traffic Forecasting and Congestion Classification

AIT302 Statistical Learning — integrated project

This project uses PORTAL traffic, weather and incident data to forecast vehicle flow over the next 15 minutes and classify congestion at Foster Road (Station 1047) on I-205 northbound. Congestion is defined as mean speed below 45 mph over the forecast window. All required data and archived report references are included.

## 1. Project structure

```text
SL-Project-final-integration/
├── README.md
├── requirements.txt              # Pinned Python dependencies
├── config.py                     # Shared paths and experiment settings
├── preprocess.py                 # Data preparation and verification
├── main.py                       # Main modelling pipeline
├── run_mac.sh                    # macOS setup and report replay
├── data/
│   ├── raw/                      # Six original traffic, weather and incident CSVs
│   └── processed/                # Four prepared datasets
├── src/
│   ├── preprocessing/           # Cleaning, features and data diagnostics
│   ├── regression/              # B1, B2, M1 and M2
│   ├── time_series/             # AR and ARIMA
│   │   └── reference/           # Archived fits for replay
│   ├── classification/         # Fisher LDA (C1)
│   ├── enhancement/             # C2–C6, M3–M6, Ridge and Lasso
│   ├── evaluation/              # Final model comparisons and figures
│   └── plot_style.py            # Shared plotting helpers
├── results/                      # Experiment outputs (see Section 4)
├── notebooks/                    # Interactive analysis and result inspection
└── tests/                        # Automated verification
```

Run all commands from the directory containing `main.py`. The main program runs the modelling stages in order: regression → time series → classification → enhancement → evaluation. Data preprocessing is a separate step.

### Prepared datasets

| File in `data/processed/` | Purpose |
|---|---|
| `shared_dataset_5min.csv` | Shared features, targets and quality flags |
| `station1047_flow_15min.csv` | Primary AR/ARIMA series |
| `station1047_flow_15min_gapfilled.csv` | Missing-data sensitivity analysis |
| `common_evaluation_dataset.csv` | Aligned forecast origins and evaluation flags |

The complete-case dataset contains 7,943 training, 2,142 validation and 2,226 test samples. Common flow comparisons use 715 validation and 745 test origins.

## 2. Environment setup

Use Python 3.12. Choose one of the following methods after extracting the project.

**Windows (Anaconda / Command Prompt)**

```bat
conda create -n sl_project python=3.12 -y
conda activate sl_project
python -m pip install -r requirements.txt
```

**Windows (standard Python)**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

For PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment.

**macOS / Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Check the environment:

```sh
python --version
python -m pip check
```

Expect Python 3.12.x and `No broken requirements found.` Keep the pinned dependencies in `requirements.txt` unchanged: the enhancement runner records package versions and fingerprints this file. In a new terminal, reactivate the existing environment. Notebook dependencies are optional (Section 5).

## 3. Running the project

### 3.1 Report replay (recommended for reproducing the submitted report)

```sh
python -m unittest tests.test_preprocessing
python preprocess.py --check
python main.py --replay
python -m tests.check_report
python -m tests.check_time_series
python -m tests.test_enhancement
```

Replay recomputes rolling AR/ARIMA forecasts using archived fitted parameters and reruns the other modelling stages. It uses the supplied processed datasets after checking their consistency.

| Command | Expected result / location |
|---|---|
| `python -m unittest tests.test_preprocessing` | 3 tests, `OK` in terminal |
| `python preprocess.py --check` | Four CSV consistency checks, `PASS` in terminal; processed CSVs are not replaced |
| `python main.py --replay` | All five stages; `Completed stage: all`; outputs in `results/` |
| `python -m tests.check_report` | Flow and classification metrics match `results/reference/` within tolerance; `PASS` in terminal |
| `python -m tests.check_time_series` | Forecast alignment, metric reproduction and causal forecast checks; `PASS` in terminal |
| `python -m tests.test_enhancement` | 9 tests covering model delivery, feature history, gates and weights; `OK` in terminal |

On macOS, `zsh run_mac.sh` provides the setup and replay/check workflow in one command. It prints `All checks passed` on success.

### 3.2 Stage-by-stage execution (alternative)

The following five commands are equivalent to `python main.py --replay`. Run them in order if individual stage outputs are needed.

| Command | Experiment and output directory |
|---|---|
| `python main.py --stage regression` | Baseline and OLS metrics, predictions and diagnostics → `results/regression/` |
| `python main.py --stage time_series --replay` | AR/ARIMA rolling forecasts and diagnostics → `results/time_series/` |
| `python main.py --stage classification` | Fisher LDA, supplementary experiments and report figures → `results/classification/` |
| `python main.py --stage enhancement` | Model improvements, validation selection and test evaluation → `results/enhancement/` |
| `python main.py --stage evaluation` | Final comparison tables and figures → `results/evaluation/` |

Each command prints `Completed stage: <stage>` on success. There is no need to repeat these stages after a successful full run. If upstream outputs change, rerun affected downstream stages.

### 3.3 Fresh fit (complete model retraining)

```sh
python preprocess.py
python main.py
```

| Command | Expected result / location |
|---|---|
| `python preprocess.py` | Rebuilds four CSVs in `data/processed/`; preprocessing diagnostics in `results/preprocessing/` |
| `python main.py` | Runs all five stages, including the 37-candidate AR/ARIMA search and parameter re-estimation; outputs in `results/`; prints `Completed stage: all` |

For time-series models alone, `python main.py --stage time_series` performs fresh fitting instead of replay.

After fresh fitting, run the preprocessing, time-series and enhancement checks listed in Section 3.1. The report comparison (`check_report`) can also be run to measure agreement with the archived results, but may fail because refitted AR/ARIMA parameters and downstream M6 forecasts can differ.

**Use a separate project copy for fresh fitting.** Both modes write to the same output directories. Stop if a command fails and inspect the traceback before proceeding.

## 4. Results guide

The following tree shows the principal outputs. Ellipses represent additional metrics, predictions, diagnostics and figures.

```text
results/
├── preprocessing/                         # Data quality and preparation
│   ├── figures/
│   └── ...
├── regression/                            # Baseline and regression results
│   ├── reg_metrics.csv
│   ├── common_eval_metrics.csv
│   ├── reg_test_predictions.csv
│   ├── figures/
│   └── ...
├── time_series/                           # Time-series results
│   ├── metrics.csv
│   ├── parameter_search_validation.csv
│   ├── predictions_test_common745.csv
│   ├── selected_models.json
│   ├── figures/
│   └── ...
├── classification/                        # Congestion classification results
│   ├── test_metrics.csv
│   ├── test_predictions.csv
│   ├── test_confusion_matrix.csv
│   ├── supplementary/
│   ├── figures/
│   │   └── report/
│   └── ...
├── enhancement/                           # Model improvement results
│   ├── baseline/                          # Integrated baseline predictions
│   ├── LDA/                               # C2–C6 classification improvements
│   ├── m3_enhancement/                    # Interaction and quadratic regression
│   ├── M4/                                # Residual correction
│   ├── M5/                                # Congestion-aware regression
│   ├── M6/                                # Forecast combinations
│   ├── regularisation/                    # Ridge and Lasso
│   ├── validation/                        # Validation metrics and predictions
│   ├── final/                             # Final flow metrics and predictions
│   ├── figures/
│   ├── frozen_selection.json
│   └── ...
├── evaluation/                            # Overall comparison
│   ├── overall_flow_metrics.csv
│   ├── overall_classification_metrics.csv
│   ├── enhancement_comparison.csv
│   ├── figures/                           # 15 figure groups (PNG, PDF, SVG)
│   └── ...
└── reference/                             # Archived report metrics
    ├── overall_flow_metrics.csv
    └── overall_classification_metrics.csv
```

For the overall results, start with `results/evaluation/overall_flow_metrics.csv` and `overall_classification_metrics.csv`. The corresponding figures are in `results/evaluation/figures/`. Regression metrics on 2,226 complete cases should not be directly compared with common flow metrics on 745 test origins.

Figures are saved to disk; the main program does not open plot windows. Preserve both reference directories for report reproduction.

## 5. Notebooks (optional)

Run the modelling pipeline before opening the notebooks. Install the optional dependencies in the active environment:

```sh
python -m pip install notebook ipykernel
python -m jupyter notebook
```

Open the desired file in `notebooks/`, select the project environment as the kernel and use Run All. Alternatively, use VS Code with the Python and Jupyter extensions.

```text
notebooks/
├── 01_Baseline_Integration.ipynb
├── 02_LDA_Enhancement.ipynb
├── 03_Residual_Correction.ipynb
├── 04_Congestion_Aware_Regression.ipynb
├── 05_Forecast_Combination.ipynb
├── 06_Final_Comparison.ipynb
└── AR_ARIMA.ipynb
```

The six enhancement notebooks inspect source code and generated outputs. The time-series notebook also contains time-series analysis and fitting code.

## 6. Verification and reproduction notes

We tested the full replay workflow on Windows using Conda. All modelling stages and automated checks passed. Fresh fitting also passed preprocessing, time-series and enhancement checks, but `check_report` detected MAE differences for AR, ARIMA and three downstream M6 models. Report comparison uses absolute tolerances of 1e-5 for flow and 1e-10 for classification. Use replay to reproduce the submitted report; investigate unexpected differences rather than modifying the reference tables or tolerances. Optional notebooks were not covered by these tests.

If a module is missing, activate the correct environment and reinstall the pinned requirements. If baseline predictions are missing, run the preceding stages first. If a frozen-selection hash check fails, rerun enhancement after restoring or updating its inputs. Font-weight warnings do not affect numerical metrics.

The study covers 15 September to 15 November 2011. Training ends on 27 October, validation covers 28 October to 5 November, and testing begins on 6 November. Forecasts are aligned using UTC timestamps to avoid ambiguity during the daylight-saving transition. Common flow comparisons use `eval_common == 1` and `origin_time_utc`.

Replay checks input hashes and uses archived fitted parameters; the separate gap-filled refit is skipped. Fresh fitting may produce different coefficients for the same model order. Enhancement freezes validation selections and input hashes before test evaluation. Fixed forecast combinations use validation RMSE and MAE rounded to seven decimal places for tie-breaking, followed by model ID.

### Report mapping

| Report sections | Source directory |
|---|---|
| 3.1–3.2 | `src/preprocessing/`, `config.py` |
| 3.4.1, 4.1 | `src/regression/` |
| 3.4.2, 4.2 | `src/time_series/` |
| 3.3, 3.4.3, 4.3 | `src/classification/` |
| 3.4.4, 4.4 | `src/enhancement/` |
| 3.5, 4.4–4.5 | `src/evaluation/` |
