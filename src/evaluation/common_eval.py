"""Common evaluation for ALL team models (MLR, ARIMA, TAR, ...).

data/processed/common_evaluation_dataset.csv has one row per 15-min forecast origin t.
Target = vehicles at station 1047 in (t, t+15 min]. Each model must produce a
ROLLING ONE-STEP-AHEAD forecast for every origin it can (using only data up to
t), saved as a CSV with columns `origin_time_utc` and one column per model.

    from src.evaluation.common_eval import evaluate
    tab = evaluate(my_preds_df, ["ARIMA"], split="test")

Errors are computed ONLY on rows with eval_common == 1 (identical rows for all
models; a model without a prediction on one of these rows is reported as
incomplete instead of silently evaluated on fewer rows). The two baselines
(persistence, historical average) are always included. MAPE uses only rows with
actual >= 100 vehicles; MAPE_n reports how many.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import COMMON_EVAL_FILE as CE_FILE
BASELINES = {"B1 Historical average": "pred_historical_average",
             "B2 Persistence": "pred_persistence"}


def metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    m = y >= 100
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE_%": 100 * np.mean(np.abs(e[m]) / y[m]),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "n": int(len(y)), "MAPE_n": int(m.sum())}


def evaluate(preds: pd.DataFrame, models, split="test", unscaled_only=False,
             ce: pd.DataFrame | None = None) -> pd.DataFrame:
    ce = pd.read_csv(CE_FILE) if ce is None else ce
    flag = "eval_common_unscaled" if unscaled_only else "eval_common"
    d = ce[(ce.split == split) & ce[flag].eq(1)]
    d = d.merge(preds[["origin_time_utc", *models]], on="origin_time_utc", how="left", validate="one_to_one")
    rows = []
    for name, col in {**BASELINES, **{m: m for m in models}}.items():
        missing = int(d[col].isna().sum())
        r = {"split": split, "eval_rows": flag, "model": name, "missing_predictions": missing}
        if missing == 0:
            r.update(metrics(d.actual_flow_next15, d[col]))
        rows.append(r)
    return pd.DataFrame(rows)
