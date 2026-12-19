import numpy as np
import pandas as pd
from sklearn import metrics as m
from .config import Y, Z, STATES, save


def flow(y, p):
    err = np.asarray(p) - np.asarray(y)
    assert len(y) == len(p) and np.isfinite(err).all()
    mask = np.asarray(y) >= 100
    return dict(
        n=len(y),
        MAE=np.abs(err).mean(),
        RMSE=np.sqrt(np.mean(err**2)),
        R2=m.r2_score(y, p) if len(y) > 1 else np.nan,
        Bias=err.mean(),
        MAPE=100 * np.abs(err[mask] / np.asarray(y)[mask]).mean()
        if mask.any()
        else np.nan,
        MAPE_n=mask.sum(),
    )


def classify(b, p, h):
    y = b[Z].to_numpy(int)
    p, h = np.asarray(p), np.asarray(h)
    assert np.isin(h, [0, 1]).all() and ((0 <= p) & (p <= 1)).all()
    tn, fp, fn, tp = m.confusion_matrix(y, h, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    out = dict(
        n=len(y),
        Accuracy=(h == y).mean(),
        Precision=tp / max(1, tp + fp),
        Recall=tp / max(1, tp + fn),
        F1=2 * tp / max(1, 2 * tp + fp + fn),
        BalancedAccuracy=m.balanced_accuracy_score(y, h) if both else np.nan,
        MCC=m.matthews_corrcoef(y, h) if both else np.nan,
        AP=m.average_precision_score(y, p) if both else np.nan,
        AUC=m.roc_auc_score(y, p) if both else np.nan,
        Brier=np.mean((p - y) ** 2),
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
        FPR=fp / max(1, tn + fp),
    )
    for state in STATES:
        mask = b.state.eq(state).to_numpy()
        k = state.split()[0]
        out[k + "_n"] = mask.sum()
        out[k + "_correct"] = (h[mask] == y[mask]).sum()
        out[k + "_rate"] = out[k + "_correct"] / mask.sum() if mask.any() else np.nan
    return out


def reliability(b, p):
    z = pd.DataFrame(dict(p=np.asarray(p), y=b[Z].to_numpy()))
    z["bin"] = np.minimum((z.p * 10).astype(int), 9)
    r = (
        z.groupby("bin")
        .agg(n=("p", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )
    return r, (r.n * (r.predicted - r.observed).abs()).sum() / len(z)


def record(b, values, task, folder, s):
    assert b.split.eq(s).all()
    key = "origin_time_utc" if task == "flow" else "time_utc"
    y = Y if task == "flow" else Z
    x = b[
        [
            "station_id",
            "time_local",
            "end_utc",
            "end_local",
            "split",
            "scene",
            "current",
            "state",
            y,
        ]
    ].copy()
    rows = []
    columns = {}
    for k, v in values.items():
        if task == "flow":
            assert b.common.all()
            columns[k] = np.asarray(v)
            metrics = flow(b[Y], v)
        else:
            p, h = v
            columns[k + "_p"], columns[k] = np.asarray(p), np.asarray(h)
            metrics = classify(b, p, h)
            metrics["ECE"] = reliability(b, p)[1]
        rows.append(dict(split=s, model=k, **metrics))
    x = x.join(pd.DataFrame(columns, index=x.index))
    table = pd.DataFrame(rows)
    path = f"{folder}/{task}_{s}"
    save(x.rename_axis(key).reset_index(), path + "_predictions.csv")
    save(table, path + "_metrics.csv")
    return table
