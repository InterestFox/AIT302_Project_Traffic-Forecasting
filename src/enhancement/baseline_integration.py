"""Reconstruct A and C; replay B's saved estimates with one-step filtering."""

import numpy as np
import pandas as pd
from scipy.special import expit
from config import ENHANCEMENT
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from statsmodels.tsa.statespace.sarimax import SARIMAX
from .config import (
    A,
    B,
    C,
    BASE,
    CF,
    Y,
    Z,
    CAL,
    FULL,
    EXTRA,
    H,
    save,
    dump,
    load,
    timed,
    same,
)
from .data_loading import split
from .evaluation import record


def regression(a, b, features=FULL, kind="OLS", alpha=0):
    scale = StandardScaler().fit(a[features])
    x = scale.transform(a[features])
    reg = {
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=alpha),
        "Lasso": Lasso(alpha=alpha, max_iter=50000, tol=1e-7),
    }[kind].fit(x, a[Y])
    yhat = reg.predict(scale.transform(b[features])).clip(0)
    return yhat, reg.coef_, x


def lda(a, b, fields=CF, shrink=None):
    num = [x for x in fields if x not in ("dow", "is_holiday", "is_rain")]
    trans = ColumnTransformer(
        [
            ("std", StandardScaler(), num),
            (
                "day",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ),
                [x for x in fields if x == "dow"],
            ),
            (
                "flags",
                "passthrough",
                [x for x in fields if x in ("is_holiday", "is_rain")],
            ),
        ]
    )
    assert a.split.eq("train").all()
    x = trans.fit_transform(a[fields])
    model = LinearDiscriminantAnalysis(
        solver="svd" if shrink is None else "lsqr", shrinkage=shrink
    )
    model.fit(x, a[Z])
    score = model.decision_function(trans.transform(b[fields]))
    # Both pipelines use the same SVD covariance convention in sklearn 1.9.1.
    return expit(score), x


def integrate(d, e, raw):
    k = "origin_time_utc"
    ar, br, cr = A, B, C
    assert pd.read_csv(cr / "selected_features.csv").Feature.tolist() == CF
    m = timed(ar / "common_eval_predictions_mlr.csv", k)
    m3 = timed(ENHANCEMENT / "m3_enhancement/m3_common_eval_predictions.csv", k)
    assert m.index.equals(m3.index)
    seq = timed(br / "predictions_val_test.csv", k)
    detail = timed(br / "forecast_details.csv", k)
    specs = load(br / "selected_models.json")["models"]
    final = load(br / "final_model_parameters.json")
    search = pd.read_csv(br / "parameter_search_validation.csv")
    a = d[d.split.eq("train")]
    f = e[e.split.isin(["val", "test"])]
    result = pd.DataFrame(
        dict(
            B1=f.pred_historical_average,
            B2=f.pred_persistence,
            M1=m["M1 MLR (calendar)"],
            M2=m["M2 MLR (full)"],
            AR=seq.AR,
            ARIMA=seq.ARIMA,
            M3=m3["M3 MLR (enhanced)"],
        ),
        index=f.index,
    )
    same(result.M2, m3.loc[f.index].iloc[:, 0])
    assert result.index.equals(detail.index[detail.eval_common.eq(1)])
    same(f.actual_flow_next15, detail.loc[f.index, "actual_flow_next15"], 1e-5)
    assert (
        pd.to_datetime(detail.forecast_time_utc, utc=True) == detail.index + H
    ).all()
    assert f.split.eq(detail.loc[f.index, "split"]).all()
    items = {}
    diagnostics = []
    for s in ["val", "test"]:
        fit, b = split(d, s)
        v = b[b.common]
        pred = result.loc[v.index]
        for name, cols in [("M1", CAL), ("M2", FULL), ("M3", FULL + EXTRA)]:
            yhat = regression(fit, v, cols)[0]
            same(yhat, pred[name], 0.005001)
            diagnostics.append([s, name, max(abs(yhat - pred[name]))])
        for name in ["AR", "ARIMA"]:
            best = (
                search.query("family==@name and status=='ok'")
                .sort_values(
                    ["validation_RMSE", "validation_MAE", "n_parameters", "candidate"]
                )
                .iloc[0]
            )
            assert best.candidate == specs[name]["candidate"]
            par = specs[name]["train_fit"] if s == "val" else final[name]
            assert par["n_grid"] == raw.split.isin(fit.split.unique()).sum()
            filt = SARIMAX(
                raw.flow_15min.to_numpy() / par["scale"],
                order=tuple(par["order"]),
                trend=par["trend"],
            ).filter(par["parameters"], cov_type="none")
            replay = (
                pd.Series(filt.fittedvalues * par["scale"], index=raw.index)
                .shift(-1)
                .clip(lower=0)
            )
            same(replay.loc[v.index], pred[name], 1e-5)
            diagnostics.append([s, name, max(abs(replay.loc[v.index] - pred[name]))])
        ft = record(v, {n: pred[n] for n in BASE}, "flow", "baseline", s)
        ref = pd.read_csv(br / "comparison_with_A.csv").query(
            "split==@s and subset=='eval_common'"
        )
        for row in ref.itertuples():
            same(
                ft.loc[ft.model.eq(row.model.split()[0]), ["MAE", "RMSE"]].values[0],
                [row.MAE, row.RMSE],
                1e-5,
            )
        r3 = pd.read_csv(ENHANCEMENT / "m3_enhancement/m3_common_eval_metrics.csv")
        same(
            ft.loc[ft.model.eq("M3"), ["MAE", "RMSE"]].values,
            r3.loc[
                (r3.split == s)
                & (r3.eval_rows == "eval_common")
                & r3.model.str.startswith("M3"),
                ["MAE", "RMSE"],
            ].values,
            0.000501,
        )
        tag = "validation" if s == "val" else "test"
        cf = timed(cr / f"{tag}_predictions.csv")
        assert cf.index.equals(b.index) and cf.station_id.eq(b.station_id).all()
        same(b[Z], cf.actual_congested)
        p, x = lda(a, b)
        same(p, cf.prob_congested)
        same((p > 0.5).astype(int), cf.predicted_congested)
        diagnostics.append([s, "C1", max(abs(p - cf.prob_congested))])
        if s == "test":
            tr = timed(cr / "test_transition_predictions.csv")
            assert tr.index.equals(b.index)
            same(tr.current_congested, b.current)
            same(tr.predicted_congested, cf.predicted_congested)
            assert timed(cr / "test_false_negatives.csv").index.equals(
                b.index[(b[Z] == 1) & (cf.predicted_congested == 0)]
            )
        majority = np.full(len(b), a[Z].mode()[0])
        values = {
            "Majority": (majority, majority),
            "Persistence": (b.current, b.current),
            "C1": (cf.prob_congested, cf.predicted_congested),
        }
        ct = record(b, values, "classification", "baseline", s)
        orig = pd.read_csv(cr / "lda_metrics_summary.csv").query("Split==@tag").iloc[0]
        same(
            ct.iloc[-1][
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1",
                    "BalancedAccuracy",
                    "AP",
                    "MCC",
                    "AUC",
                ]
            ].to_numpy(float),
            orig.iloc[3:].to_numpy(float),
        )
        items[s] = (pred, values)
    dump(
        dict(M1=CAL, M2=FULL, M3=FULL + EXTRA, C1=CF, encoded_C1=x.shape[1]),
        "baseline/features.json",
    )
    save(
        pd.DataFrame(
            diagnostics, columns=["split", "model", "max_abs_replay_difference"]
        ),
        "baseline/replay.csv",
    )
    return items
