"""Compare historical median and persistence with calendar and full OLS forecasts."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats

import config as cfg
RESULT_DIR, FIG_DIR = cfg.output_dirs("regression")
from src.plot_style import C, apply_style, save, plt

TARGET = "target_flow_next15"

# Feature sets
CALENDAR = ["tod_sin1", "tod_cos1", "tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3",
            "is_offday", "is_am_peak", "is_pm_peak",
            "flow_lastweek_next15", "flow_yday_next15", "hist_profile_next15"]
# The included lag terms already determine flow_last15 and flow_trend15.
RECENT = ["flow_t0", "flow_lag1", "flow_lag2", "flow_prev15", "flow_last60_avg15",
          "speed_t0", "occ_t0"]
SPATIAL = ["up_flow_last15", "up_occ_t0", "up_speed_t0",
           "down_flow_last15", "down_occ_t0", "down_speed_t0"]
EXTERNAL = ["temp_f", "humidity", "precip", "is_rain", "is_fog_mist",
            "incident_active"]
FULL = CALENDAR + RECENT + SPATIAL + EXTERNAL
SPECS = {"M1 MLR (calendar)": CALENDAR, "M2 MLR (full)": FULL}


# Helpers
def metrics(y, yhat) -> dict:
    """Report flow errors and the number of targets eligible for MAPE."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    # Small counts can inflate percentage errors. Apply this cutoff to MAPE only.
    m = y >= 100
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE_%": 100 * np.mean(np.abs(e[m]) / y[m]),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "n": int(len(y)), "MAPE_n": int(m.sum())}


class OLSModel:
    """Estimate scaling parameters and OLS coefficients on the fitting sample only."""

    def __init__(self, features):
        self.features = list(features)

    def fit(self, d: pd.DataFrame):
        X = d[self.features]
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        Xs = sm.add_constant((X - self.mu) / self.sd)
        # Overlapping targets can correlate errors. HAC adjusts inference only.
        self.res = sm.OLS(d[TARGET].values, Xs).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        return self

    def predict(self, d: pd.DataFrame):
        Xs = sm.add_constant((d[self.features] - self.mu) / self.sd, has_constant="add")
        return np.clip(self.res.predict(Xs), 0, None)    # flow cannot be negative


def baselines(d: pd.DataFrame) -> dict:
    return {"B1 Historical average": d.hist_profile_next15.values,
            "B2 Persistence": d.flow_t0.values + d.flow_lag1.values + d.flow_lag2.values}


def load_splits():
    df = pd.read_csv(cfg.SHARED_5MIN_FILE)
    df = df[df.model_row == 1].reset_index(drop=True)
    df["hour"] = pd.to_datetime(df.time_local).dt.hour
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    return tr, va, te, pd.concat([tr, va], ignore_index=True)


def vif_table(d: pd.DataFrame, feats) -> pd.DataFrame:
    X = sm.add_constant(((d[feats] - d[feats].mean()) / d[feats].std()).values)
    v = [variance_inflation_factor(X, i + 1) for i in range(len(feats))]
    return pd.DataFrame({"feature": feats, "VIF": v}).sort_values("VIF", ascending=False)


def residual_summary(res, resid_te, model_name) -> dict:
    """Residual diagnostics of a fitted OLSModel.res (train+val) and test residuals."""
    resid_tr = res.resid
    bp = het_breuschpagan(resid_tr, res.model.exog)
    jb = jarque_bera(resid_tr)
    diag = {"model": model_name,
            "n_train_val": int(res.nobs), "R2_train_val": res.rsquared,
            "adj_R2_train_val": res.rsquared_adj, "F_stat": float(res.fvalue),
            "F_pvalue": float(res.f_pvalue),
            "durbin_watson_train": durbin_watson(resid_tr),
            "breusch_pagan_LM": bp[0], "breusch_pagan_p": bp[1],
            "jarque_bera": float(jb[0]), "jarque_bera_p": float(jb[1]),
            "residual_skew": float(jb[2]), "residual_kurtosis": float(jb[3]),
            "test_residual_mean": float(np.mean(resid_te)),
            "test_residual_std": float(np.std(resid_te)),
            "durbin_watson_test": durbin_watson(resid_te)}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in diag.items()}


# Figures
MODEL_COL = {"B1 Historical average": C["muted"], "B2 Persistence": C["ink2"],
             "M1 MLR (calendar)": C["aqua"], "M2 MLR (full)": C["blue"],
             "M3 MLR (enhanced)": C["orange"]}


def fig_model_comparison(tab: pd.DataFrame, fname="reg_01_model_comparison.png"):
    t = tab[tab.split == "test"].set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, m in zip(axes, ("MAE", "RMSE", "R2")):
        vals = t[m]
        ax.barh(vals.index[::-1], vals.values[::-1],
                color=[MODEL_COL[i] for i in vals.index[::-1]], height=0.6)
        for y, v in enumerate(vals.values[::-1]):
            ax.text(v, y, f" {v:.3f}" if m == "R2" else f" {v:.1f}", va="center", fontsize=8)
        ax.set_title(m + (" (veh / 15 min)" if m != "R2" else ""), fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, vals.max() * 1.25)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("Test-set performance, 15-min-ahead flow (station 1047)", fontweight="bold")
    save(fig, FIG_DIR / fname)


def fig_pred_vs_actual(test: pd.DataFrame, preds: dict, model="M2 MLR (full)",
                       fname="reg_02_prediction_vs_actual_timeseries.png"):
    days = [("2011-11-08", "Tuesday 2011-11-08 (weekday)"),
            ("2011-11-12", "Saturday 2011-11-12 (weekend)")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharey=True)
    for ax, (day, title) in zip(axes, days):
        m = (test.date == day).values
        x = pd.to_datetime(test.time_local[m]) + pd.Timedelta("15min")  # end of target window
        ax.plot(x, test[TARGET][m], color=C["ink"], lw=1.8, label="Actual")
        ax.plot(x, preds["B2 Persistence"][m], color=C["muted"], lw=1.1, label="Persistence")
        ax.plot(x, preds[model][m], color=MODEL_COL[model], lw=1.4, label=model)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("veh / 15 min")
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    axes[0].legend(ncol=3, loc="upper left")
    fig.suptitle("Regression prediction vs actual - test period", fontweight="bold")
    save(fig, FIG_DIR / fname)


def fig_scatter(test, preds, models=("M1 MLR (calendar)", "M2 MLR (full)"),
                fname="reg_03_scatter_pred_vs_actual.png"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    y = test[TARGET].values
    for ax, name in zip(axes, models):
        ax.scatter(y, preds[name], s=4, alpha=0.35, color=MODEL_COL[name], lw=0)
        lim = [0, max(y.max(), preds[name].max()) * 1.03]
        ax.plot(lim, lim, color=C["ink2"], lw=1, ls="--")
        r = metrics(y, preds[name])
        ax.set_title(f"{name}\nMAE {r['MAE']:.1f}  RMSE {r['RMSE']:.1f}  R² {r['R2']:.3f}",
                     fontsize=10)
        ax.set_xlabel("Actual flow (veh / 15 min)")
    axes[0].set_ylabel("Predicted flow (veh / 15 min)")
    save(fig, FIG_DIR / fname)


def fig_residual_diagnostics(fitted, resid, title, fname):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=4, alpha=0.3, color=C["blue"], lw=0)
    ax.axhline(0, color=C["ink2"], lw=1)
    ax.set(xlabel="Fitted value", ylabel="Residual", title="Residuals vs fitted")
    ax = axes[0, 1]
    (osm, osr), (sl, ic, _) = stats.probplot(resid, dist="norm")
    ax.scatter(osm, osr, s=4, color=C["blue"], lw=0)
    ax.plot(osm, sl * osm + ic, color=C["orange"], lw=1.4)
    ax.set(xlabel="Theoretical quantile", ylabel="Ordered residual", title="Normal Q-Q")
    ax = axes[1, 0]
    ax.hist(resid, bins=60, color=C["blue"], alpha=0.85, density=True)
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), color=C["orange"], lw=1.4)
    ax.set(xlabel="Residual", ylabel="Density", title="Residual distribution")
    plot_acf(resid, lags=48, ax=axes[1, 1], color=C["blue"], vlines_kwargs={"colors": C["blue"]})
    axes[1, 1].set(title="Residual ACF (lag = 5 min)", xlabel="Lag")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / fname)


def fig_error_by_hour(test, preds, models=("B1 Historical average", "B2 Persistence",
                                           "M1 MLR (calendar)", "M2 MLR (full)"),
                      fname="reg_05_error_by_hour.png"):
    fig, ax = plt.subplots(figsize=(10, 4))
    hr = test.hour.values
    for name in models:
        e = pd.Series(np.abs(test[TARGET].values - preds[name])).groupby(hr).mean()
        ax.plot(e.index, e.values, color=MODEL_COL[name], marker="o", ms=3, label=name)
    ax.set(xlabel="Hour of day (local)", ylabel="MAE (veh / 15 min)",
           title="Test MAE by hour of day")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(ncol=2)
    save(fig, FIG_DIR / fname)


def fig_coefficients(res, fname, top=20, title="MLR", folder=FIG_DIR):
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "lo": ci[0], "hi": ci[1], "p": res.pvalues})
    t = t.drop("const").reindex(res.params.drop("const").abs().sort_values().index[-top:])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    col = [C["blue"] if p < 0.05 else C["muted"] for p in t.p]
    ax.barh(t.index, t.coef, color=col, height=0.6,
            xerr=[t.coef - t.lo, t.hi - t.coef], error_kw={"ecolor": C["ink2"], "lw": 0.8})
    ax.axvline(0, color=C["ink2"], lw=0.8)
    ax.set(xlabel="Standardised coefficient (veh / 15 min per 1 SD), 95% CI",
           title=f"Top {top} {title} coefficients (grey = not significant at 5%)")
    ax.grid(axis="y", visible=False)
    save(fig, folder / fname)


# Main
def extra_diagnostics(tr, va, te, trva, final, preds, res):
    """Check target quality, common origins, residuals and coefficient stability."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from src.evaluation.common_eval import evaluate

    # (a) sensitivity: drop test targets that contain a ratio-scaled 5-min count
    unscaled = (te.target_n_scaled == 0).values
    rows = []
    for name, yhat in preds.items():
        for sub, m in (("all test rows", np.ones(len(te), bool)),
                       ("targets without ratio-scaled counts", unscaled)):
            rows.append({"subset": sub, "model": name,
                         **metrics(te[TARGET].values[m], np.asarray(yhat)[m])})
    sens = pd.DataFrame(rows).round(3)
    sens.to_csv(RESULT_DIR / "reg_test_sensitivity_unscaled.csv", index=False)
    print("\nScaled-target sensitivity (test):\n",
          sens.pivot_table(index="model", columns="subset", values="MAE").round(2))

    # (b) common 15-min evaluation set (same origins / rows as the other models)
    val_fit = {n: OLSModel(f).fit(tr) for n, f in SPECS.items()}

    def pred_frame(d, models):
        out = pd.DataFrame({"origin_time_utc": d.time_utc.values})
        for n, mdl in models.items():
            out[n] = np.round(mdl.predict(d), 2)
        return out

    allp = pd.concat([pred_frame(va, val_fit), pred_frame(te, final)], ignore_index=True)
    allp.to_csv(RESULT_DIR / "common_eval_predictions_mlr.csv", index=False)
    ce_tab = pd.concat([evaluate(allp, list(SPECS), split=s, unscaled_only=u)
                        for s in ("val", "test") for u in (False, True)]).round(3)
    ce_tab.to_csv(RESULT_DIR / "common_eval_metrics.csv", index=False)
    print("\nCommon 15-min evaluation (test, eval_common):\n",
          ce_tab[(ce_tab.split == "test") & (ce_tab.eval_rows == "eval_common")]
          .drop(columns=["split", "eval_rows"]).to_string(index=False))

    # Gaps between complete cases make these residual lags approximate.
    lb = acorr_ljungbox(res.resid, lags=[3, 12, 96], return_df=True).round(4)
    lb.index.name = "lag"
    lb.to_csv(RESULT_DIR / "reg_ljung_box_M2.csv")

    dep = ["flow_last15", "flow_trend15", "speed_last15", "occ_last15"]
    import warnings
    from statsmodels.tools.sm_exceptions import SingularMatrixWarning
    # Deliberately reinsert dependent columns for this diagnostic only.
    print("VIF diagnostic: the expanded matrix is rank deficient by construction.")
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", category=SingularMatrixWarning)
        warnings.filterwarnings("ignore", message="The design matrix is poorly conditioned.*")
        vif_dep = vif_table(trva, FULL + dep).round(2)
    ident = pd.DataFrame({
        "identity": ["flow_last15 = flow_t0 + flow_lag1 + flow_lag2",
                     "flow_trend15 = flow_last15 - flow_prev15"],
        "max_abs_difference": [
            float((trva.flow_last15 - trva.flow_t0 - trva.flow_lag1 - trva.flow_lag2).abs().max()),
            float((trva.flow_trend15 - trva.flow_last15 + trva.flow_prev15).abs().max())]})
    vif_dep.to_csv(RESULT_DIR / "reg_vif_with_dependent_features.csv", index=False)
    ident.to_csv(RESULT_DIR / "reg_exact_linear_dependencies.csv", index=False)
    print("\nExact linear dependencies (why flow_last15 / flow_trend15 are not in the model):\n",
          ident.to_string(index=False))

    # (e) coefficient stability of M2 across time periods
    dates = sorted(tr.date.unique())
    half = dates[len(dates) // 2]
    fits = {"train 1st half": tr[tr.date < half], "train 2nd half": tr[tr.date >= half],
            "train": tr, "train+val": trva}
    coef = pd.DataFrame({k: OLSModel(FULL).fit(d).res.params for k, d in fits.items()})
    pv = pd.DataFrame({k: OLSModel(FULL).fit(d).res.pvalues for k, d in fits.items()})
    coef["sign_change_between_halves"] = (np.sign(coef["train 1st half"])
                                          != np.sign(coef["train 2nd half"])).astype(int)
    coef["p_train+val"] = pv["train+val"]
    coef.round(3).to_csv(RESULT_DIR / "reg_coef_stability_M2.csv")
    top = coef.drop("const").reindex(
        coef.drop("const")["train+val"].abs().sort_values(ascending=False).index).head(14)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(top))
    for i, (k, col) in enumerate(zip(fits, [C["muted"], C["ink2"], C["blue"], C["orange"]])):
        ax.scatter(top[k], y + (i - 1.5) * 0.15, color=col, s=18, label=k)
    ax.axvline(0, color=C["ink2"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(top.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("standardised coefficient (veh / 15 min per 1 SD)")
    ax.set_title("Coefficient stability of M2 across fitting periods")
    ax.legend(fontsize=8)
    save(fig, FIG_DIR / "reg_07_coef_stability_M2.png")
    print(f"\nM2 coefficients changing sign between the two training halves: "
          f"{int(coef.sign_change_between_halves.drop('const').sum())} of {len(FULL)}")


def require_model_data():
    missing = [path for path in (cfg.SHARED_5MIN_FILE, cfg.COMMON_EVAL_FILE)
               if not path.is_file()]
    if missing:
        files = ", ".join(str(path) for path in missing)
        raise SystemExit(f"Missing model inputs: {files}. Run python preprocess.py first.")


def main():
    require_model_data()
    apply_style()
    tr, va, te, trva = load_splits()
    print(f"rows  train {len(tr)}  val {len(va)}  test {len(te)}")

    # 1) validation scores (fit on train)
    rows = []
    for name, yhat in baselines(va).items():
        rows.append({"split": "val", "model": name, **metrics(va[TARGET], yhat)})
    for name, feats in SPECS.items():
        rows.append({"split": "val", "model": name,
                     **metrics(va[TARGET], OLSModel(feats).fit(tr).predict(va))})

    # 2) final: refit on train+val, evaluate once on TEST
    final, preds = {}, baselines(te)
    for name, yhat in preds.items():
        rows.append({"split": "test", "model": name, **metrics(te[TARGET], yhat)})
    for name, feats in SPECS.items():
        final[name] = OLSModel(feats).fit(trva)
        preds[name] = final[name].predict(te)
        rows.append({"split": "test", "model": name, **metrics(te[TARGET], preds[name])})
    tab = pd.DataFrame(rows)
    tab["n_features"] = tab.model.map({k: len(v) for k, v in SPECS.items()}).fillna(0).astype(int)
    tab = tab.round(3)
    tab.to_csv(RESULT_DIR / "reg_metrics.csv", index=False)
    print("\n", tab.to_string(index=False))

    # 3) segment analysis on test
    seg = []
    segs = {"Weekday AM peak (6-9h)": te.is_am_peak == 1,
            "Weekday PM peak (15-19h)": te.is_pm_peak == 1,
            "Weekday off-peak": (te.is_offday == 0) & (te.is_am_peak == 0) & (te.is_pm_peak == 0),
            "Weekend / holiday": te.is_offday == 1,
            "Congested next 15 min": te.target_congested_next15 == 1,
            "Incident active": te.incident_active == 1,
            "Raining": te.is_rain == 1}
    for sname, m in segs.items():
        m = m.values
        for name in ("B2 Persistence", "M1 MLR (calendar)", "M2 MLR (full)"):
            seg.append({"segment": sname, "n": int(m.sum()), "model": name,
                        **metrics(te[TARGET][m], preds[name][m])})
    seg = pd.DataFrame(seg).round(2)
    seg.to_csv(RESULT_DIR / "reg_segment_metrics_test.csv", index=False)
    print("\n", seg.pivot_table(index="segment", columns="model", values="MAE").round(1))

    # 4) inference & diagnostics (M2, fitted on train+val)
    res = final["M2 MLR (full)"].res
    (RESULT_DIR / "reg_ols_summary_M2.txt").write_text(res.summary().as_text())
    (RESULT_DIR / "reg_ols_summary_M1.txt").write_text(
        final["M1 MLR (calendar)"].res.summary().as_text())
    coef = pd.DataFrame({"std_coef": res.params, "std_err": res.bse, "t": res.tvalues,
                         "p_value": res.pvalues}).round(4)
    coef.to_csv(RESULT_DIR / "reg_coefficients_M2.csv")
    resid_te = te[TARGET].values - preds["M2 MLR (full)"]
    diag = residual_summary(res, resid_te, "M2 MLR (full)")
    (RESULT_DIR / "reg_residual_diagnostics.json").write_text(json.dumps(diag, indent=2))
    print("\n", json.dumps(diag, indent=2))

    vif = vif_table(trva, FULL).round(2)
    vif.to_csv(RESULT_DIR / "reg_vif_M2.csv", index=False)
    print("\nHighest VIF (M2):\n", vif.head(8).to_string(index=False))

    pd.DataFrame({"time_local": te.time_local, "actual": te[TARGET],
                  **{k: np.round(v, 2) for k, v in preds.items()}}).to_csv(
        RESULT_DIR / "reg_test_predictions.csv", index=False)

    extra_diagnostics(tr, va, te, trva, final, preds, res)

    fig_model_comparison(tab)
    fig_pred_vs_actual(te, preds)
    fig_scatter(te, preds)
    fig_residual_diagnostics(res.fittedvalues.values, res.resid.values,
                             "Residual diagnostics - M2 full MLR (train+val fit)",
                             "reg_04_residual_diagnostics_train.png")
    fig_residual_diagnostics(preds["M2 MLR (full)"], resid_te,
                             "Residual diagnostics - M2 full MLR (test set)",
                             "reg_04b_residual_diagnostics_test.png")
    fig_error_by_hour(te, preds)
    fig_coefficients(res, "reg_06_coefficients_M2.png", title="M2")
    print("Done.")


if __name__ == "__main__":
    main()
