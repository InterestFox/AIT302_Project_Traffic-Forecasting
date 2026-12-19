"""
Member D reference - M3: enhanced Multiple Linear Regression (builds on M2)
==========================================================================

Baseline : M2 (full MLR, 31 features) from src/regression/regression.py (Member A).
Idea     : two weaknesses of M2
  (a) one shared daily curve for weekdays and weekends/holidays
      -> 7 interaction terms: is_offday x sin/cos(k) for k = 1..3, is_offday x flow_t0
  (b) the flow-occupancy relation is curved (traffic-flow fundamental diagram:
      above a critical occupancy, flow DROPS = congestion)
      -> 4 non-linear terms: occ_t0^2, up_occ_t0^2, down_occ_t0^2, flow_t0 x occ_t0
Selection: three variants (a), (b), (a)+(b) fitted on TRAIN and compared on
           VALIDATION (lowest RMSE); the test set is not used for the choice.
Final    : refit on train + validation, evaluated ONCE on test, against M2 and
           the two baselines, on the same rows; plus the common 15-min
           evaluation set (eval_common, 745 test origins) for comparison with
           ARIMA etc.

Outputs : results/enhancement/m3_enhancement/*.csv|json|txt, figures/m3_*.png

Run:  python -m src.enhancement.m3_enhancement      (after preprocess.py)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as cfg
RESULT_DIR, FIG_DIR = cfg.output_dirs("enhancement")
from src.plot_style import C, apply_style, save, plt
from src.regression.regression import (FULL, TARGET, MODEL_COL, OLSModel, baselines, fig_coefficients,
                        load_splits, metrics, residual_summary)

OUT = RESULT_DIR / "m3_enhancement"
OUT.mkdir(parents=True, exist_ok=True)


def add_enhanced_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered terms for the enhanced model (all computable at time t)."""
    df = df.copy()
    for k in (1, 2, 3):                      # different daily shape on off-days
        df[f"off_x_sin{k}"] = df.is_offday * df[f"tod_sin{k}"]
        df[f"off_x_cos{k}"] = df.is_offday * df[f"tod_cos{k}"]
    df["off_x_flow_t0"] = df.is_offday * df.flow_t0
    for c in ("occ_t0", "up_occ_t0", "down_occ_t0"):   # parabolic flow-occupancy
        df[f"{c}_sq"] = df[c] ** 2
    df["flow_x_occ"] = df.flow_t0 * df.occ_t0           # congestion regime switch
    return df


INTERACTIONS = [f"off_x_{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos")] + ["off_x_flow_t0"]
QUADRATIC = ["occ_t0_sq", "up_occ_t0_sq", "down_occ_t0_sq", "flow_x_occ"]
ENH_VARIANTS = {
    "M2 + day-type interactions": FULL + INTERACTIONS,
    "M2 + quadratic occupancy": FULL + QUADRATIC,
    "M2 + interactions + quadratic": FULL + INTERACTIONS + QUADRATIC,
}


def fig_m2_vs_m3(tab, seg):
    t = tab[tab.split == "test"].set_index("model")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = list(t.index)
    ax[0].barh(names[::-1], t.MAE[::-1], color=[MODEL_COL[n] for n in names[::-1]], height=0.6)
    for y, v in enumerate(t.MAE[::-1]):
        ax[0].text(v, y, f" {v:.1f}", va="center", fontsize=8)
    ax[0].set(xlabel="test MAE (veh / 15 min)", title="Overall")
    p = seg.pivot_table(index="segment", columns="model", values="MAE")
    y = np.arange(len(p))
    ax[1].barh(y + 0.2, p["M2 MLR (full)"], height=0.4, color=C["blue"], label="M2 (baseline)")
    ax[1].barh(y - 0.2, p["M3 MLR (enhanced)"], height=0.4, color=C["orange"], label="M3 (enhanced)")
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(p.index, fontsize=8)
    ax[1].set(xlabel="test MAE (veh / 15 min)", title="By situation")
    ax[1].legend(fontsize=8)
    fig.suptitle("M2 baseline vs M3 enhanced MLR (test set)", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "m3_01_m2_vs_m3.png")


def main():
    apply_style()
    tr, va, te, trva = (add_enhanced_terms(d) for d in load_splits())
    print(f"rows  train {len(tr)}  val {len(va)}  test {len(te)}")

    # ---------- 1) choose the enhancement on the VALIDATION set ------------
    sel_rows = []
    for name, feats in {"M2 MLR (full)": FULL, **ENH_VARIANTS}.items():
        m = OLSModel(feats).fit(tr)
        sel_rows.append({"variant": name, "n_features": len(feats),
                         "adj_R2_train": m.res.rsquared_adj, "AIC_train": m.res.aic,
                         **metrics(va[TARGET], m.predict(va))})
    sel = pd.DataFrame(sel_rows).round(3)
    best_variant = sel.iloc[1:].sort_values("RMSE").variant.iloc[0]
    ENH = ENH_VARIANTS[best_variant]
    sel.to_csv(OUT / "m3_selection_val.csv", index=False)
    print("\nEnhancement selection on validation set:\n", sel.to_string(index=False))
    print("Selected:", best_variant)

    specs = {"M2 MLR (full)": FULL, "M3 MLR (enhanced)": ENH}

    # ---------- 2) final: refit on train+val, evaluate once on TEST --------
    rows, final, preds = [], {}, baselines(te)
    for name, yhat in preds.items():
        rows.append({"split": "test", "model": name, **metrics(te[TARGET], yhat)})
    for name, feats in specs.items():
        final[name] = OLSModel(feats).fit(trva)
        preds[name] = final[name].predict(te)
        rows.append({"split": "test", "model": name, "n_features": len(feats),
                     **metrics(te[TARGET], preds[name])})
    tab = pd.DataFrame(rows).round(3)
    tab.to_csv(OUT / "m3_test_metrics.csv", index=False)
    print("\n", tab.to_string(index=False))

    # ---------- 3) situations ----------------------------------------------
    segs = {"Weekday AM peak (6-9h)": te.is_am_peak == 1,
            "Weekday PM peak (15-19h)": te.is_pm_peak == 1,
            "Weekday off-peak": (te.is_offday == 0) & (te.is_am_peak == 0) & (te.is_pm_peak == 0),
            "Weekend / holiday": te.is_offday == 1,
            "Congested next 15 min": te.target_congested_next15 == 1,
            "Incident active": te.incident_active == 1,
            "Raining": te.is_rain == 1}
    seg = pd.DataFrame([{"segment": s, "n": int(m.sum()), "model": n,
                         **metrics(te[TARGET][m.values], preds[n][m.values])}
                        for s, m in segs.items()
                        for n in ("B2 Persistence", "M2 MLR (full)", "M3 MLR (enhanced)")]).round(2)
    seg.to_csv(OUT / "m3_segment_metrics_test.csv", index=False)
    print("\n", seg.pivot_table(index="segment", columns="model", values="MAE").round(1))

    # ---------- 4) M3 inference & diagnostics -------------------------------
    from statsmodels.stats.diagnostic import acorr_ljungbox
    res = final["M3 MLR (enhanced)"].res
    (OUT / "m3_ols_summary.txt").write_text(res.summary().as_text())
    pd.DataFrame({"std_coef": res.params, "std_err": res.bse, "t": res.tvalues,
                  "p_value": res.pvalues}).round(4).to_csv(OUT / "m3_coefficients.csv")
    diag = residual_summary(res, te[TARGET].values - preds["M3 MLR (enhanced)"],
                            "M3 MLR (enhanced)")
    diag["selected_enhancement"] = best_variant
    (OUT / "m3_residual_diagnostics.json").write_text(json.dumps(diag, indent=2))
    acorr_ljungbox(res.resid, lags=[3, 12, 96], return_df=True).round(4).rename_axis(
        "lag").to_csv(OUT / "m3_ljung_box.csv")
    pd.DataFrame({"time_local": te.time_local, "actual": te[TARGET],
                  **{k: np.round(v, 2) for k, v in preds.items()}}).to_csv(
        OUT / "m3_test_predictions.csv", index=False)

    # ---------- 5) common 15-min evaluation set -----------------------------
    from src.evaluation.common_eval import evaluate
    val_fit = {n: OLSModel(f).fit(tr) for n, f in specs.items()}
    pf = lambda d, ms: pd.DataFrame({"origin_time_utc": d.time_utc.values,
                                     **{n: np.round(m.predict(d), 2) for n, m in ms.items()}})
    allp = pd.concat([pf(va, val_fit), pf(te, final)], ignore_index=True)
    allp.to_csv(OUT / "m3_common_eval_predictions.csv", index=False)
    ce = pd.concat([evaluate(allp, list(specs), split=s, unscaled_only=u)
                    for s in ("val", "test") for u in (False, True)]).round(3)
    ce.to_csv(OUT / "m3_common_eval_metrics.csv", index=False)
    print("\nCommon 15-min evaluation (test, eval_common):\n",
          ce[(ce.split == "test") & (ce.eval_rows == "eval_common")]
          .drop(columns=["split", "eval_rows"]).to_string(index=False))

    # ---------- 6) figures ---------------------------------------------------
    fig_m2_vs_m3(tab, seg)
    fig_coefficients(res, "m3_02_coefficients_M3.png", title="M3", folder=FIG_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
