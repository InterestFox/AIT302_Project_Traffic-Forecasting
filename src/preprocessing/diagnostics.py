"""Data-quality and time-series diagnostics (v3 audit additions).

Outputs (results/ and figures/):
  dq_missing_before_after.csv     5-min missing values: raw (no QC) -> after QC -> after spike filter
  dq_station_completeness.csv     per station / split: complete, ratio-scaled, missing intervals
  dq_retention_by_group.csv       share of eligible rows kept (model_row) by hour, day type,
                                  peak period and current congestion state
  dq_scaled_vs_complete.csv       distribution of complete vs ratio-scaled 5-min counts
  dq_removed_rows_profile.csv     what the trailing Hampel filter removed (by split, congestion)
  ts_adf_tests.csv                ADF tests on the TRAIN part of the 15-min series
  pre_10_retention_by_group.png, pre_11_scaled_vs_complete.png, ts_01_acf_pacf.png

The correlation matrix (pre_06), VIF / exact dependencies, residual autocorrelation,
heteroscedasticity and coefficient stability are produced by preprocess.py / regression.py.

Run:  python -m src.preprocessing.diagnostics   (after preprocess.py)
"""
import contextlib
import io

import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

import config as cfg
RESULT_DIR, FIG_DIR = cfg.output_dirs("preprocessing")
from . import preprocess as P
from src.plot_style import C, apply_style, save, plt


def missing_before_after():
    """5-min station values: no QC at all vs after record QC vs after spike filter."""
    with contextlib.redirect_stdout(io.StringIO()):
        det, _ = P.load_metadata()
        raw = P.load_raw_loop(set(det.detectorid))
        grid = P.make_grid()
        r0 = raw.copy()
        r0["ts_utc"] = pd.to_datetime(r0.starttime, utc=True)
        r0 = r0.drop_duplicates(["detectorid", "ts_utc"])
        r0.loc[r0.volume == 0, "speed"] = np.nan          # undefined speed, not an error rule
        w0 = P.to_wide(P.aggregate_5min(r0, det), grid)    # no QC rules
    d = pd.read_csv(cfg.SHARED_5MIN_FILE)
    miss = pd.read_csv(RESULT_DIR / "dq_missing_summary.csv").set_index("variable")
    rows = []
    for st in ("up", "tgt", "down"):
        for v in ("vol", "occ", "speed"):
            c = f"{st}_{v}"
            rows.append({"variable": c, "intervals": len(grid),
                         "missing_raw_no_QC": int(w0[c].isna().sum()),
                         "missing_after_QC": int(miss.loc[c, "missing_after_cleaning"]),
                         "spikes_removed": int(miss.loc[c, "spikes_removed"]),
                         "missing_final": int(d[c].isna().sum())})
    t = pd.DataFrame(rows)
    for c in ("missing_raw_no_QC", "missing_after_QC", "missing_final"):
        t[c.replace("missing", "pct")] = (100 * t[c] / t.intervals).round(2)
    t.to_csv(RESULT_DIR / "dq_missing_before_after.csv", index=False)
    return t


def station_completeness(d):
    rows = []
    for st, sid in (("up", cfg.UPSTREAM_STATION), ("tgt", cfg.TARGET_STATION),
                    ("down", cfg.DOWNSTREAM_STATION)):
        for s in ("all", "train", "val", "test"):
            x = d if s == "all" else d[d.split == s]
            f = x[f"{st}_agg_flag"]
            rows.append({"station": sid, "role": st, "split": s, "intervals": len(x),
                         "complete_15of15_%": round(100 * f.eq(0).mean(), 2),
                         "ratio_scaled_%": round(100 * f.eq(1).mean(), 2),
                         "missing_%": round(100 * f.eq(2).mean(), 2),
                         "spike_removed_%": round(100 * x[f"{st}_vol_flag"].eq(2).mean(), 2)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULT_DIR / "dq_station_completeness.csv", index=False)
    return t


def retention(d):
    """Retention = model_row share among rows that COULD be used (train/val/test
    rows from 22 Sep onwards, i.e. after the 7-day lag warm-up)."""
    e = d[d.split.isin(["train", "val", "test"]) & (d.date >= "2011-09-22")].copy()
    e["hour"] = pd.to_datetime(e.time_local).dt.hour
    e["day_type"] = np.where(e.is_offday == 1, "weekend/holiday", "weekday")
    e["period"] = np.select([e.is_am_peak == 1, e.is_pm_peak == 1, e.is_offday == 1],
                            ["weekday AM peak", "weekday PM peak", "weekend/holiday"],
                            "weekday off-peak")
    e["congestion_now"] = np.select([e.tgt_speed < cfg.CONGESTION_SPEED_MPH,
                                     e.tgt_speed >= cfg.CONGESTION_SPEED_MPH],
                                    ["congested (<45 mph)", "free flow"], "speed unknown")
    rows = []
    for grp in ("hour", "day_type", "period", "congestion_now"):
        g = e.groupby(grp).model_row.agg(["size", "sum", "mean"]).reset_index()
        for r in g.itertuples(index=False):
            rows.append({"grouping": grp, "group": str(r[0]), "eligible_rows": int(r[1]),
                         "kept_rows": int(r[2]), "retention_%": round(100 * r[3], 2)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULT_DIR / "dq_retention_by_group.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    h = t[t.grouping == "hour"]
    ax[0].bar(h.group.astype(int), h["retention_%"], color=C["blue"], width=0.7)
    ax[0].set(xlabel="hour of day (local)", ylabel="rows kept (%)", ylim=(0, 100),
              title="Retention by hour")
    o = t[t.grouping.isin(["period", "congestion_now"])]
    ax[1].barh(o.group, o["retention_%"], color=[C["aqua"]] * 4 + [C["orange"]] * 3, height=0.6)
    for y, v in enumerate(o["retention_%"]):
        ax[1].text(v, y, f" {v:.0f}%", va="center", fontsize=8)
    ax[1].set(xlim=(0, 110), xlabel="rows kept (%)", title="By period / congestion now")
    fig.suptitle("Complete-case retention (eligible rows from 22 Sep)", fontsize=12)
    fig.tight_layout()
    save(fig, FIG_DIR / "pre_10_retention_by_group.png")
    return t


def scaled_vs_complete(d):
    x = d[d.tgt_agg_flag.isin([0, 1])].copy()
    x["hour"] = pd.to_datetime(x.time_local).dt.hour
    lab = {0: "complete (15/15 readings)", 1: "ratio-scaled (10-14 readings)"}
    t = x.groupby("tgt_agg_flag").tgt_vol.describe().round(1)
    t.index = [lab[i] for i in t.index]
    t["share_%"] = (100 * x.tgt_agg_flag.value_counts(normalize=True).sort_index().values).round(2)
    t.to_csv(RESULT_DIR / "dq_scaled_vs_complete.csv")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for f, col in ((0, C["blue"]), (1, C["orange"])):
        ax[0].hist(x.loc[x.tgt_agg_flag == f, "tgt_vol"], bins=40, density=True, alpha=0.6,
                   color=col, label=lab[f])
    ax[0].set(xlabel="5-min volume at station 1047", ylabel="density",
              title="Distribution")
    ax[0].legend(fontsize=8)
    sh = x.groupby("hour").tgt_agg_flag.mean() * 100
    ax[1].bar(sh.index, sh.values, color=C["orange"], width=0.7)
    ax[1].set(xlabel="hour of day (local)", ylabel="% ratio-scaled",
              title="Share of ratio-scaled counts by hour")
    fig.suptitle("Complete vs ratio-scaled 5-min counts (station 1047)", fontsize=12)
    fig.tight_layout()
    save(fig, FIG_DIR / "pre_11_scaled_vs_complete.png")
    return t


def removed_rows_profile(d):
    """Which intervals did the spike filter remove? (congestion share matters:
    removing congestion onsets makes the evaluation set easier)."""
    rows = []
    for s in ("train", "val", "test"):
        x = d[d.split == s]
        sp = x.tgt_vol_flag.eq(2)
        rows.append({"split": s, "tgt_spikes": int(sp.sum()),
                     "spikes_with_speed_<45_%": round(100 * (x.tgt_speed[sp] < 45).mean(), 1)
                     if sp.any() else np.nan,
                     "all_intervals_speed_<45_%": round(100 * (x.tgt_speed < 45).mean(), 1),
                     "spikes_04-07h_%": round(100 * pd.to_datetime(x.time_local[sp]).dt.hour
                                               .between(4, 7).mean(), 1) if sp.any() else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(RESULT_DIR / "dq_removed_rows_profile.csv", index=False)
    return t


def ts_diagnostics():
    """ADF + ACF/PACF on the TRAIN part of the gap-filled 15-min series (for the
    sequence-model teammates; they choose the final differencing themselves)."""
    s = pd.read_csv(cfg.GAPFILLED_15MIN_FILE)
    y = s.loc[s.split == "train", "flow_15min"].reset_index(drop=True)
    series = {"level": y, "first difference": y.diff().dropna(),
              "seasonal difference (lag 96 = 1 day)": y.diff(96).dropna()}
    rows = []
    for name, x in series.items():
        stat, p, lags, nobs, crit, _ = adfuller(x, autolag="AIC", result_object=False)
        rows.append({"series": name, "ADF_stat": round(stat, 3), "p_value": round(p, 4),
                     "lags_used": lags, "n": nobs, "crit_5%": round(crit["5%"], 3),
                     "stationary_at_5%": int(p < 0.05)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULT_DIR / "ts_adf_tests.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(12, 6))
    plot_acf(y, lags=200, ax=ax[0, 0], markersize=2, color=C["blue"])
    plot_pacf(y, lags=60, ax=ax[0, 1], markersize=2, method="ywm", color=C["blue"])
    yd = series["seasonal difference (lag 96 = 1 day)"]
    plot_acf(yd, lags=200, ax=ax[1, 0], markersize=2, color=C["orange"])
    plot_pacf(yd, lags=60, ax=ax[1, 1], markersize=2, method="ywm", color=C["orange"])
    ax[0, 0].set_title("ACF - 15-min flow (train)")
    ax[0, 1].set_title("PACF - 15-min flow (train)")
    ax[1, 0].set_title("ACF - daily-differenced flow (lag 96)")
    ax[1, 1].set_title("PACF - daily-differenced flow (lag 96)")
    fig.tight_layout()
    save(fig, FIG_DIR / "ts_01_acf_pacf.png")
    return t


def main():
    apply_style()
    d = pd.read_csv(cfg.SHARED_5MIN_FILE)
    for name, fn in (("Missing before/after", lambda: missing_before_after()),
                     ("Station completeness", lambda: station_completeness(d)),
                     ("Retention", lambda: retention(d)),
                     ("Complete vs scaled", lambda: scaled_vs_complete(d)),
                     ("Rows removed by spike filter", lambda: removed_rows_profile(d)),
                     ("ADF (train, 15-min)", ts_diagnostics)):
        print(f"\n=== {name} ===")
        print(fn().to_string())


if __name__ == "__main__":
    main()
