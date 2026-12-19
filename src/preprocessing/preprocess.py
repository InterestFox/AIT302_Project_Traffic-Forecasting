"""Build shared five-minute features and 15-minute flow tables from PORTAL records."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

import config as cfg
RESULT_DIR, FIG_DIR = cfg.output_dirs("preprocessing")
from src.plot_style import C, apply_style, save, plt

STEPS_PER_DAY = 288   # 5-min intervals per day


# 1. Metadata
def load_metadata():
    """Return (detectors, stations) restricted to the study stations."""
    det = pd.read_csv(cfg.DETECTOR_FILE)
    sta = pd.read_csv(cfg.STATION_FILE)
    hwy = pd.read_csv(cfg.HIGHWAY_FILE)

    det = det[det.stationid.isin(cfg.STATIONS)].copy()
    sta = sta[sta.stationid.isin(cfg.STATIONS)].merge(hwy, on="highwayid", how="left")
    sta[["lat", "lon"]] = sta.latlon.str.split(",", expand=True).astype(float)
    sta["role"] = sta.stationid.map(cfg.STATION_ROLE)
    print("Study stations:")
    print(sta[["stationid", "role", "highwayname", "direction", "milepost",
               "locationtext", "numberlanes"]].to_string(index=False))
    return det, sta


# 2. Raw 20-second loop data
def load_raw_loop(detector_ids) -> pd.DataFrame:
    """Read the loop archive in chunks and keep only the selected detectors."""
    print("Reading the 20-second loop archive...")
    parts = [ch[ch.detectorid.isin(detector_ids)]
             for ch in pd.read_csv(cfg.RAW_LOOP_FILE, chunksize=500_000,
                                   usecols=["detectorid", "starttime", "volume", "occupancy", "speed"])]
    return pd.concat(parts, ignore_index=True)


# 3. Clean 20-second records
def clean_20s(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark invalid values as missing so lane coverage reflects usable readings."""
    df = raw.copy()
    n0 = len(df)
    report = []

    def log(rule, mask, action):
        report.append({"rule": rule, "records": int(mask.sum()),
                       "pct": round(100 * mask.sum() / n0, 3), "action": action})

    # UTC distinguishes the two local 01:00 hours on 6 November.
    df["ts_utc"] = pd.to_datetime(df.starttime, utc=True, format="mixed")

    dup = df.duplicated(["detectorid", "ts_utc"], keep="first")
    log("Duplicate (detector, timestamp)", dup, "dropped")
    df = df[~dup].copy()

    miss_vol, miss_occ = df.volume.isna(), df.occupancy.isna()
    log("Missing volume (NaN)", miss_vol, "kept as missing")
    log("Missing occupancy (NaN)", miss_occ, "kept as missing")
    log("Missing volume OR occupancy (NaN)", miss_vol | miss_occ, "kept as missing")

    bad_vol = (df.volume < 0) | (df.volume > cfg.MAX_VOL_20S)
    log(f"Volume < 0 or > {cfg.MAX_VOL_20S} veh/20s", bad_vol, "set volume, occ, speed = NaN")

    bad_occ = (df.occupancy < 0) | (df.occupancy > 100)
    log("Occupancy outside [0, 100] %", bad_occ, "set volume, occ, speed = NaN")

    stuck = (df.volume == 0) & (df.occupancy >= cfg.STUCK_OCC)
    log(f"Stuck detector (vol = 0, occ >= {cfg.STUCK_OCC}%)", stuck, "set volume, occ, speed = NaN")

    incons = (df.volume == 0) & (df.occupancy > 0) & ~stuck
    if cfg.VOL0_OCC_POS_INVALID:            # v1 / v2 behaviour
        log("Inconsistent (vol = 0 but occ > 0)", incons, "set volume, occ, speed = NaN")
        invalid_rec = bad_vol | bad_occ | stuck | incons
    else:
        # A stopped vehicle can occupy the loop without a new crossing.
        log("Potential anomaly: vol = 0 but 0 < occ < "
            f"{cfg.STUCK_OCC}% (vehicle over loop across 20-s boundary / stopped)",
            incons, "kept as valid, flagged (suspect)")
        invalid_rec = bad_vol | bad_occ | stuck
    df["suspect"] = incons & ~invalid_rec
    df.loc[invalid_rec, ["volume", "occupancy", "speed"]] = np.nan

    # Speed-only problems: the count is still usable
    spd_hi = df.speed > cfg.MAX_SPEED_MPH
    log(f"Speed > {cfg.MAX_SPEED_MPH} mph", spd_hi, "set speed = NaN")
    spd_zero = (df.volume > 0) & (df.speed <= 0)
    log("Speed = 0 while vehicles detected", spd_zero, "set speed = NaN")
    df.loc[spd_hi | spd_zero, "speed"] = np.nan
    # No vehicles -> speed undefined (not 0 mph)
    df.loc[df.volume == 0, "speed"] = np.nan

    rep = pd.DataFrame(report)
    rep.loc[len(rep)] = {"rule": "TOTAL raw 20-s records", "records": n0, "pct": 100.0,
                         "action": ""}
    return df, rep


# 4. Aggregation 20 s -> 5 min (lane) -> station
def aggregate_5min(df: pd.DataFrame, det: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each lane first, then combine lanes at the interval end time."""
    df = df.merge(det[["detectorid", "stationid", "lanenumber"]], on="detectorid")
    df["t_end"] = df.ts_utc.dt.floor(cfg.AGG_FREQ) + pd.Timedelta(cfg.AGG_FREQ)
    df["vs"] = df.volume * df.speed               # for volume-weighted speed
    df["vs_n"] = df.volume.where(df.speed.notna())

    if "suspect" not in df:
        df["suspect"] = False
    g = df.groupby(["stationid", "detectorid", "t_end"])
    lane = g.agg(vol=("volume", "sum"), n_valid=("volume", "count"),
                 occ=("occupancy", "mean"), vs=("vs", "sum"), vs_n=("vs_n", "sum"),
                 n_suspect=("suspect", "sum"))
    lane["speed"] = lane.vs / lane.vs_n.replace(0, np.nan)
    # Scale partial counts only when at least 10 of 15 readings are valid.
    R = cfg.READINGS_PER_5MIN
    ok = lane.n_valid >= cfg.MIN_VALID_READINGS
    lane["vol"] = np.where(ok, lane.vol * R / lane.n_valid.clip(lower=1), np.nan)
    lane.loc[~ok, ["occ", "speed"]] = np.nan
    lane = lane.reset_index()

    n_lanes = det.groupby("stationid").detectorid.nunique()
    lane["vs"] = lane.vol * lane.speed
    lane["vol_spd"] = lane.vol.where(lane.speed.notna())
    st = lane.groupby(["stationid", "t_end"]).agg(
        vol=("vol", "sum"), lanes_ok=("vol", "count"),
        occ=("occ", "mean"), vs=("vs", "sum"), vol_spd=("vol_spd", "sum"),
        n_valid_min=("n_valid", "min"), n_valid_sum=("n_valid", "sum"),
        lanes_reporting=("n_valid", "size"), n_suspect=("n_suspect", "sum"))
    st = st.reset_index()
    st["speed"] = st.vs / st.vol_spd.replace(0, np.nan)
    nl = st.stationid.map(n_lanes)
    # a lane with no record at all in the interval counts as 0 valid readings
    st.loc[st.lanes_reporting < nl, "n_valid_min"] = 0
    st["coverage"] = st.n_valid_sum / (R * nl)          # share of the 45 readings
    # station flow is only trusted when every lane reported
    full = st.lanes_ok == nl
    st.loc[~full, ["vol", "occ", "speed"]] = np.nan
    # Station flags: 0 complete, 1 ratio-scaled, 2 missing.
    st["agg_flag"] = np.select([~full, st.n_valid_min >= R], [2, 0], 1)
    return st[["stationid", "t_end", "vol", "occ", "speed", "n_valid_min", "coverage",
               "agg_flag", "n_suspect"]]


# 5. Continuous grid
def make_grid() -> pd.DatetimeIndex:
    start = pd.Timestamp(cfg.STUDY_START_LOCAL, tz=cfg.LOCAL_TZ).tz_convert("UTC")
    end = pd.Timestamp(cfg.STUDY_END_LOCAL, tz=cfg.LOCAL_TZ).tz_convert("UTC")
    return pd.date_range(start + pd.Timedelta(cfg.AGG_FREQ), end, freq=cfg.AGG_FREQ,
                         name="t_end")


def to_wide(st: pd.DataFrame, grid) -> pd.DataFrame:
    """One row per 5-min interval, columns like tgt_vol, up_occ, down_speed."""
    out = pd.DataFrame(index=grid)
    for sid, role in cfg.STATION_ROLE.items():
        s = st[st.stationid == sid].set_index("t_end").reindex(grid)
        for v in ("vol", "occ", "speed"):
            out[f"{role}_{v}"] = s[v].values
        if "agg_flag" in s:
            # quality columns; an interval without any record = 0 readings, missing
            out[f"{role}_n_valid_min"] = s.n_valid_min.fillna(0).astype(int).values
            out[f"{role}_coverage"] = s.coverage.fillna(0).round(4).values
            out[f"{role}_agg_flag"] = s.agg_flag.fillna(2).astype(int).values
            out[f"{role}_n_suspect"] = s.n_suspect.fillna(0).astype(int).values
    return out


def gap_lengths(isna: pd.Series) -> pd.Series:
    """Length of the missing run each NaN belongs to (0 for observed values)."""
    run_id = (~isna).cumsum()
    lengths = isna.groupby(run_id).transform("sum")
    return lengths.where(isna, 0).astype(int)


# 6. Outliers (Hampel) & missing-value handling
def hampel_train_mask(s: pd.Series, split: pd.Series) -> pd.Series:
    """Alternative centred filter for offline comparisons on training rows only."""
    tr = split.eq("train")
    x = s.where(tr)
    w = 2 * cfg.HAMPEL_WINDOW + 1
    med = x.rolling(w, center=True, min_periods=5).median()
    mad = (x - med).abs().rolling(w, center=True, min_periods=5).median()
    dev = (x - med).abs()
    return (tr
            & (dev > cfg.HAMPEL_NSIGMA * 1.4826 * mad)
            & (dev > cfg.HAMPEL_MIN_ABS)
            & (dev > cfg.HAMPEL_MIN_REL * med))


def hampel_profile_mask(s: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Alternative filter using earlier days with the same day type and time slot."""
    tr = df.split.eq("train")
    med = pd.Series(np.nan, index=s.index)
    mad = pd.Series(np.nan, index=s.index)

    def _mad(x):
        return np.nanmedian(np.abs(x - np.nanmedian(x)))

    # train: expanding over previous dates (one value per date per slot)
    t = pd.DataFrame({"v": s[tr], "g1": df.is_offday[tr], "g2": df.slot[tr],
                      "date": df.date[tr]}).sort_values("date", kind="stable")
    k = cfg.HAMPEL_MIN_PRIOR_DAYS
    g = t.groupby(["g1", "g2"]).v
    med.loc[t.index] = g.transform(lambda x: x.expanding(min_periods=k).median().shift(1))
    mad.loc[t.index] = g.transform(
        lambda x: x.expanding(min_periods=k).apply(_mad, raw=True).shift(1))

    # val / test: fixed training-period reference
    keys = [df.is_offday[tr], df.slot[tr]]
    p_med = s[tr].groupby(keys).median()
    p_mad = s[tr].groupby(keys).apply(lambda x: _mad(x.values))
    o = ~tr
    idx = pd.MultiIndex.from_arrays([df.is_offday[o], df.slot[o]])
    med.loc[o] = p_med.reindex(idx).values
    mad.loc[o] = p_mad.reindex(idx).values

    dev = (s - med).abs()
    return (
        (dev > cfg.HAMPEL_NSIGMA * 1.4826 * mad)
        & (dev > cfg.HAMPEL_MIN_ABS)
        & (dev > cfg.HAMPEL_MIN_REL * med)
    )


def hampel_mask(s: pd.Series, points: int | None = None,
                nsigma: float | None = None) -> pd.Series:
    """Compare each count with the previous seven five-minute intervals (35 minutes).
    At least five valid counts are required. A spike must exceed all three thresholds.
    """
    w = int(points or cfg.HAMPEL_TRAIL_POINTS)
    k = float(nsigma or cfg.HAMPEL_NSIGMA)

    history = s.shift(1)

    med = history.rolling(
        w, min_periods=5
    ).median()

    mad = history.rolling(
        w, min_periods=5
    ).apply(
        lambda x: np.nanmedian(
            np.abs(x - np.nanmedian(x))
        ),
        raw=True
    )

    dev = (s - med).abs()

    return (
        (dev > k * 1.4826 * mad)
        & (dev > cfg.HAMPEL_MIN_ABS)
        & (dev > cfg.HAMPEL_MIN_REL * med)
    )


def spike_mask(s: pd.Series, split: pd.Series, mode: str | None = None,
               points: int | None = None, nsigma: float | None = None) -> pd.Series:
    """Dispatch to the configured spike filter (see config.HAMPEL_MODE)."""
    mode = mode or cfg.HAMPEL_MODE
    if mode == "trailing":
        return hampel_mask(s, points, nsigma)
    if mode == "centred_train":
        return hampel_train_mask(s, split)
    if mode == "none":
        return pd.Series(False, index=s.index)
    raise ValueError(mode)


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Local-time calendar fields (needed for profiles and features)."""
    loc = df.index.tz_convert(cfg.LOCAL_TZ)
    df["time_local"] = loc.tz_localize(None)
    df["date"] = loc.date.astype(str)
    df["tod_min"] = loc.hour * 60 + loc.minute          # minute of day of interval END
    df["slot"] = df.tod_min // 5
    df["dow"] = loc.dayofweek
    df["is_holiday"] = df.date.isin(cfg.HOLIDAYS).astype(int)
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["is_offday"] = ((df.is_weekend == 1) | (df.is_holiday == 1)).astype(int)
    df["split"] = "unused"
    for name, (a, b) in cfg.SPLITS.items():
        df.loc[(df.date >= a) & (df.date <= b), "split"] = name
    return df


def historical_profile(df: pd.DataFrame, col: str, valid: pd.Series) -> pd.Series:
    """Use earlier training dates for each slot and freeze the profile after training."""
    val = df[col].where(valid.astype(bool))
    tr = df.split == "train"
    out = pd.Series(np.nan, index=df.index)

    # train: values from previous dates only (one value per date per slot)
    t = pd.DataFrame({"v": val[tr], "g1": df.is_offday[tr], "g2": df.slot[tr],
                      "date": df.date[tr]}).sort_values(["date"], kind="stable")
    t["prof"] = (t.groupby(["g1", "g2"]).v
                   .transform(lambda x: x.expanding(min_periods=1).median().shift(1)))
    out.loc[t.index] = t.prof

    # val / test: fixed full-training-period median
    prof = val[tr].groupby([df.is_offday[tr], df.slot[tr]]).median()
    other = ~tr
    idx = pd.MultiIndex.from_arrays([df.is_offday[other], df.slot[other]])
    out.loc[other] = prof.reindex(idx).values
    return out


def clean_and_mark_missing(wide: pd.DataFrame, mode: str | None = None,
                           points: int | None = None,
                           nsigma: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave gaps unfilled. Flags distinguish observed (0), missing (1) and filtered (2) values."""
    df = wide.copy()
    rows = []
    for role in cfg.STATION_ROLE.values():
        for v in ("vol", "occ", "speed"):
            col = f"{role}_{v}"
            s = df[col].copy()
            flag = pd.Series(0, index=df.index)
            n_missing = int(s.isna().sum())
            flag[s.isna()] = 1
            spikes = (spike_mask(s, df.split, mode, points, nsigma) if v == "vol"
                      else pd.Series(False, index=s.index))
            s[spikes] = np.nan
            flag[spikes] = 2
            df[col] = s
            df[f"{col}_flag"] = flag
            rows.append({"variable": col, "missing_after_cleaning": n_missing,
                         "spikes_removed": int(spikes.sum()),
                         "missing_total": int(s.isna().sum()),
                         "pct_missing": round(100 * s.isna().mean(), 2)})
    return df, pd.DataFrame(rows)


# 7. External tables
def load_weather(grid) -> pd.DataFrame:
    """KPDX METAR-style reports, merged *as of* each interval end (only reports
    already published are used -> no look-ahead). Missing values are kept as NaN."""
    w = pd.read_csv(cfg.WEATHER_FILE)
    w = w[w.stationid == cfg.WEATHER_STATION].copy()
    w["t"] = pd.to_datetime(w.reporttime, utc=True, format="mixed")
    w = w.drop_duplicates("t").sort_values("t")
    txt = w.weathertext.fillna("").str.lower()
    w["is_rain"] = txt.str.contains("rain|drizzle").astype(int)
    w["is_fog_mist"] = txt.str.contains("fog|mist|haze").astype(int)
    # Exclude wind speed because many airport reports lack this field.
    w = w.rename(columns={"tempf": "temp_f", "humiditypercent": "humidity"})
    # no interpolation / filling: a missing value in a report stays missing
    w["wx_time"] = w.t
    keep = ["t", "wx_time", "temp_f", "humidity", "precip", "is_rain", "is_fog_mist"]
    g = pd.DataFrame({"t": grid})
    m = pd.merge_asof(g, w[keep], on="t", direction="backward",
                      tolerance=pd.Timedelta("3h"))
    m["wx_age_min"] = (m.t - m.wx_time).dt.total_seconds() / 60
    m = m.drop(columns=["wx_time"]).set_index("t")
    # no report within 3 h, or the report lacks a value -> NaN -> row not used
    return m


def load_incidents(grid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Number of incidents active on I-205 NB near the target at each time."""
    inc = pd.read_csv(cfg.INCIDENT_FILE)
    lo, hi = cfg.INCIDENT_MP_RANGE
    inc = inc[(inc.highwayid == cfg.INCIDENT_HIGHWAY_ID)
              & inc.primarymilepost.between(lo, hi)].copy()
    start = pd.to_datetime(inc.starttime, format="%m/%d/%y %H:%M")
    inc["start"] = (start.dt.tz_localize(cfg.LOCAL_TZ, ambiguous=True,
                                         nonexistent="shift_forward").dt.tz_convert("UTC"))
    inc["dur"] = pd.to_timedelta(inc.duration)          # all 76 have a duration
    inc["end"] = inc.start + inc.dur
    t = pd.Series(grid)
    active = np.zeros(len(grid), dtype=int)
    for s, e in zip(inc.start, inc.end):
        # interval (t-5min, t] overlaps [s, e)
        active += ((t > s) & (t - pd.Timedelta(cfg.AGG_FREQ) < e)).values
    out = pd.DataFrame({"incident_active": (active > 0).astype(int),
                        "incident_count": active}, index=grid)
    return out, inc


# 8. Features & targets
def same_local_time_shift(df: pd.DataFrame, col: str, days: int) -> pd.Series:
    """Value of `col` at the same LOCAL clock time `days` earlier (correct across
    the DST change, unlike a fixed UTC shift)."""
    key = df.time_local
    lookup = pd.Series(df[col].values, index=key)
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    return pd.Series(lookup.reindex(key - pd.Timedelta(days=days)).values, index=df.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    h = cfg.HORIZON_STEPS
    v = df.tgt_vol

    # targets (future, never used as features)
    df["target_flow_next15"] = sum(v.shift(-k) for k in range(1, h + 1))
    df["target_speed_next15"] = df.tgt_speed.rolling(h).mean().shift(-h)
    df["target_occ_next15"] = df.tgt_occ.rolling(h).mean().shift(-h)
    # missing future speed -> label stays missing (NaN), NOT "not congested"
    df["target_congested_next15"] = (
        (df.target_speed_next15 < cfg.CONGESTION_SPEED_MPH).astype("Int64")
        .where(df.target_speed_next15.notna(), pd.NA))
    fut_flag = pd.concat([df.tgt_vol_flag.shift(-k) for k in range(1, h + 1)], axis=1)
    # Keep the full 15-minute target within the origin split.
    fut_split = pd.concat([df.split.shift(-k) for k in range(1, h + 1)], axis=1)
    df["target_same_split"] = fut_split.eq(df.split, axis=0).all(axis=1).astype(int)
    # Require all four shared targets.
    df["target_valid"] = ((fut_flag == 0).all(axis=1)
                          & df.target_same_split.eq(1)
                          & df[TARGETS].notna().all(axis=1)).astype(int)
    # Track scaled counts for the unscaled-target sensitivity check.
    if "tgt_agg_flag" in df:
        fut_agg = pd.concat([df.tgt_agg_flag.shift(-k) for k in range(1, h + 1)], axis=1)
        fut_cov = pd.concat([df.tgt_coverage.shift(-k) for k in range(1, h + 1)], axis=1)
        df["target_n_scaled"] = fut_agg.eq(1).sum(axis=1).astype(int)
        df["target_fully_observed"] = fut_agg.eq(0).all(axis=1).astype(int)
        df["target_coverage"] = fut_cov.mean(axis=1).round(4)
    # first / last 5-min interval covered by the target window (local time)
    df["target_window_start"] = df.time_local                       # exclusive
    df["target_window_end"] = df.time_local + pd.Timedelta(minutes=5 * h)

    # recent history of the target station
    df["flow_t0"] = v                                    # last 5 min
    df["flow_lag1"] = v.shift(1)
    df["flow_lag2"] = v.shift(2)
    df["flow_last15"] = v.rolling(3).sum()
    df["flow_prev15"] = df.flow_last15.shift(3)
    df["flow_trend15"] = df.flow_last15 - df.flow_prev15
    df["flow_last60_avg15"] = v.rolling(12).sum() / 4
    df["speed_t0"] = df.tgt_speed
    df["occ_t0"] = df.tgt_occ
    df["speed_last15"] = df.tgt_speed.rolling(3).mean()
    df["occ_last15"] = df.tgt_occ.rolling(3).mean()

    # spatial neighbours
    df["up_flow_last15"] = df.up_vol.rolling(3).sum()
    df["up_occ_t0"] = df.up_occ
    df["up_speed_t0"] = df.up_speed
    df["down_flow_last15"] = df.down_vol.rolling(3).sum()
    df["down_occ_t0"] = df.down_occ
    df["down_speed_t0"] = df.down_speed

    # seasonality (same local time yesterday / last week, train profile)
    df["flow_yday_next15"] = same_local_time_shift(df, "target_flow_next15", 1)
    df["flow_lastweek_next15"] = same_local_time_shift(df, "target_flow_next15", 7)
    df["hist_profile_next15"] = historical_profile(df, "target_flow_next15", df.target_valid)

    # calendar: smooth time-of-day encoding (Fourier terms)
    ang = 2 * np.pi * df.tod_min / 1440
    for k in (1, 2, 3):
        df[f"tod_sin{k}"] = np.sin(k * ang)
        df[f"tod_cos{k}"] = np.cos(k * ang)
    df["hour"] = df.tod_min // 60 % 24
    # Regression peak flags include 09:00 and 19:00 on non-holiday weekdays.
    df["is_am_peak"] = (df.dow.lt(5) & df.is_holiday.eq(0) & df.tod_min.between(6 * 60, 9 * 60)).astype(int)
    df["is_pm_peak"] = (df.dow.lt(5) & df.is_holiday.eq(0) & df.tod_min.between(15 * 60, 19 * 60)).astype(int)

    return df


# 15-minute series for AR and ARIMA
def build_15min_series(df, grid) -> pd.DataFrame:
    """Non-overlapping 15-min station-1047 series. A 15-min value is only
    defined when all three 5-min values are observed (no filling here)."""
    r = dict(label="right", closed="right")
    n_miss = df.tgt_vol_flag.gt(0).resample("15min", **r).sum()
    ts15 = pd.DataFrame({
        "flow_15min": df.tgt_vol.resample("15min", **r).sum(min_count=3),
        "speed_15min": df.tgt_speed.resample("15min", **r).mean(),
        "occ_15min": df.tgt_occ.resample("15min", **r).mean(),
        "n_missing_5min": n_miss,
        # how many of the 3 observed 5-min counts were ratio-scaled (agg flag 1)
        "n_scaled_5min": df.tgt_agg_flag.eq(1).resample("15min", **r).sum()})
    ts15.loc[ts15.n_missing_5min > 0, ["flow_15min", "speed_15min", "occ_15min"]] = np.nan
    ts15 = ts15[(ts15.index > grid[0] - pd.Timedelta("1min")) & (ts15.index <= grid[-1])]
    ts15 = add_calendar(ts15)
    return ts15.reset_index().rename(columns={"t_end": "time_utc"})


def gap_fill_15min(ts15: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill a separate copy for diagnostics and sensitivity checks only.
    Interpolate short training gaps and use training profiles for other gaps.
    """
    d = ts15.copy()
    # trim the stretch without any data at the start/end (no data exists on 15 Nov)
    obs = d.flow_15min.notna()
    first, last = obs.idxmax(), obs[::-1].idxmax()
    removed = d.loc[(d.index < first) | (d.index > last), "time_local"]
    d = d.loc[first:last].reset_index(drop=True)
    na = d.flow_15min.isna()
    glen = gap_lengths(na)
    is_tr = d.split.eq("train")
    # train-only interpolation: a gap qualifies only if both neighbours are train
    s_tr = pd.Series(d.flow_15min.where(is_tr).values, index=pd.to_datetime(d.time_utc))
    interp_ok = s_tr.interpolate(method="time", limit_area="inside").notna().values
    short = na & is_tr & (glen <= cfg.MAX_FILL_GAP_15MIN) & interp_ok
    long_ = na & ~short
    # 0 observed | 1 train: offline linear interpolation (train neighbours only)
    # 2 train: train-period median of same slot/day type
    # 3 val/test: CAUSAL fill = train-period median of same slot/day type
    d["fill_flag"] = np.select([short, long_ & is_tr, long_ & ~is_tr], [1, 2, 3], 0)
    d["slot15"] = d.time_local.dt.hour * 4 + d.time_local.dt.minute // 15
    tr = d[is_tr & ~na]
    rows = []
    for col in ("flow_15min", "speed_15min", "occ_15min"):
        s = pd.Series(d[col].where(is_tr).values, index=pd.to_datetime(d.time_utc))
        interp = s.interpolate(method="time", limit_area="inside").values
        prof = tr.groupby(["is_offday", "slot15"])[col].median()
        prof_v = prof.reindex(pd.MultiIndex.from_arrays([d.is_offday, d.slot15])).values
        d[col] = np.where(short, interp, np.where(long_, prof_v, d[col]))
        rows.append({"variable": col, "rows": len(d), "observed": int((~na).sum()),
                     "interpolated_train_le_1h": int(short.sum()),
                     "profile_filled": int(long_.sum()),
                     "profile_filled_val_test": int((long_ & ~is_tr).sum()),
                     "still_missing": int(d[col].isna().sum())})
    rep = pd.DataFrame(rows)
    rep["removed_trailing_slots"] = len(removed)
    rep["series_end_local"] = str(d.time_local.iloc[-1])
    rep["gaps_le_1h"] = int(((glen > 0) & (glen <= cfg.MAX_FILL_GAP_15MIN) & na & ~na.shift(fill_value=False)).sum())
    rep["gaps_gt_1h"] = int(((glen > cfg.MAX_FILL_GAP_15MIN) & na & ~na.shift(fill_value=False)).sum())
    return d, rep


# Common evaluation origins for flow forecasts
def build_common_eval(df: pd.DataFrame) -> pd.DataFrame:
    """Match flow models at the same UTC origins with observed next-interval targets."""
    d = df[df.index.minute % 15 == 0].copy()
    # observed flow target = all 3 future 5-min counts observed (flag 0)
    fut_flag_ok = pd.concat([df.tgt_vol_flag.shift(-k) for k in (1, 2, 3)], axis=1
                            ).eq(0).all(axis=1).reindex(d.index)
    tgt_obs = d.target_flow_next15.notna()
    out = pd.DataFrame({
        "origin_time_utc": d.index,
        "origin_time_local": d.time_local.values,
        "target_start_local": d.time_local.values,
        "target_end_local": d.target_window_end.values,
        "split": d.split.values, "dow": d.dow.values, "is_offday": d.is_offday.values,
        "hour": d.hour.values,
        "actual_flow_next15": d.target_flow_next15.values,
        "actual_observed": (tgt_obs & fut_flag_ok).astype(int).values,
        "target_same_split": d.target_same_split.values,
        "target_n_scaled": d.target_n_scaled.values,
        "target_fully_observed": d.target_fully_observed.values,
        "pred_persistence": d.flow_last15.values,
        "pred_historical_average": d.hist_profile_next15.values,
        "mlr_inputs_complete": d.model_row.values,
    })
    base = (out.actual_observed.eq(1) & out.target_same_split.eq(1)
            & out.split.isin(["train", "val", "test"])
            & out.pred_persistence.notna() & out.pred_historical_average.notna())
    out["eval_common"] = (base & out.mlr_inputs_complete.eq(1)).astype(int)
    out["eval_common_unscaled"] = (out.eval_common.eq(1) & out.target_n_scaled.eq(0)).astype(int)
    out["origin_time_utc"] = out.origin_time_utc.dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    return out


def split_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, time range and target-window range per split, incl. purged rows."""
    rows = []
    for s in ("train", "val", "test"):
        d = df[df.split == s]
        m = d[d.model_row == 1]
        rows.append({
            "split": s, "grid_rows": len(d),
            "purged_target_crosses_boundary": int((d.target_same_split == 0).sum()),
            "model_rows": len(m),
            "first_origin_local": m.time_local.min(), "last_origin_local": m.time_local.max(),
            "first_target_window": f"({m.target_window_start.min()}, {m.target_window_end.min()}]",
            "last_target_window": f"({m.target_window_start.max()}, {m.target_window_end.max()}]",
            "mean_target": round(m.target_flow_next15.mean(), 1),
            "std_target": round(m.target_flow_next15.std(), 1),
            "congested_share": round(m.target_congested_next15.astype(float).mean(), 4),
            "fully_observed_target_share": round(m.target_fully_observed.mean(), 4)})
    return pd.DataFrame(rows)


# 9. Figures
def fig_quality_rules(rep: pd.DataFrame):
    r = rep[rep.rule != "TOTAL raw 20-s records"].sort_values("records")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(r.rule, r.records, color=C["blue"], height=0.6)
    for y, (n, p) in enumerate(zip(r.records, r.pct)):
        ax.text(n, y, f"  {n:,} ({p:.2f}%)", va="center", fontsize=8, color=C["ink2"])
    ax.set_xlabel("Number of 20-second lane records")
    ax.set_title("Data-quality checks on raw 20-s loop records (9 detectors)")
    ax.set_xlim(0, max(1, r.records.max() * 1.35))
    ax.grid(axis="y", visible=False)
    save(fig, FIG_DIR / "pre_01_quality_rules.png")


def fig_missing_heatmap(raw_wide, df):
    """Day x time-of-day status of the target station flow, before vs after."""
    tmp = df[["date", "slot"]].copy()
    tmp["before"] = raw_wide.tgt_vol.isna().astype(int).values
    tmp["after"] = df.tgt_vol_flag.values
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    from matplotlib.colors import ListedColormap
    cmap_b = ListedColormap([C["grid"], C["red"]])
    cmap_a = ListedColormap([C["grid"], C["red"], C["violet"]])
    for ax, col, cmap, title, vmax in (
            (axes[0], "before", cmap_b, "Before: missing 5-min intervals (red)", 1),
            (axes[1], "after", cmap_a, "After: observed / missing (not used) / spike removed", 2)):
        piv = tmp.pivot_table(index="date", columns="slot", values=col, aggfunc="max")
        ax.imshow(piv.values, aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                  interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(np.arange(0, 289, 48))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)])
        ax.set_xlabel("Time of day")
        ax.grid(False)
    axes[0].set_yticks(np.arange(0, len(piv), 7))
    axes[0].set_yticklabels(piv.index[::7])
    axes[0].set_ylabel("Date")
    import matplotlib.patches as mp
    axes[1].legend(handles=[mp.Patch(color=c, label=l) for c, l in
                            ((C["grid"], "observed"), (C["red"], "missing - not used"),
                             (C["violet"], "spike removed - not used"))],
                   loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.suptitle("Station 1047 (I-205 NB @ Foster) - 5-min flow completeness", fontweight="bold")
    save(fig, FIG_DIR / "pre_02_missing_heatmap_before_after.png")


def fig_before_after_series(raw_wide, df):
    """Show the day with the richest mix of problems (but not an all-missing day)."""
    flag = df.tgt_vol_flag
    per_day = df.assign(f=flag).groupby("date").f.agg(
        n_types=lambda s: s[s > 0].nunique(), n=lambda s: (s > 0).sum(),
        miss_share=lambda s: (s == 1).mean())
    per_day = per_day[per_day.miss_share < 0.5].sort_values(["n_types", "n"])
    day = per_day.index[-1]
    m = (df.date >= str(pd.Timestamp(day) - pd.Timedelta(days=1))[:10]) & \
        (df.date <= str(pd.Timestamp(day) + pd.Timedelta(days=1))[:10])
    x = df.time_local[m]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axes[0].plot(x, raw_wide.tgt_vol[m], color=C["ink2"], lw=1)
    axes[0].set_title("Before: raw 5-min aggregated flow (gaps = missing data)", fontsize=10)
    axes[1].plot(x, df.tgt_vol[m], color=C["blue"], lw=1, label="cleaned series")
    mm = m & flag.eq(2)
    if mm.any():
        axes[1].scatter(df.time_local[mm], raw_wide.tgt_vol[mm], s=14, color=C["violet"],
                        marker="x", label="spike removed", zorder=3)
    axes[1].set_title("After: spikes removed, gaps left empty (rows not used)", fontsize=10)
    axes[1].legend(ncol=4, loc="upper left")
    for ax in axes:
        ax.set_ylabel("veh / 5 min")
    fig.suptitle("Preprocessing before vs after - station 1047", fontweight="bold")
    save(fig, FIG_DIR / "pre_03_before_after_timeseries.png")


def fig_profiles(df):
    d = df[df.target_valid == 1]
    fig, ax = plt.subplots(figsize=(9, 4))
    for off, col, lab in ((0, C["blue"], "Weekday"), (1, C["orange"], "Weekend / holiday")):
        g = d[d.is_offday == off].groupby("tod_min").tgt_vol
        q = g.quantile([.25, .5, .75]).unstack()
        hrs = q.index / 60
        ax.fill_between(hrs, q[0.25] * 12, q[0.75] * 12, color=col, alpha=0.15, lw=0)
        ax.plot(hrs, q[0.5] * 12, color=col, label=f"{lab} (median, IQR band)")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of day (local)")
    ax.set_ylabel("Flow (veh/h, 3 lanes)")
    ax.set_title("Daily traffic-flow profile at station 1047")
    ax.legend()
    save(fig, FIG_DIR / "pre_04_daily_profiles.png")


def fig_split(df):
    daily = df.groupby("date").agg(flow=("tgt_vol", "sum"), split=("split", "first"))
    x = pd.to_datetime(daily.index)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    col = {"train": C["blue"], "val": C["orange"], "test": C["aqua"]}
    for s in ("train", "val", "test"):
        mm = daily.split == s
        ax.bar(x[mm], daily.flow[mm] / 1000, color=col[s], width=0.8,
               label=f"{s} ({mm.sum()} days)")
    ax.set_ylabel("Daily vehicles (thousands)")
    ax.set_title("Chronological train / validation / test split (daily volume, station 1047)")
    ax.legend(ncol=3, loc="lower left")
    save(fig, FIG_DIR / "pre_05_split_timeline.png")


def fig_correlation(df, cols):
    d = df.loc[df.target_valid == 1, cols + ["target_flow_next15"]].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(d.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.index, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
    ax.set_title("Feature correlation matrix (valid rows)")
    save(fig, FIG_DIR / "pre_06_feature_correlation.png")


def fig_row_funnel(df):
    """How many 5-min rows survive each complete-case filter (no imputation)."""
    wx = ["temp_f", "humidity", "precip", "is_rain", "is_fog_mist"]
    traffic = [c for c in FEATURES if c not in wx]
    s0 = df.split.ne("unused")
    s1 = s0 & df.target_valid.eq(1)
    s2 = s1 & df.flow_lastweek_next15.notna()
    s3 = s2 & df[traffic].notna().all(axis=1)
    s4 = s3 & df[wx].notna().all(axis=1)
    steps = [("5-min grid (15 Sep - 15 Nov)", len(df)),
             ("targets: all 4 observed, same split", int(s1.sum())),
             ("last-week value exists (drops first 7 days)", int(s2.sum())),
             ("all traffic features observed", int(s3.sum())),
             ("all weather features observed  = final rows", int(s4.sum()))]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(steps))[::-1]
    vals = [v for _, v in steps]
    ax.barh(y, vals, color=[C["muted"]] * (len(steps) - 1) + [C["blue"]], height=0.6)
    for yi, (lab, v), prev in zip(y, steps, [None] + vals[:-1]):
        txt = f"  {v:,}" + (f"   (-{prev - v:,})" if prev is not None else "")
        ax.text(v, yi, txt, va="center", fontsize=8.5, color=C["ink2"])
    ax.set_yticks(y)
    ax.set_yticklabels([l for l, _ in steps], fontsize=9)
    ax.set_xlim(0, len(df) * 1.25)
    ax.set_xlabel("Number of 5-min rows")
    ax.set_title("Complete-case filtering: rows with any missing value are not used")
    ax.grid(axis="y", visible=False)
    save(fig, FIG_DIR / "pre_08_row_funnel.png")
    return pd.DataFrame(steps, columns=["step", "rows"])


def fig_distribution(raw_wide, df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, v, lab in zip(axes, ("vol", "speed", "occ"),
                          ("Flow (veh / 5 min)", "Speed (mph)", "Occupancy (%)")):
        b = raw_wide[f"tgt_{v}"].dropna()
        a = df[f"tgt_{v}"]
        bins = np.linspace(min(b.min(), a.min()), max(b.max(), a.max()), 50)
        ax.hist(b, bins=bins, color=C["muted"], alpha=0.8, label=f"before (n={len(b):,})")
        ax.hist(a, bins=bins, histtype="step", color=C["blue"], lw=1.6, label=f"after (n={len(a):,})")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Count of 5-min intervals")
    axes[0].legend()
    fig.suptitle("Distributions before vs after preprocessing - station 1047", fontweight="bold")
    save(fig, FIG_DIR / "pre_07_distribution_before_after.png")


# Main
FEATURES = [
    "flow_t0", "flow_lag1", "flow_lag2", "flow_last15", "flow_prev15", "flow_trend15",
    "flow_last60_avg15", "speed_t0", "occ_t0", "speed_last15", "occ_last15",
    "up_flow_last15", "up_occ_t0", "up_speed_t0", "down_flow_last15", "down_occ_t0",
    "down_speed_t0", "flow_yday_next15", "flow_lastweek_next15", "hist_profile_next15",
    "tod_sin1", "tod_cos1", "tod_sin2", "tod_cos2", "tod_sin3", "tod_cos3",
    "dow", "is_weekend", "is_holiday", "is_offday", "is_am_peak", "is_pm_peak",
    "temp_f", "humidity", "precip", "is_rain", "is_fog_mist",
    "incident_active", "incident_count",
]
TARGETS = ["target_flow_next15", "target_speed_next15", "target_occ_next15",
           "target_congested_next15"]


def build(destination):
    apply_style()
    det, sta = load_metadata()

    raw = load_raw_loop(set(det.detectorid))
    print(f"Raw 20-s records: {len(raw):,}")
    clean, rep = clean_20s(raw)
    print(rep.to_string(index=False))

    st5 = aggregate_5min(clean, det)
    grid = make_grid()
    raw_wide = to_wide(st5, grid)

    # gap diagnostics
    glen = gap_lengths(raw_wide.tgt_vol.isna())
    runs = glen[glen > 0].groupby((glen != glen.shift()).cumsum()).first()
    gap_stats = {
        "grid_intervals": len(grid),
        "expected_intervals_62_days_plus_DST_hour": 62 * STEPS_PER_DAY + 12,
        "target_missing_intervals": int(raw_wide.tgt_vol.isna().sum()),
        "target_missing_pct": round(100 * raw_wide.tgt_vol.isna().mean(), 2),
        "number_of_gaps": int(len(runs)),
        "gaps_le_15min": int((runs <= cfg.MAX_INTERP_GAP).sum()),
        "gaps_gt_15min": int((runs > cfg.MAX_INTERP_GAP).sum()),
        "longest_gap_hours": round(runs.max() * 5 / 60, 2) if len(runs) else 0,
    }
    print("Gap diagnostics:", gap_stats)

    df, imp_rep = clean_and_mark_missing(add_calendar(raw_wide.copy()))
    print(imp_rep.to_string(index=False))

    wx = load_weather(grid)
    inc, inc_tab = load_incidents(grid)
    df = df.join(wx).join(inc)
    print(f"Incidents on I-205 NB MP {cfg.INCIDENT_MP_RANGE}: {len(inc_tab)}; "
          f"active in {df.incident_active.mean():.2%} of intervals")

    # station metadata merged as constant context columns
    tgt_meta = sta.set_index("stationid").loc[cfg.TARGET_STATION]
    df["station_id"] = cfg.TARGET_STATION
    df["station_name"] = tgt_meta.locationtext
    df["milepost"] = tgt_meta.milepost
    df["n_lanes"] = int(tgt_meta.numberlanes)

    df = build_features(df)

    # Complete cases require every predictor and a valid target in the same split.
    df["model_row"] = (df[FEATURES].notna().all(axis=1)
                       & df.target_valid.eq(1) & df.split.ne("unused")).astype(int)

    out = df.reset_index().rename(columns={"t_end": "time_utc"})
    meta_cols = ["time_utc", "time_local", "date", "split", "station_id", "station_name",
                 "milepost", "n_lanes", "model_row", "target_valid", "target_same_split",
                 "tgt_vol_flag", "up_vol_flag", "down_vol_flag"]
    raw_cols = ["tgt_vol", "tgt_occ", "tgt_speed", "up_vol", "up_occ", "up_speed",
                "down_vol", "down_occ", "down_speed"]
    quality_cols = ["tgt_n_valid_min", "tgt_coverage", "tgt_agg_flag", "tgt_n_suspect",
                    "up_agg_flag", "down_agg_flag",
                    "target_n_scaled", "target_fully_observed", "target_coverage",
                    "target_window_start", "target_window_end"]
    out = out[meta_cols + raw_cols + FEATURES + TARGETS + quality_cols]
    out.to_csv(destination / cfg.SHARED_5MIN_FILE.name, index=False)

    ts15 = build_15min_series(df, grid)
    cols15 = ["time_utc", "time_local", "date", "split", "dow", "is_offday"]
    ts15[cols15 + ["flow_15min", "speed_15min", "occ_15min", "n_missing_5min",
                   "n_scaled_5min"]].to_csv(
        destination / cfg.FLOW_15MIN_FILE.name, index=False)
    filled, fill_rep = gap_fill_15min(ts15)
    filled[cols15 + ["flow_15min", "speed_15min", "occ_15min", "fill_flag",
                     "n_scaled_5min"]].to_csv(
        destination / cfg.GAPFILLED_15MIN_FILE.name, index=False)
    fill_rep.to_csv(RESULT_DIR / "dq_15min_gapfill_summary.csv", index=False)
    print(fill_rep.to_string(index=False))

    ce = build_common_eval(df)
    ce.to_csv(destination / cfg.COMMON_EVAL_FILE.name, index=False)
    ce_sum = ce.groupby("split")[["eval_common", "eval_common_unscaled"]].sum()
    ce_sum["origins"] = ce.groupby("split").size()
    ce_sum.to_csv(RESULT_DIR / "common_eval_summary.csv")
    print("Common evaluation set (15-min origins):\n", ce_sum)

    rep.to_csv(RESULT_DIR / "dq_20s_rules.csv", index=False)
    imp_rep.to_csv(RESULT_DIR / "dq_missing_summary.csv", index=False)
    split_sum = split_ranges(df)
    split_sum.to_csv(RESULT_DIR / "split_summary.csv", index=False)
    desc = out.loc[out.model_row == 1, FEATURES + TARGETS].describe().T.round(3)
    desc.to_csv(RESULT_DIR / "feature_descriptive_stats.csv")
    summary = {"version": "v3 (audit revision)",
               "settings": {"HAMPEL_MODE": cfg.HAMPEL_MODE,
                            "HAMPEL_TRAIL_POINTS": cfg.HAMPEL_TRAIL_POINTS,
                            "HAMPEL_NSIGMA": cfg.HAMPEL_NSIGMA,
                            "VOL0_OCC_POS_INVALID": cfg.VOL0_OCC_POS_INVALID,
                            "MIN_VALID_READINGS": cfg.MIN_VALID_READINGS},
               "gap_diagnostics": gap_stats,
               "rows_total": len(out), "rows_model": int(out.model_row.sum()),
               "n_features": len(FEATURES),
               "spikes_removed": {r.variable: int(r.spikes_removed) for r in imp_rep.itertuples()
                                  if r.variable.endswith("_vol")},
               "incidents_used": len(inc_tab),
               "congested_share_next15": round(float(out.loc[out.model_row == 1,
                                                       "target_congested_next15"].astype(float).mean()), 4)}
    (RESULT_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2))
    print(split_sum.to_string(index=False))
    print(json.dumps(summary, indent=2))

    fig_quality_rules(rep)
    fig_missing_heatmap(raw_wide, df)
    fig_before_after_series(raw_wide, df)
    fig_profiles(df)
    fig_split(df)
    corr_cols = [c for c in FEATURES if c not in ("dow", "is_weekend", "is_holiday",
                                                  "incident_count", "tod_sin3", "tod_cos3")]
    fig_correlation(df, corr_cols)
    fig_distribution(raw_wide, df)
    funnel = fig_row_funnel(df)
    funnel.to_csv(RESULT_DIR / "dq_row_funnel.csv", index=False)
    print(funnel.to_string(index=False))
    print("Done.")
