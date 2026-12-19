"""Use A's supplied five-minute grid. No raw loop data or gap filling."""

from .config import (
    DATA,
    CAL,
    EXTRA,
    Y,
    Z,
    TZ,
    H,
    SCENES,
    STATES,
    timed,
    same,
    save,
    dump,
)
from config import CONGESTION_SPEED_MPH
import numpy as np
import pandas as pd


def read():
    g = timed(DATA / "shared_dataset_5min.csv")
    ce = timed(DATA / "common_evaluation_dataset.csv", "origin_time_utc")
    raw = timed(DATA / "station1047_flow_15min.csv")
    filled = timed(DATA / "station1047_flow_15min_gapfilled.csv")
    shape = [len(g), len(g.columns) + 1]
    assert shape == [17868, 77] and g.station_id.eq(1047).all()
    for frame, step in [(g, 5), (ce, 15), (raw, 15), (filled, 15)]:
        assert frame.index.equals(
            pd.date_range(frame.index.min(), frame.index.max(), freq=f"{step}min")
        )
    assert filled.index.equals(raw.index[: len(filled)])
    observed = raw.flow_15min.reindex(filled.index).dropna()
    same(filled.loc[observed.index, "flow_15min"], observed)
    local = g.index.tz_convert(TZ).tz_localize(None)
    assert (pd.to_datetime(g.time_local) == local).all()
    g["end_utc"] = g.index + H
    g["end_local"] = g.end_utc.dt.tz_convert(TZ)
    g["common"] = ce.eval_common.reindex(g.index, fill_value=0).eq(1)
    g["current"] = g.speed_t0.lt(CONGESTION_SPEED_MPH).astype(int)
    g["scene"] = np.select(
        [g.is_offday.eq(1), g.is_am_peak.eq(1), g.is_pm_peak.eq(1)],
        [SCENES[3], SCENES[0], SCENES[1]],
        SCENES[2],
    )
    for x, k in zip(CAL[:6] + ["flow_t0"], EXTRA[:7]):
        g[k] = g.is_offday * g[x]
    for x in ["occ_t0", "up_occ_t0", "down_occ_t0"]:
        g[x + "_sq"] = g[x] ** 2
    g["flow_x_occ"] = g.flow_t0 * g.occ_t0
    d = g.loc[g.model_row.eq(1)].copy()
    d[Z] = d[Z].astype(int)
    d["state"] = np.take(STATES, 2 * d.current + d[Z])
    assert d.groupby("split").size().to_dict() == dict(train=7943, val=2142, test=2226)
    assert d.target_same_split.eq(1).all() and d.target_valid.eq(1).all()
    for j in (1, 2, 3):
        assert g.split.shift(-j).loc[d.index].eq(d.split).all()
    same(d[Y], g.tgt_vol.rolling(3).sum().shift(-3).loc[d.index])
    same(d.target_speed_next15, g.tgt_speed.rolling(3).mean().shift(-3).loc[d.index])
    same(d[Z], d.target_speed_next15.lt(CONGESTION_SPEED_MPH).astype(int))
    same(d.speed_t0, d.tgt_speed)
    f = d[d.common]
    e = ce[ce.eval_common.eq(1)]
    assert f.index.equals(e.index) and e.split.eq(f.split).all()
    assert f.groupby("split").size().to_dict() == dict(train=2662, val=715, test=745)
    same(f[Y], e.actual_flow_next15)
    same(f[Y], raw.loc[f.index + H, "flow_15min"])
    same(f.flow_last15, e.pred_persistence)
    same(f.hist_profile_next15, e.pred_historical_average)
    assert (pd.to_datetime(e.target_start_local) == pd.to_datetime(f.time_local)).all()
    bad = g.end_local.dt.tz_localize(None).ne(pd.to_datetime(g.target_window_end))
    assert (pd.to_datetime(g.target_window_end) == local + H).all()
    save(
        g.loc[
            bad,
            [
                "time_local",
                "target_window_end",
                "end_utc",
                "end_local",
                "model_row",
                "common",
            ],
        ].reset_index(),
        "baseline/dst_checks.csv",
    )
    dump(
        dict(
            shared_shape=shape,
            retained=d.groupby("split").size().to_dict(),
            common=f.groupby("split").size().to_dict(),
            raw15=len(raw),
            filled15=len(filled),
            naive_end_mismatches=bad.sum(),
            utc_grid=True,
            target_checks=True,
            split_purge=True,
            station=1047,
        ),
        "baseline/data_checks.json",
    )
    return g, d, e, raw.loc[filled.index]


def split(d, s):
    assert s in ("val", "test")
    a = d.loc[d.split.isin(["train"] if s == "val" else ["train", "val"])]
    b = d.loc[d.split.eq(s)]
    assert a.end_utc.max() < b.index.min()
    return a, b
