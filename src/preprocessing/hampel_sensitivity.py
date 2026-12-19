"""Sensitivity analysis of the TRAILING Hampel filter - TRAIN + VALIDATION ONLY.

For every (window, threshold) in config.HAMPEL_GRID_* the pipeline is rebuilt with
that filter, and we record
  * how many 5-min volumes are flagged in train+val (per station),
  * how many of the target-station flags fall in the 04:00-07:59 ramp-up
    (a proxy for genuine increases being flagged),
  * how many model rows remain in train / val,
  * validation MAE / RMSE of M2 (fitted on that version's training rows),
    evaluated on the SAME validation rows for every configuration (rows usable
    under all configurations), so the scores are comparable.
Selection rule (fixed before looking at results): lowest validation MAE among the
trailing configurations; if several are within 0.25 veh, the one flagging the
fewest values. The test split is never touched (flags on test are not even counted).
Two references are reported but not selectable: "none" (no spike filter) and
"centred_train" (v2: centred window, train only).

Run:  python -m src.preprocessing.hampel_sensitivity
"""
import contextlib
import io

import numpy as np
import pandas as pd

import config as cfg
RESULT_DIR, FIG_DIR = cfg.output_dirs("preprocessing")
from . import preprocess as P
from src.plot_style import C, apply_style, save, plt
from src.regression.regression import FULL, OLSModel, metrics, TARGET


def build_base():
    with contextlib.redirect_stdout(io.StringIO()):
        det, sta = P.load_metadata()
        raw = P.load_raw_loop(set(det.detectorid))
        clean, _ = P.clean_20s(raw)
        grid = P.make_grid()
        base = P.add_calendar(P.to_wide(P.aggregate_5min(clean, det), grid))
        wx = P.load_weather(grid)
        inc, _ = P.load_incidents(grid)
    return base, wx, inc


def run(base, wx, inc, mode, points=None, nsigma=None):
    df, _ = P.clean_and_mark_missing(base, mode, points, nsigma)
    df = P.build_features(df.join(wx).join(inc))
    df["model_row"] = (df[P.FEATURES].notna().all(axis=1)
                       & df.target_valid.eq(1) & df.split.ne("unused")).astype(int)
    return df


def main():
    apply_style()
    base, wx, inc = build_base()
    tv = base.split.isin(["train", "val"])
    hour = base.time_local.dt.hour
    configs = [("none", None, None), ("centred_train", None, None)]
    configs += [("trailing", p, k) for p in cfg.HAMPEL_GRID_POINTS for k in cfg.HAMPEL_GRID_NSIGMA]

    versions, rows = {}, []
    for mode, p, k in configs:
        name = mode if mode != "trailing" else f"trailing w={p} ({5 * p} min), k={k:g}"
        df = run(base, wx, inc, mode, p, k)
        versions[name] = df
        r = {"config": name, "mode": mode, "points": p, "nsigma": k}
        for st in ("tgt", "up", "down"):
            r[f"{st}_flags_trainval"] = int((df[f"{st}_vol_flag"].eq(2) & tv).sum())
        tf = df.tgt_vol_flag.eq(2) & tv
        r["tgt_flags_0400_0759"] = int((tf & hour.between(4, 7)).sum())
        r["train_rows"] = int(((df.split == "train") & df.model_row.eq(1)).sum())
        r["val_rows"] = int(((df.split == "val") & df.model_row.eq(1)).sum())
        rows.append(r)

    # common validation rows: usable under every configuration
    common = None
    for df in versions.values():
        m = (df.split == "val") & df.model_row.eq(1)
        common = m if common is None else common & m
    for r in rows:
        df = versions[r["config"]]
        tr = df[(df.split == "train") & df.model_row.eq(1)]
        va = df[common]
        res = metrics(va[TARGET], OLSModel(FULL).fit(tr).predict(va))
        r.update({"val_common_rows": int(common.sum()),
                  "val_MAE_M2": round(res["MAE"], 3), "val_RMSE_M2": round(res["RMSE"], 3)})
    tab = pd.DataFrame(rows)

    trail = tab[tab["mode"] == "trailing"].copy()
    best_mae = trail.val_MAE_M2.min()
    cand = trail[trail.val_MAE_M2 <= best_mae + 0.25]
    cand = cand.assign(total_flags=cand[["tgt_flags_trainval", "up_flags_trainval",
                                         "down_flags_trainval"]].sum(axis=1))
    chosen = cand.sort_values(["total_flags", "val_MAE_M2"]).iloc[0]
    tab["selected"] = (tab.config == chosen.config).astype(int)
    tab.to_csv(RESULT_DIR / "hampel_sensitivity_trainval.csv", index=False)
    print(tab.drop(columns=["mode"]).to_string(index=False))
    print(f"\nSelected (train/val only): window = {int(chosen.points)} points, "
          f"nsigma = {chosen.nsigma:g}")
    if (int(chosen.points) != cfg.HAMPEL_TRAIL_POINTS
            or float(chosen.nsigma) != cfg.HAMPEL_NSIGMA):
        print("NOTE: config.HAMPEL_TRAIL_POINTS / HAMPEL_NSIGMA differ from the "
              "selection - update config.py and rerun preprocess.py")

    # figure: flags vs validation MAE
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    t = tab[tab["mode"] == "trailing"]
    for i, p in enumerate(cfg.HAMPEL_GRID_POINTS):
        s = t[t.points == p]
        col = [C["blue"], C["orange"], C["aqua"]][i]
        ax[0].plot(s.nsigma, s.tgt_flags_trainval, "o-", color=col, label=f"{5 * p} min window")
        ax[1].plot(s.nsigma, s.val_MAE_M2, "o-", color=col, label=f"{5 * p} min window")
    for name, ls in (("none", ":"), ("centred_train", "--")):
        rr = tab[tab.config == name].iloc[0]
        ax[0].axhline(rr.tgt_flags_trainval, color=C["ink2"], ls=ls, lw=1, label=name)
        ax[1].axhline(rr.val_MAE_M2, color=C["ink2"], ls=ls, lw=1, label=name)
    ax[0].set(xlabel="threshold k (robust z)", ylabel="flags at station 1047 (train+val)",
              title="Values flagged")
    ax[1].set(xlabel="threshold k (robust z)", ylabel="validation MAE of M2 (veh/15 min)",
              title=f"Validation MAE on {int(common.sum())} common rows")
    ax[0].legend(fontsize=8)
    fig.suptitle("Trailing Hampel sensitivity (train + validation only)", fontsize=12)
    fig.tight_layout()
    save(fig, FIG_DIR / "pre_09_hampel_sensitivity.png")
    return tab


if __name__ == "__main__":
    main()
