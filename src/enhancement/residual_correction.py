"""A residual indexed by its forecast origin is available only at origin + H."""

import numpy as np
import pandas as pd
from .config import H, Y, save, dump
from .baseline_integration import regression
from .data_loading import split
from .evaluation import record


def diagnostics(err, minutes, label):
    r = err.reindex(
        pd.date_range(err.index.min(), err.index.max(), freq=f"{minutes}min")
    )
    rows = []
    for k in range(1, 13):
        z = pd.concat([r.shift(i) for i in range(k + 1)], axis=1).dropna().to_numpy()
        pair = pd.concat([r, r.shift(k)], axis=1).dropna()
        # Partial correlation of endpoints after removing intermediate lags.
        x = np.column_stack([np.ones(len(z)), z[:, 1:-1]])
        y = z[:, [0, -1]]
        u = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        rows.append(
            dict(
                series=label,
                minutes=minutes,
                lag=k,
                missing=r.isna().sum(),
                pairs=len(pair),
                runs=len(z),
                ACF=pair.corr().iloc[0, 1],
                PACF=np.corrcoef(u.T)[0, 1],
            )
        )
    return pd.DataFrame(rows)


def historical(d, s):
    tr = d[d.split == "train"]
    start = tr.index.min() + pd.Timedelta(days=7)
    blocks = []
    while start <= tr.index.max():
        # Fit each weekly forecast using only targets observed by the start of that week.
        a = tr.loc[tr.end_utc <= start]
        stop = start + pd.Timedelta(days=7)
        b = tr[(tr.index >= start) & (tr.index < stop)]
        if len(b):
            blocks.append(
                pd.DataFrame(
                    dict(
                        residual=b[Y] - regression(a, b)[0],
                        fit_through=a.end_utc.max(),
                        available=b.end_utc,
                    )
                )
            )
        start = stop
    train = pd.concat(blocks)
    assert (train.fit_through <= train.index).all()
    r = train.residual
    if s == "val":
        save(train.reset_index(), "M4/expanding_errors.csv")
        save(
            pd.concat(
                [
                    diagnostics(r, 5, "OOF M2"),
                    diagnostics(r[r.index.minute % 15 == 0], 15, "OOF M2"),
                ]
            ),
            "M4/training_dependence.csv",
        )
    if s == "test":
        v = d[(d.split == "val") & d.common]
        r = pd.concat([r, v[Y] - regression(tr, v)[0].round(2)])
    return r[r.index.minute % 15 == 0]


def lag_frame(errors, origins, p):
    # Reindex explicitly by UTC timestamps. Missing rows never compress the series.
    return pd.DataFrame(
        {
            f"lag{i}": errors.reindex(origins - i * H).to_numpy()
            for i in range(1, p + 1)
        },
        index=origins,
    )


def run(d, bases, s, selected=None):
    _, b = split(d, s)
    v = b[b.common]
    hist = historical(d, s)
    assert hist.index.max() + H <= v.index.min()
    err = v[Y] - bases.M2
    past = pd.concat([hist, err], verify_integrity=True)
    values, rows = {}, []
    for p in [selected] if selected else [1, 2, 3]:
        z = lag_frame(hist, hist.index, p).assign(y=hist).dropna()
        x = np.column_stack([np.ones(len(z)), z.iloc[:, :p]])
        beta = np.linalg.lstsq(x, z.y, rcond=None)[0]
        lags = lag_frame(past, v.index, p)
        valid = lags.notna().all(axis=1)
        correction = (lags @ beta[1:] + beta[0]).where(valid, 0)
        name = f"M4-AR{p}"
        values[name] = (bases.M2 + correction).clip(lower=0)
        lags["fallback"] = ~valid
        lags["correction"] = correction
        lags["last_available"] = lags.index.where(lags.lag1.notna())
        save(lags.reset_index(), f"M4/{s}_lags_{p}.csv")
        rows.append(
            dict(
                order=p,
                n=len(z),
                fallback=(~valid).sum(),
                intercept=beta[0],
                **{f"phi{i}": b for i, b in enumerate(beta[1:], 1)},
            )
        )
    save(pd.DataFrame(rows), f"M4/{s}_estimates.csv")
    t = record(v, values, "flow", "M4", s)
    order = int(t.sort_values(["RMSE", "MAE", "model"]).model.iloc[0][-1])
    if s == "val":
        dump(dict(order=order), "M4/selected.json")
    save(
        pd.concat(
            [
                diagnostics(err, 15, "M2"),
                diagnostics(v[Y] - values[f"M4-AR{order}"], 15, "M4"),
            ]
        ),
        f"M4/{s}_dependence.csv",
    )
    return values, order
