"""Match UTC forecast origins to Member A's evaluation dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd


def utc_keys(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    d['origin_time_utc'] = pd.to_datetime(d['origin_time_utc'], utc=True, errors='raise', format='mixed')
    if d.origin_time_utc.isna().any() or d.origin_time_utc.duplicated().any():
        raise ValueError('Forecast origins must be non-null and unique in UTC.')
    return d


def metrics(actual, predicted) -> dict:
    y, p = np.asarray(actual, float), np.asarray(predicted, float)
    if not len(y) or y.shape != p.shape or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError('Metrics require nonempty, aligned, finite actuals and predictions.')
    err = p-y
    keep = y >= 100
    ss = np.sum((y-y.mean())**2)
    return dict(n=len(y), MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt(np.mean(err**2))),
                MAPE_pct=float(100*np.mean(np.abs(err[keep])/y[keep])) if keep.any() else np.nan,
                MAPE_n=int(keep.sum()), R2=float(1-np.sum(err**2)/ss) if ss > 0 else np.nan,
                bias_pred_minus_actual=float(err.mean()))


def aligned_rows(ce: pd.DataFrame, predictions: pd.DataFrame, models: list[str],
                 split='test', subset='eval_common') -> pd.DataFrame:
    c, p = utc_keys(ce), utc_keys(predictions)
    if subset == 'all_observed':
        mask = c.actual_observed.eq(1) & c.target_same_split.eq(1)
    elif subset in ('eval_common', 'eval_common_unscaled'):
        mask = c[subset].eq(1)
    else:
        raise ValueError(f'Unknown evaluation subset: {subset}')
    c = c.loc[c.split.eq(split) & mask].copy()
    if c.empty:
        raise ValueError('No eligible evaluation rows.')
    d = c.merge(p[['origin_time_utc', *models]], on='origin_time_utc', how='left', validate='one_to_one')
    if len(d) != len(c):
        raise AssertionError('Evaluation population changed during merge.')
    for col in ['actual_flow_next15', *models]:
        if not np.isfinite(d[col].to_numpy(float)).all():
            raise ValueError(f'{col}: missing or nonfinite values on the fixed evaluation population.')
    return d


def evaluate(ce, predictions, models, split='test', subset='eval_common'):
    d = aligned_rows(ce, predictions, models, split, subset)
    return pd.DataFrame([dict(split=split, subset=subset, model=m,
                              **metrics(d.actual_flow_next15, d[m])) for m in models])
