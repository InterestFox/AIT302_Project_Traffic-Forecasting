"""AR and ARIMA estimation, filtering, and parameter export."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

SCALE = 1000.0  # numerical scaling only; all exports are vehicles / 15 min


def make_model(values, order, trend):
    return SARIMAX(np.asarray(values, float)/SCALE, order=tuple(order), trend=trend,
                   seasonal_order=(0, 0, 0, 0), enforce_stationarity=True,
                   enforce_invertibility=True, simple_differencing=False)


def fit_model(values, order, trend):
    model = make_model(values, order, trend)
    attempts = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = model.fit(disp=False, maxiter=300, cov_type='none')
        attempts.append(dict(method='lbfgs', maxiter=300, converged=bool(result.mle_retvals.get('converged'))))
        if not result.mle_retvals.get('converged', False):
            result = model.fit(start_params=result.params, disp=False, maxiter=800, cov_type='none')
            attempts.append(dict(method='lbfgs', maxiter=800, converged=bool(result.mle_retvals.get('converged'))))
    warning_text = sorted(set(str(w.message) for w in caught))
    if not result.mle_retvals.get('converged', False):
        raise RuntimeError(f'Optimizer did not converge: order={order}, trend={trend}; {warning_text}')
    if not np.isfinite(result.params).all() or not np.isfinite(result.llf):
        raise RuntimeError('Nonfinite fitted parameters or likelihood.')
    return result, dict(attempts=attempts, warnings=warning_text)


def forward_forecasts(result, history, times, origin_mask):
    """Predict y[k+1] from observations through k, keeping parameters fixed.

    The forward filter computes all one-step predictions in a single pass.
    The last origin receives a one-step forecast beyond the supplied history.
    """
    history = np.asarray(history, float)
    times = pd.DatetimeIndex(times)
    filtered = make_model(history, result.model.order, result.model.trend).filter(result.params, cov_type='none')
    pred = filtered.get_prediction(start=0, end=len(history))
    mean = np.asarray(pred.predicted_mean)[1:]*SCALE
    ci = np.asarray(pred.conf_int(alpha=.05))[1:]*SCALE
    assert len(mean) == len(history)
    out = pd.DataFrame({'origin_time_utc': times, 'forecast_time_utc': times+pd.Timedelta('15min'),
                        'raw_mean': mean, 'prediction': np.maximum(mean, 0),
                        'lower95': ci[:, 0], 'upper95': ci[:, 1]})
    return out.loc[np.asarray(origin_mask)].reset_index(drop=True), filtered


def parameter_record(result):
    roots = lambda x: float(np.min(np.abs(x))) if len(x) else None
    return dict(order=list(result.model.order), trend=result.model.trend, scale=SCALE,
                parameter_names=list(result.param_names), parameters=result.params.tolist(),
                n_grid=int(result.nobs), n_observed=int(np.isfinite(result.model.endog).sum()),
                AIC=float(result.aic), BIC=float(result.bic), loglikelihood=float(result.llf),
                min_AR_root_abs=roots(result.arroots), min_MA_root_abs=roots(result.maroots),
                converged=bool(result.mle_retvals.get('converged')))


def save_fit_summary(values, record, directory, name):
    """Calculate coefficient standard errors at the saved train+val estimates."""
    result = make_model(values, record['order'], record['trend']).filter(
        np.asarray(record['parameters']), cov_type='opg')
    np.testing.assert_array_equal(result.params, record['parameters'])
    (directory / f'model_summary_{name}.txt').write_text(
        result.summary().as_text() + '\n', encoding='utf-8')
    ci = np.asarray(result.conf_int())
    pd.DataFrame({'parameter': result.param_names, 'estimate': result.params,
                  'std_error_OPG': result.bse, 'z': result.zvalues,
                  'p_value': result.pvalues, 'lower95': ci[:, 0], 'upper95': ci[:, 1]}
                 ).to_csv(directory / f'coefficients_{name}.csv', index=False)
    return result
