"""Reproduce Member B's coding deliverables. Run from any working directory.

python -m src.time_series.run_b --stage all
python -m src.time_series.run_b --stage select  # training/validation only
python -m src.time_series.run_b --stage final   # uses previously frozen specification
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

from .evaluation import aligned_rows, evaluate, metrics, utc_keys
from .models import SCALE, fit_model, forward_forecasts, make_model, parameter_record, save_fit_summary

from config import OUT_DATA_DIR as DATA, REGRESSION, PROCESSED, output_dirs
OUT, FIG = output_dirs("time_series")
AR_ORDERS = [1, 2, 3, 4, 6, 8, 12, 16, 24]
ARIMA_P = [0, 1, 2, 3, 4, 6, 8]
SELECTION_RULE = 'Lowest validation RMSE on eval_common; then MAE, parameter count, candidate ID. No test scores used.'


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    raw = pd.read_csv(DATA/'station1047_flow_15min.csv')
    filled = pd.read_csv(DATA/'station1047_flow_15min_gapfilled.csv')
    ce = utc_keys(pd.read_csv(DATA/'common_evaluation_dataset.csv'))
    for d in (raw, filled):
        d['time_utc'] = pd.to_datetime(d.time_utc, utc=True)
        if d.time_utc.duplicated().any() or not d.time_utc.is_monotonic_increasing:
            raise ValueError('Nonunique or unsorted input series.')
        if not d.time_utc.diff().dropna().eq(pd.Timedelta('15min')).all():
            raise ValueError('Input must preserve a continuous 15-minute grid, including NaNs.')
    # Fixed exported effective extent. Discard only the empty archival tail.
    raw = raw[raw.time_utc.between(filled.time_utc.min(), filled.time_utc.max())].reset_index(drop=True)
    if not raw.time_utc.equals(filled.time_utc):
        raise ValueError('Raw and gap-filled grids differ.')
    if filled.flow_15min.isna().any():
        raise ValueError('Gap-filled diagnostic input still has missing flow.')
    observed = filled.fill_flag.eq(0)
    np.testing.assert_allclose(raw.loc[observed, 'flow_15min'], filled.loc[observed, 'flow_15min'])
    # Check the agreed validation and test sample counts.
    assert int((ce.split.eq('test') & ce.eval_common.eq(1)).sum()) == 745
    assert int((ce.split.eq('val') & ce.eval_common.eq(1)).sum()) == 715
    shifted = raw.set_index('time_utc').flow_15min.shift(-1)
    z = ce[ce.eval_common.eq(1)].copy()
    np.testing.assert_allclose(z.actual_flow_next15, shifted.reindex(z.origin_time_utc), atol=1e-8)
    return raw, filled, ce


def diagnostics(raw, filled):
    from .plots import diagnostic_figures
    y = filled.loc[filled.split.eq('train'), 'flow_15min'].reset_index(drop=True)
    rows = []
    for name, x in [('level', y), ('difference_1', y.diff().dropna()),
                    ('difference_96', y.diff(96).dropna())]:
        for regression in ('c', 'ct'):
            stat, p, lags, nobs, critical, ic = adfuller(x, regression=regression, autolag='AIC', result_object=False)
            rows.append(dict(series=name, test='ADF', regression=regression, statistic=stat,
                             p_value=p, p_value_bound='numerical_underflow' if p == 0 else 'exact', lags=lags, n=nobs,
                             critical_5pct=critical['5%'], reject_null_5pct=bool(p<.05),
                             null='unit root', input='train gapfilled only'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            stat, p, lags, critical = kpss(x, regression='c', nlags='auto')
        bound = 'exact'
        if any('smaller' in str(w.message) for w in caught): bound = 'less_than_or_equal'
        if any('greater' in str(w.message) for w in caught): bound = 'greater_than_or_equal'
        rows.append(dict(series=name, test='KPSS', regression='c', statistic=stat, p_value=p,
                         p_value_bound=bound, lags=lags, n=len(x), critical_5pct=critical['5%'],
                         reject_null_5pct=bool(p<.05), null='level stationarity', input='train gapfilled only'))
    pd.DataFrame(rows).to_csv(OUT/'stationarity_tests_train.csv', index=False, float_format='%.12g')
    diagnostic_figures(raw, filled, pd.DataFrame(rows), FIG)


def select_models(raw, ce):
    # No test flow value is passed to a fitting or scoring routine in this phase.
    tr = raw[raw.split.eq('train')]
    tv = raw[raw.split.isin(['train', 'val'])]
    candidates = [('AR', (p, 0, 0), 'c') for p in AR_ORDERS]
    candidates += [('ARIMA', (p, d, q), 'c' if d == 0 else 'n')
                   for d in (0, 1) for p in ARIMA_P for q in (1, 2)]
    write_json(OUT/'search_design.json', dict(selection_rule=SELECTION_RULE, input='raw unfilled flow',
               AR_orders=AR_ORDERS, ARIMA_p=ARIMA_P, ARIMA_d=[0,1], ARIMA_q=[1,2],
               d0_trend='constant intercept', d1_trend='none (no drift)',
               exclude_ARIMA_q0='Keep AR and ARIMA candidate families distinct.',
               test_used_for_selection=False, scale=SCALE))
    records, params = [], {}
    for family, order, trend in candidates:
        key = f'{family}_{order[0]}_{order[1]}_{order[2]}_{trend}'
        t0 = time.monotonic()
        row = dict(candidate=key, family=family, p=order[0], d=order[1], q=order[2], trend=trend)
        try:
            fit, log = fit_model(tr.flow_15min, order, trend)
            pred, _ = forward_forecasts(fit, tv.flow_15min, tv.time_utc, tv.split.eq('val'))
            score = evaluate(ce, pred.rename(columns={'prediction':family}), [family], 'val').iloc[0]
            row.update(status='ok', validation_RMSE=float(score.RMSE), validation_MAE=float(score.MAE),
                       validation_n=int(score.n), n_parameters=len(fit.params), AIC_train=float(fit.aic),
                       BIC_train=float(fit.bic), warnings=' | '.join(log['warnings']))
            params[key] = dict(**parameter_record(fit), fit_log=log)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        row['seconds'] = round(time.monotonic()-t0, 3)
        records.append(row)
        pd.DataFrame(records).to_csv(OUT/'parameter_search_validation.csv', index=False)
        print(f"{key}: {row.get('validation_RMSE', row.get('error'))} ({row['seconds']} s)", flush=True)
    table = pd.DataFrame(records)
    chosen = {}
    for family in ['AR','ARIMA']:
        good = table[table.family.eq(family)&table.status.eq('ok')]
        if good.empty:
            raise RuntimeError(f'No converged {family} candidate; inspect parameter_search_validation.csv')
        best = good.sort_values(['validation_RMSE','validation_MAE','n_parameters','candidate']).iloc[0]
        chosen[family] = dict(candidate=best.candidate, order=[int(best.p),int(best.d),int(best.q)],
                              trend=best.trend, validation_RMSE=float(best.validation_RMSE),
                              validation_MAE=float(best.validation_MAE), validation_n=int(best.validation_n),
                              train_fit=params[best.candidate])
    write_json(OUT/'selected_models.json', dict(selection_rule=SELECTION_RULE, models=chosen,
               data_sha256={p.name:sha256(p) for p in PROCESSED}))
    return chosen


def forecast_family(raw, spec):
    tr = raw[raw.split.eq('train')]
    tv = raw[raw.split.isin(['train','val'])]
    train_fit, train_log = fit_model(tr.flow_15min, spec['order'], spec['trend'])
    val, _ = forward_forecasts(train_fit, tv.flow_15min, tv.time_utc, tv.split.eq('val'))
    final_fit, final_log = fit_model(tv.flow_15min, spec['order'], spec['trend'])
    test, filtered = forward_forecasts(final_fit, raw.flow_15min, raw.time_utc, raw.split.eq('test'))
    return pd.concat([val.assign(split='val'), test.assign(split='test')], ignore_index=True), final_fit, filtered, dict(train=train_log, final=final_log)


def validate_forward_algorithm(raw, spec, fitted, batch):
    """Compare batch predictions with sequential and prefix-only filtering."""
    tv = raw[raw.split.isin(['train','val'])]
    test = raw[raw.split.eq('test')]
    # Sequential updates for the first 12 test origins.
    state = make_model(tv.flow_15min, spec['order'], spec['trend']).filter(fitted.params, cov_type='none')
    expected = batch.set_index('origin_time_utc')
    differences = []
    for row in test.iloc[:12].itertuples():
        state = state.extend([row.flow_15min/SCALE])
        forecast = max(float(np.asarray(state.forecast(1))[0])*SCALE, 0)
        differences.append(abs(forecast-expected.loc[row.time_utc, 'prediction']))
    # Prefix filter at first missing test observation and a mid-test origin.
    missing = test.index[test.flow_15min.isna()]
    probes = sorted(set([int(test.index[len(test)//2]), int(missing[0]) if len(missing) else int(test.index[0])]))
    for k in probes:
        prefix = raw.iloc[:k+1]
        state = make_model(prefix.flow_15min,spec['order'],spec['trend']).filter(fitted.params,cov_type='none')
        forecast = max(float(np.asarray(state.forecast(1))[0])*SCALE,0)
        differences.append(abs(forecast-expected.loc[prefix.time_utc.iloc[-1],'prediction']))
    maximum=float(max(differences))
    if maximum>1e-6:
        raise AssertionError(f'Batch forecasts differ from causal prefix updates: {maximum}')
    return dict(passed=True, comparisons=len(differences), max_absolute_difference=maximum,
                includes_missing_origin=bool(len(missing)), tolerance=1e-6)


def replay_family(raw, spec, record):
    """Filter the live traffic series with the original training and train+val fits."""
    tv = raw[raw.split.isin(['train', 'val'])]
    train = spec['train_fit']
    def restore(params, history):
        assert len(history) == params['n_grid']
        assert params['scale'] == SCALE and params['order'] == spec['order']
        model = make_model(history.flow_15min, params['order'], params['trend'])
        return model.filter(params['parameters'], cov_type='none')
    first = restore(train, raw[raw.split.eq('train')])
    final = restore(record, tv)
    val, _ = forward_forecasts(first, tv.flow_15min, tv.time_utc, tv.split.eq('val'))
    test, filtered = forward_forecasts(final, raw.flow_15min, raw.time_utc, raw.split.eq('test'))
    return pd.concat([val.assign(split='val'), test.assign(split='test')], ignore_index=True), final, filtered


def finish(raw, filled, ce, chosen, replay=None):
    from .plots import result_figures
    forecasts, fitted, filtered, allparams = {}, {}, {}, {}
    verification = {}
    for family,spec in chosen.items():
        if replay is None:
            print(f"Fitting and forecasting {family}{tuple(spec['order'])}", flush=True)
            pred, fit, forward, log = forecast_family(raw, spec)
            allparams[family] = dict(**parameter_record(fit), fit_log=log, fit_split='train+val',
                                    test_parameters_frozen=True, missing_policy='Kalman prediction-only update at NaNs')
        else:
            print(f"Replaying {family} with archived coefficients", flush=True)
            pred, fit, forward = replay_family(raw, spec, replay[family])
            allparams[family] = replay[family]
        forecasts[family], fitted[family], filtered[family] = pred, fit, forward
        test=pred[pred.split.eq('test')]
        verification[family]=validate_forward_algorithm(raw,spec,fit,test)
    detail=forecasts['AR'].rename(columns={x:'AR_'+x for x in ['prediction','raw_mean','lower95','upper95']})
    detail=detail.merge(forecasts['ARIMA'].drop(columns='split').rename(
        columns={x:'ARIMA_'+x for x in ['prediction','raw_mean','lower95','upper95']}),
        on=['origin_time_utc','forecast_time_utc'],validate='one_to_one')
    detail=detail.merge(ce[['origin_time_utc','actual_flow_next15','eval_common','eval_common_unscaled',
                           'actual_observed','target_same_split','target_n_scaled']],on='origin_time_utc',validate='one_to_one')
    quality=raw[['time_utc','flow_15min']].merge(filled[['time_utc','fill_flag']],on='time_utc',validate='one_to_one')
    quality=quality.rename(columns={'time_utc':'origin_time_utc','flow_15min':'origin_flow_15min','fill_flag':'origin_fill_flag_reference'})
    detail=detail.merge(quality,on='origin_time_utc',validate='one_to_one')
    pred=detail[['origin_time_utc','AR_prediction','ARIMA_prediction']].rename(columns={'AR_prediction':'AR','ARIMA_prediction':'ARIMA'})
    models=['AR','ARIMA']
    tabs=[evaluate(ce,pred,models,split,subset) for split in ['val','test']
          for subset in ['eval_common','eval_common_unscaled','all_observed']]
    tab=pd.concat(tabs,ignore_index=True)
    tab.to_csv(OUT/'metrics.csv',index=False)
    for split in ['val','test']:
        p=pred[detail.split.eq(split)].copy()
        export_csv(p,OUT/f'predictions_{split}.csv')
    export_csv(pred,OUT/'predictions_val_test.csv')
    export_csv(detail,OUT/'forecast_details.csv')
    # D receives exactly the 745 keys, while general files retain all origins.
    common=aligned_rows(ce,pred,models,'test')
    export_csv(common[['origin_time_utc','AR','ARIMA']],OUT/'predictions_test_common745.csv')
    write_json(OUT/'final_model_parameters.json',allparams)
    tv = raw[raw.split.isin(['train', 'val'])]
    for family, record in allparams.items():
        save_fit_summary(tv.flow_15min, record, OUT, family)
    # Baseline/MLR comparison uses the exact same common keys and actuals.
    mlr=pd.read_csv(REGRESSION/'common_eval_predictions_mlr.csv')
    combined=utc_keys(pred).merge(utc_keys(mlr),on='origin_time_utc',how='left',validate='one_to_one')
    cols=['AR','ARIMA','M1 MLR (calendar)','M2 MLR (full)']
    comparison=[]
    for split in ['val','test']:
        for subset in ['eval_common','eval_common_unscaled']:
            d=aligned_rows(ce,combined,cols,split,subset)
            for name,col in [('B1 Historical median','pred_historical_average'),('B2 Persistence','pred_persistence')]:
                comparison.append(dict(split=split,subset=subset,model=name,**metrics(d.actual_flow_next15,d[col])))
            comparison.extend(evaluate(ce,combined,cols,split,subset).to_dict('records'))
    comparison=pd.DataFrame(comparison)
    comparison.to_csv(OUT/'comparison_with_A.csv',index=False)
    # Use a contiguous observed segment for the Ljung-Box lag calculations.
    residuals=[];lbrows=[]
    for family,fw in filtered.items():
        innovations=np.asarray(fw.filter_results.standardized_forecasts_error[0])
        residual=np.asarray(fw.resid)*SCALE
        observed=raw.flow_15min.notna().to_numpy()
        rr=pd.DataFrame({'time_utc':raw.time_utc,'split':raw.split,'observed':observed,
                         'residual':np.where(observed,residual,np.nan),
                         'standardized_innovation':np.where(observed,innovations,np.nan),'model':family})
        export_csv(rr,OUT/f'innovations_{family}.csv',timecols=['time_utc'])
        for split in ['train','test']:
            x=rr.loc[rr.split.eq(split),'standardized_innovation'].copy()
            if split=='train': x.iloc[:max(100,spec_burn(chosen[family]))]=np.nan
            groups=x.isna().cumsum(); lengths=x.notna().groupby(groups).sum()
            best=lengths.idxmax();run=x[(groups==best)&x.notna()]
            lags=[k for k in [1,4,12,24,96] if k<len(run)//2]
            lb=acorr_ljungbox(run,lags=lags,return_df=True)
            for lag,row in lb.iterrows():
                lbrows.append(dict(model=family,split=split,lag=lag,n_contiguous=len(run),
                                   LB_stat=row.lb_stat,p_value=row.lb_pvalue,
                                   note='Descriptive test on longest contiguous observed segment; model_df=0.'))
        residuals.append(rr)
    pd.DataFrame(lbrows).to_csv(OUT/'residual_ljung_box.csv',index=False)
    intervals=[];segments=[]
    dt=detail[detail.split.eq('test')&detail.eval_common.eq(1)].copy()
    dt=dt.merge(ce[['origin_time_utc','hour','is_offday']],on='origin_time_utc',validate='one_to_one')
    for family in models:
        y=dt.actual_flow_next15
        intervals.append(dict(model=family,n=len(dt),nominal_coverage=.95,
            empirical_coverage=float(((y>=dt[family+'_lower95'])&(y<=dt[family+'_upper95'])).mean()),
            mean_width=float((dt[family+'_upper95']-dt[family+'_lower95']).mean()),
            note='Unbounded Gaussian model intervals; no calibration on test.'))
        masks={'all':np.ones(len(dt),bool),'weekday_AM_06_09':dt.is_offday.eq(0)&dt.hour.between(6,8),
               'weekday_PM_15_19':dt.is_offday.eq(0)&dt.hour.between(15,18),
               'weekend_holiday':dt.is_offday.eq(1),'target_without_scaling':dt.target_n_scaled.eq(0)}
        for name,mask in masks.items():
            if np.asarray(mask).any():segments.append(dict(model=family,segment=name,**metrics(y[mask],dt.loc[mask,family+'_prediction'])))
    pd.DataFrame(intervals).to_csv(OUT/'interval_coverage_test.csv',index=False)
    pd.DataFrame(segments).to_csv(OUT/'segment_metrics_test_common.csv',index=False)
    # Same chosen orders, alternative causal validation/test fills; never select
    # a new order using this test sensitivity result.
    sens=[]
    for family, spec in (chosen.items() if replay is None else []):
        print(f'Missing-policy sensitivity: {family} (same frozen order)', flush=True)
        tv=filled[filled.split.isin(['train','val'])]
        fit,log=fit_model(tv.flow_15min,spec['order'],spec['trend'])
        pf,_=forward_forecasts(fit,filled.flow_15min,filled.time_utc,filled.split.eq('test'))
        pf=pf.rename(columns={'prediction':family})
        for subset in ['eval_common','eval_common_unscaled']:
            q=evaluate(ce,pf,[family],'test',subset)
            q['input']='A_gapfilled_same_selected_order'
            sens.extend(q.to_dict('records'))
    if replay is None:
        raw_scores = tab[tab.split.eq('test') & tab.subset.ne('all_observed')]
        sensitivity = pd.concat([raw_scores.assign(input='raw_missing_state_space'),
                                 pd.DataFrame(sens)], ignore_index=True)
        sensitivity.to_csv(OUT/'missing_policy_sensitivity.csv',index=False)
    else:
        (OUT/'missing_policy_sensitivity.csv').unlink(missing_ok=True)
    # Check evaluation behavior for duplicate, missing, and nonfinite predictions.
    from .test_guards import run_guards
    verification['evaluation_guards']=run_guards(ce,pred)
    write_json(OUT/'verification.json',verification)
    result_figures(raw,filled,detail,comparison,pd.concat(residuals),FIG)
    print('\nTEST / COMMON 745:\n'+comparison.query("split=='test' and subset=='eval_common'").to_string(index=False),flush=True)


def spec_burn(spec):
    return max(spec['order'])+spec['order'][1]


def export_csv(d,path,timecols=('origin_time_utc','forecast_time_utc')):
    d=d.copy()
    for col in timecols:
        if col in d:d[col]=pd.to_datetime(d[col],utc=True).dt.strftime('%Y-%m-%d %H:%M:%S+00:00')
    d.to_csv(path,index=False,float_format='%.10g')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','select','final','replay'],default='all')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    raw,filled,ce=load_data()
    if args.stage == 'replay':
        reference = Path(__file__).parent / "reference"
        frozen = json.loads((reference / 'selected_models.json').read_text())
        # Replay requires the original study data. Ignore Windows line endings when comparing files.
        for path in PROCESSED:
            if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != frozen['data_sha256'][path.name]:
                raise ValueError("Processed inputs changed. Use python main.py without --replay.")
        diagnostics(raw, filled)
        frozen['data_sha256'] = {p.name: sha256(p) for p in PROCESSED}
        write_json(OUT/'selected_models.json', frozen)
        for name in ['parameter_search_validation.csv', 'search_design.json']:
            (OUT/name).write_bytes((reference/name).read_bytes())
        finish(raw, filled, ce, frozen['models'], json.loads((reference/'final_model_parameters.json').read_text()))
    elif args.stage in ('all','select'):
        diagnostics(raw,filled)
        chosen=select_models(raw,ce)
    else:
        frozen=json.loads((OUT/'selected_models.json').read_text())
        for name,digest in frozen['data_sha256'].items():
            if sha256(DATA/name)!=digest:raise ValueError(f'Data changed after selection: {name}')
        chosen=frozen['models']
    if args.stage in ('all','final'):finish(raw,filled,ce,chosen)
    write_json(OUT/'environment.json',dict(stage=args.stage, python=platform.python_version(),platform=platform.platform(),
               packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','statsmodels','matplotlib']}))


if __name__=='__main__':main()
