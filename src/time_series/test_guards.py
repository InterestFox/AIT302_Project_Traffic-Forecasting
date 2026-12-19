"""Check duplicate keys, missing predictions, and UTC formatting."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .evaluation import evaluate, utc_keys


def run_guards(ce,pred):
    result={}
    baseline=evaluate(ce,pred,['AR','ARIMA'])
    assert set(baseline.n)=={745}
    first=utc_keys(ce).loc[lambda d:d.split.eq('test')&d.eval_common.eq(1),'origin_time_utc'].iloc[0]
    p=utc_keys(pred)
    probes={
        'duplicate_origin_rejected':pd.concat([p,p[p.origin_time_utc.eq(first)]]),
        'missing_prediction_rejected':p.loc[~p.origin_time_utc.eq(first)],
        'infinite_prediction_rejected':p.assign(AR=np.where(p.origin_time_utc.eq(first),np.inf,p.AR)),
        'nan_prediction_rejected':p.assign(AR=np.where(p.origin_time_utc.eq(first),np.nan,p.AR)),
    }
    for name,bad in probes.items():
        try:evaluate(ce,bad,['AR','ARIMA'])
        except ValueError:result[name]=True
        else:raise AssertionError(f'Failed guard: {name}')
    iso=p.copy();iso['origin_time_utc']=iso.origin_time_utc.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    np.testing.assert_allclose(evaluate(ce,iso,['AR','ARIMA'])[['MAE','RMSE']],baseline[['MAE','RMSE']],rtol=0,atol=0)
    result['equivalent_UTC_formats_match']=True
    result['exactly_745_test_rows']=True
    return result
