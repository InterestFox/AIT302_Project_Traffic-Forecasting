"""Run after the pipeline: verify handoff alignment, metrics, and guard tests."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

from config import TIME_SERIES as OUT, OUT_DATA_DIR as DATA
from src.time_series.evaluation import evaluate, utc_keys
from src.time_series.test_guards import run_guards

ce=pd.read_csv(DATA/'common_evaluation_dataset.csv')
p=pd.read_csv(OUT/'predictions_val_test.csv')
interface=pd.read_csv(OUT/'predictions_test_common745.csv')
assert list(interface.columns)==['origin_time_utc','AR','ARIMA']
assert len(interface)==745
expected=utc_keys(ce).loc[lambda d:d.split.eq('test')&d.eval_common.eq(1),'origin_time_utc']
assert set(utc_keys(interface).origin_time_utc)==set(expected)
assert np.isfinite(interface[['AR','ARIMA']]).all().all()
assert (interface[['AR','ARIMA']]>=0).all().all()
run_guards(ce,p)
stored=pd.read_csv(OUT/'metrics.csv')
for split in ['val','test']:
    for subset in ['eval_common','eval_common_unscaled','all_observed']:
        actual=evaluate(ce,p,['AR','ARIMA'],split,subset).sort_values('model')
        target=stored[stored.split.eq(split)&stored.subset.eq(subset)].sort_values('model')
        np.testing.assert_allclose(actual[['MAE','RMSE','n']],target[['MAE','RMSE','n']],rtol=1e-8,atol=1e-7)
checks=json.loads((OUT/'verification.json').read_text())
for model in ['AR','ARIMA']:assert checks[model]['passed']
assert all(checks['evaluation_guards'].values())
selection=json.loads((OUT/'selected_models.json').read_text())
for name,digest in selection['data_sha256'].items():
    assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
chosen=selection['models']
assert chosen['AR']['order'][1:]==[0,0]
assert chosen['ARIMA']['order'][2]>=1
final=json.loads((OUT/'final_model_parameters.json').read_text())
for model in ['AR','ARIMA']:
    assert final[model]['converged']
    assert final[model]['fit_split']=='train+val'
    assert final[model]['test_parameters_frozen']
print('PASS: exact 745-key handoff, exported-metric reproduction, causal forecast checks, evaluation guards.')
