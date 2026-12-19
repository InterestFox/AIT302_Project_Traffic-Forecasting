from pathlib import Path
import json
import numpy as np
import pandas as pd

from config import (OUT_DATA_DIR as DATA, REGRESSION as A, TIME_SERIES as B,
                    CLASSIFICATION as C, ENHANCEMENT as R, LOCAL_TZ as TZ)
from src.classification.data_preprocessing import FEATURES as CF
from src.regression.regression import CALENDAR as CAL, FULL

D = Path(__file__).resolve().parent
H = pd.Timedelta(minutes=15)
Y, Z = "target_flow_next15", "target_congested_next15"
EXTRA = [
    "off_x_" + x[4:] for x in CAL[:6]
] + "off_x_flow_t0 occ_t0_sq up_occ_t0_sq down_occ_t0_sq flow_x_occ".split()
BASE = ["B1", "B2", "M1", "M2", "AR", "ARIMA", "M3"]
STATES = ["Stable free", "Onset", "Recovery", "Persistent"]
SCENES = ["AM peak", "PM peak", "Off-peak", "Off-day"]


def save(table, name):
    p = R / name
    p.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(p, index=False)


def dump(data, name):
    p = R / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()),
        encoding="utf8",
    )


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def timed(p, key="time_utc"):
    x = pd.read_csv(p, float_precision="round_trip")
    x[key] = pd.to_datetime(x[key], utc=True)
    return x.set_index(key, verify_integrity=True).sort_index()


def same(x, y, atol=1e-7):
    np.testing.assert_allclose(x, y, rtol=0, atol=atol, equal_nan=False)
