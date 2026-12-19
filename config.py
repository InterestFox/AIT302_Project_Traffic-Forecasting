"""
Central configuration for the Station 1047 project.

All paths, station choices, thresholds and split dates live here so that the
preprocessing and regression scripts stay free of "magic numbers" and every
team member uses exactly the same settings.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# Project folder = directory containing main.py. Every path below is RELATIVE to it, so the
# project runs on any computer as long as the folder structure is kept.
PROJECT_DIR = Path(__file__).resolve().parent

# Raw PORTAL files (copied from FreewayData/ and IncidentWeatherData/)
RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_LOOP_FILE = RAW_DIR / "freeway_loopdata.csv"          # 20-second records
DETECTOR_FILE = RAW_DIR / "freeway_detectors.csv"
STATION_FILE = RAW_DIR / "freeway_stations.csv"
HIGHWAY_FILE = RAW_DIR / "highways.csv"
WEATHER_FILE = RAW_DIR / "pdx_weather.csv"
INCIDENT_FILE = RAW_DIR / "incidents.csv"

# Output folders
RESULTS = PROJECT_DIR / "results"
OUT_DATA_DIR = PROJECT_DIR / "data" / "processed"
SHARED_5MIN_FILE = OUT_DATA_DIR / "shared_dataset_5min.csv"
FLOW_15MIN_FILE = OUT_DATA_DIR / "station1047_flow_15min.csv"
GAPFILLED_15MIN_FILE = OUT_DATA_DIR / "station1047_flow_15min_gapfilled.csv"
COMMON_EVAL_FILE = OUT_DATA_DIR / "common_evaluation_dataset.csv"
PROCESSED = (SHARED_5MIN_FILE, FLOW_15MIN_FILE, GAPFILLED_15MIN_FILE, COMMON_EVAL_FILE)
RAW = (RAW_LOOP_FILE, DETECTOR_FILE, STATION_FILE, HIGHWAY_FILE, WEATHER_FILE, INCIDENT_FILE)
REGRESSION = RESULTS / "regression"
CLASSIFICATION = RESULTS / "classification"
TIME_SERIES = RESULTS / "time_series"
ENHANCEMENT = RESULTS / "enhancement"
EVALUATION = RESULTS / "evaluation"


def output_dirs(name):
    folder = RESULTS / name
    pictures = folder / "figures"
    pictures.mkdir(parents=True, exist_ok=True)
    return folder, pictures


# --------------------------------------------------------------------------
# Study design
# --------------------------------------------------------------------------
LOCAL_TZ = "America/Los_Angeles"            # Portland, Oregon (PDT -> PST on 2011-11-06)
STUDY_START_LOCAL = "2011-09-15 00:00"      # first full day in the archive
STUDY_END_LOCAL = "2011-11-16 00:00"        # exclusive

TARGET_STATION = 1047        # I-205 NB at Foster Rd (mainline, 3 lanes, MP 18.10)
UPSTREAM_STATION = 1046      # I-205 NB at Johnson Creek (MP 16.20)
DOWNSTREAM_STATION = 1117    # I-205 NB Powell to I-205 (MP 19.40)
STATIONS = [UPSTREAM_STATION, TARGET_STATION, DOWNSTREAM_STATION]
STATION_ROLE = {UPSTREAM_STATION: "up", TARGET_STATION: "tgt", DOWNSTREAM_STATION: "down"}

WEATHER_STATION = "KPDX"     # Portland International Airport (~3 km from the corridor)
INCIDENT_HIGHWAY_ID = 3      # I-205 northbound
INCIDENT_MP_RANGE = (15.0, 21.0)   # incidents within ~3 miles of the target station

AGG_FREQ = "5min"            # base resolution of the shared dataset
HORIZON_STEPS = 3            # 3 x 5 min = 15-minute-ahead flow
CONGESTION_SPEED_MPH = 45.0  # speed below which traffic is labelled "congested"

# Chronological split (local calendar dates, inclusive) -- never shuffle time series
SPLITS = {
    "train": ("2011-09-15", "2011-10-27"),   # 43 days (~70 %)
    "val":   ("2011-10-28", "2011-11-05"),   #  9 days (~15 %)
    "test":  ("2011-11-06", "2011-11-15"),   # 10 days (~15 %)
}

# US public holidays inside the study window (affect demand like weekends)
HOLIDAYS = ["2011-10-10",    # Columbus Day (partial - schools/federal)
            "2011-11-11"]    # Veterans Day

# --------------------------------------------------------------------------
# Data-quality thresholds for 20-second lane records
# --------------------------------------------------------------------------
MAX_VOL_20S = 20         # > 20 veh / 20 s / lane  (= 3600 veh/h/lane) is physically impossible
MAX_SPEED_MPH = 100      # loop speed above 100 mph treated as invalid
STUCK_OCC = 95           # occupancy >= 95 % with zero volume -> detector stuck "on"
MIN_VALID_READINGS = 10  # of 15 readings per 5-min lane interval, else interval = missing
READINGS_PER_5MIN = 15   # 20-s readings in one 5-min lane interval
# "volume = 0 but occupancy > 0" (occ < STUCK_OCC): v3 keeps these records as VALID
# and flags them as potential anomalies (98 % follow a 20-s reading with a vehicle,
# median occ = 1 %, 80 % at night -> a vehicle still over the loop across the 20-s
# boundary, or a stopped vehicle). v1/v2 set them to NaN (True reproduces that).
VOL0_OCC_POS_INVALID = False

# Gap handling on the 5-min station series
MAX_INTERP_GAP = 3       # only used to report short (<= 15 min) vs long gaps; nothing is interpolated
MAX_FILL_GAP_15MIN = 4   # 15-min gap-filled file ONLY (sequence models): train gaps <= 1 h interpolated

# Spike (Hampel) filter on 5-min station volumes
#   "trailing"      : v3 default - median/MAD of the PREVIOUS HAMPEL_TRAIL_POINTS
#                     intervals only, applied to all splits (real-time feasible)
#   "centred_train" : v2 - centred window of 2*HAMPEL_WINDOW+1 points, train only
HAMPEL_MODE = "trailing"
HAMPEL_TRAIL_POINTS = 7   # trailing window = 7 previous 5-min values = 35 min
                          # (selected on train/val by src/preprocessing/hampel_sensitivity.py,
                          #  see results/hampel_sensitivity_trainval.csv)
HAMPEL_WINDOW = 6         # centred variant: +/- 6 intervals = +/- 30 min (13 points)
HAMPEL_MIN_PRIOR_DAYS = 3  # only for the unused profile variant
HAMPEL_NSIGMA = 5.0       # robust z threshold (selected on train/val)
HAMPEL_MIN_ABS = 40       # deviation must also exceed 40 veh / 5 min ...
HAMPEL_MIN_REL = 0.35     # ... and 35 % of the local median (keeps real ramp-up/peak shifts)
# sensitivity grid (train + validation only, never test)
HAMPEL_GRID_POINTS = [7, 13, 25]       # 35 min, 65 min, 125 min of history
HAMPEL_GRID_NSIGMA = [3.0, 5.0, 7.0]

RANDOM_STATE = 42
