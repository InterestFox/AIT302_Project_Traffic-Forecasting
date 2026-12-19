#!/bin/zsh
set -eu
cd "$(dirname "$0")"

if ! command -v python3.12 >/dev/null 2>&1; then
    echo "Python 3.12 is required. Install it and reopen Terminal." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    python3.12 -m venv .venv
fi
py=.venv/bin/python
"$py" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,12) else "Use a clean project folder with Python 3.12.")'
"$py" -m pip install --disable-pip-version-check -r requirements.txt
export MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m unittest tests.test_preprocessing
# Rebuild from raw data while preserving the exact CSVs required for replay.
"$py" -u preprocess.py --check
"$py" -u main.py --replay
"$py" -m tests.check_report
"$py" -m tests.check_time_series
"$py" -m tests.test_enhancement
echo "All checks passed. Open results/evaluation/ for the comparison tables and figures."
