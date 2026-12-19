"""Small independent checks for raw cleaning, coverage and safe file handling."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

import config
import preprocess
from src.preprocessing.preprocess import clean_20s, aggregate_5min


class PreprocessingTests(TestCase):
    def test_repeated_hour_and_duplicate_records(self):
        raw = pd.DataFrame({
            "starttime": ["2011-11-06 01:30-07:00", "2011-11-06 01:30-08:00",
                          "2011-11-06 01:30-08:00", "2011-11-06 01:31-08:00"],
            "detectorid": 1, "volume": [3, 4, 5, 0],
            "occupancy": [20, 20, 20, 100], "speed": [55, 105, 60, 0],
        })
        data, _ = clean_20s(raw)
        self.assertEqual(len(data), 3)
        self.assertEqual(data.ts_utc.iloc[1] - data.ts_utc.iloc[0], pd.Timedelta("1h"))
        self.assertEqual(data.volume.iloc[1], 4)
        self.assertTrue(pd.isna(data.speed.iloc[1]))
        self.assertTrue(pd.isna(data.volume.iloc[2]))

    def test_lane_coverage_and_interval_end(self):
        detector = pd.DataFrame({"detectorid": [1], "stationid": [1047], "lanenumber": [1]})
        start = pd.Timestamp("2011-09-16T00:00Z")
        for n, flag in [(9, 2), (10, 1), (15, 0)]:
            with self.subTest(n=n):
                rows = pd.DataFrame({"ts_utc": pd.date_range(start, periods=n, freq="20s"),
                                     "detectorid": 1, "volume": 2, "speed": 55, "occupancy": 20})
                result = aggregate_5min(rows, detector).iloc[0]
                self.assertEqual(result.agg_flag, flag)
                self.assertEqual(result.t_end, start + pd.Timedelta("5min"))
                if n < 10:
                    self.assertTrue(pd.isna(result.vol))
                else:
                    self.assertEqual(result.vol, 30)

    def test_missing_raw_files_preserve_processed_data(self):
        with TemporaryDirectory() as tmp:
            saved = Path(tmp) / "processed.csv"
            saved.write_bytes(b"original")
            with patch.object(config, "RAW", [Path(tmp) / "missing.csv"]), \
                    patch.object(config, "PROCESSED", [saved]):
                with self.assertRaisesRegex(SystemExit, "missing.csv"):
                    preprocess.main([])
            self.assertEqual(saved.read_bytes(), b"original")
