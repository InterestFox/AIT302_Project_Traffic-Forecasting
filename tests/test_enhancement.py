"""Verify archived predictions without reselecting any model."""

import sys
import unittest
from pathlib import Path

from src.enhancement.run import fingerprint, digest
from config import EVALUATION
import numpy as np
import pandas as pd
from src.enhancement.config import R, Y, Z, H, FULL, EXTRA, CF, BASE, D, load, dump, timed, same
from src.enhancement.data_loading import read
from src.enhancement.evaluation import classify, flow, reliability
from src.enhancement.forecast_combination import weights, NAMES
from src.enhancement.conditional_regression import gates
from src.enhancement.residual_correction import lag_frame
from src.evaluation.final_comparison import read_frames
from src.enhancement.lda_enhancement import features


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.d, *_ = read()
        cls.plan = load(R / "frozen_selection.json")
        cls.frames = {s: read_frames(s) for s in ["val", "test"]}

    def test_sources(self):
        self.assertEqual(self.plan["source"], fingerprint())
        sha = digest((R / "frozen_selection.json").read_bytes())
        log = (R / "experiment.log").read_text()
        self.assertLess(
            log.index("freeze " + sha), log.index("test Using frozen " + sha)
        )

    def test_origins_and_splits(self):
        for s, n, m in [("val", 715, 2142), ("test", 745, 2226)]:
            f, c = self.frames[s]
            rows = self.d[self.d.split == s]
            self.assertEqual((len(f), len(c)), (n, m))
            for df, i, y in [(c, rows.index, Z), (f, rows.index[rows.common], Y)]:
                self.assertTrue(df.index.equals(i))
                self.assertTrue((pd.to_datetime(df.end_utc, utc=True) == i + H).all())
                self.assertTrue(df.station_id.eq(1047).all())
                same(df[y], self.d.loc[i, y])
                self.assertTrue(df.state.eq(self.d.loc[i, "state"]).all())
                self.assertTrue(df.split.eq(s).all())
        self.assertTrue(self.d.target_same_split.eq(1).all())

    def test_every_candidate(self):
        paths = list(R.glob("*/*_metrics.csv"))
        checked = 0
        for p in paths:
            if p.name.split("_")[0] not in ["flow", "classification"]:
                continue
            task, s, _ = p.stem.split("_")
            source = timed(
                p.with_name(p.name.replace("_metrics", "_predictions")),
                "origin_time_utc" if task == "flow" else "time_utc",
            )
            truth = self.frames[s][0 if task == "flow" else 1]
            self.assertTrue(truth.index.equals(source.index))
            for _, row in pd.read_csv(p).iterrows():
                k = row.model
                if task == "flow":
                    same(source[Y], truth[Y])
                    vals = flow(source[Y], source[k])
                else:
                    same(source[Z], truth[Z])
                    vals = classify(source, source[k + "_p"], source[k])
                    vals["ECE"] = reliability(source, source[k + "_p"])[1]
                for name, value in vals.items():
                    self.assertAlmostEqual(
                        value, row[name], places=9, msg=f"{p} {k} {name}"
                    )
                checked += 1
        self.assertGreater(checked, 150)

    def test_final_delivery(self):
        for task, key, target in [
            ("classification", "time_utc", Z),
            ("flow", "origin_time_utc", Y),
        ]:
            table = pd.read_csv(EVALUATION / f"overall_{task}_metrics.csv")
            for s in ["val", "test"]:
                x = timed(EVALUATION / f"aligned_{task}_{s}.csv", key)
                for _, row in table[table.split == s].iterrows():
                    k = row.model
                    if target == Y:
                        values = flow(x[Y], x[k])
                        self.assertAlmostEqual(
                            np.sqrt(((x[Y] - x[k]) ** 2).mean()), row.RMSE
                        )
                    else:
                        values = classify(x, x[k + "_p"], x[k])
                        self.assertEqual(((x[k] == 1) & (x[Z] == 0)).sum(), row.FP)
                    for col, val in values.items():
                        self.assertAlmostEqual(val, row[col], places=9)
        f, c = self.frames["test"]
        self.assertEqual(set(f.columns[9:]), set(BASE + self.plan["flow"]))
        self.assertEqual(
            {k for k in c.columns[9:] if not k.endswith("_p")} - {"C1", "Majority", "Persistence"},
            set(self.plan["LDA"]["models"]),
        )

    def test_availability(self):
        history = timed(R / "M4/expanding_errors.csv")
        self.assertTrue(
            (pd.to_datetime(history.fit_through, utc=True) <= history.index).all()
        )
        self.assertTrue(
            (pd.to_datetime(history.available, utc=True) == history.index + H).all()
        )
        err = history.residual
        for s in ["val", "test"]:
            f, _ = self.frames[s]
            err = pd.concat([err, f[Y] - f.M2], verify_integrity=True)
            for path in (R / "M4").glob(s + "_lags_*.csv"):
                p = int(path.stem[-1])
                l = timed(path)
                z = lag_frame(err, f.index, p)
                for j in range(1, p + 1):
                    exact = err.shift(freq=H * j).reindex(f.index)
                    np.testing.assert_allclose(
                        l[f"lag{j}"], exact, atol=1e-8, equal_nan=True
                    )
                self.assertTrue(l.fallback.eq(z.isna().any(axis=1)).all())
                same(f.loc[l.fallback, f"M4-AR{p}"], f.M2[l.fallback])
                same(f[f"M4-AR{p}"], (f.M2 + l.correction).clip(lower=0))

    def test_gates_without_future_labels(self):
        for s in ["val", "test"]:
            f, c = self.frames[s]
            g = timed(R / f"M5/{s}_gates.csv")
            q = self.plan["LDA"]["probability"]
            probs = {
                k: (c.loc[f.index, k + "_p"], c.loc[f.index, k]) for k in ["C1", q]
            }
            for k, v in gates(f.current, probs, q).items():
                same(g[k], v)
            self.assertFalse(np.array_equal(g["M5-2"], c.loc[f.index, Z]))

    def test_feature_history(self):
        self.assertFalse(any(k.startswith("target_") for k in FULL + EXTRA + CF))
        tv = self.d[self.d.split != "test"]
        before = features(self.g[self.g.split.isin(["train", "val"])], tv)
        after = features(self.g, self.d)
        new = list(after.columns.difference(self.d.columns))
        same(before[new], after.loc[before.index, new])
        self.assertEqual(len(CF), 20)
        self.assertTrue(np.isfinite(after[new]).all().all())
        for s in ["val", "test"]:
            c = self.frames[s][1]
            same(c.C1_p, timed(R / f"baseline/classification_{s}_predictions.csv").C1_p)

    def test_weights_validation_only(self):
        v, _ = self.frames["val"]
        t, _ = self.frames["test"]
        w = self.plan["M6"]
        for group in w.values():
            for vec in group.values():
                self.assertTrue(min(vec) >= 0)
                self.assertAlmostEqual(sum(vec), 1)
        for scene, vec in w["local"].items():
            sub = v[v.scene == scene]
            if len(sub) < load(D / "protocol.json")["min_scene"]:
                sub = v
            same(weights(sub, sub[Y].to_numpy(), NAMES), vec, 1e-6)
        for label, columns in [("M6-AR", NAMES[:2]), ("M6-ARIMA", NAMES[::2]),
                               ("M6-Triple", NAMES)]:
            if label in w["fixed"]:
                same(weights(v, v[Y].to_numpy(), columns), w["fixed"][label], 1e-6)
        same(
            t["M6-Adaptive"],
            (t[NAMES].to_numpy() * np.array([w["local"][i] for i in t.scene])).sum(
                axis=1
            ),
        )

    def test_figures_and_tables(self):
        self.assertEqual(len(list((EVALUATION / "figures").glob("*.png"))), 15)
        sc = pd.read_csv(EVALUATION / "scenario_performance_comparison.csv")
        for s, n in [("val", 715), ("test", 745)]:
            self.assertTrue(
                sc[sc.split == s].groupby(["model", "grouping"]).n.sum().eq(n).all()
            )
            z = pd.read_csv(EVALUATION / "classification_transition_comparison.csv")
            self.assertTrue(
                z[z.split == s]
                .groupby("model")
                .n.sum()
                .eq(len(self.frames[s][1]))
                .all()
            )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Delivery)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    dump(
        dict(
            tests=result.testsRun,
            failures=len(result.failures),
            errors=len(result.errors),
            passed=result.wasSuccessful(),
            checks=unittest.defaultTestLoader.getTestCaseNames(Delivery),
        ),
        "data_leakage_checks.json",
    )
    sys.exit(not result.wasSuccessful())
