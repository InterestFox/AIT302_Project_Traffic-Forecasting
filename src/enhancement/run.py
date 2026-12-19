"""Run from the workspace using the pinned virtual environment."""

import os

for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[name] = "1"

import sys
import platform
import traceback
from importlib.metadata import version
from datetime import datetime, timezone
import numpy as np
from hashlib import sha256
from config import PROJECT_DIR, PROCESSED, REGRESSION, CLASSIFICATION, TIME_SERIES


from .config import D, R, load, dump
from . import (
    data_loading as data,
    baseline_integration as base,
    forecast_combination as mix,
)
from . import (
    lda_enhancement as lda,
    residual_correction as ar,
    conditional_regression as cond,
)
from . import regularised_regression as reg
from .evaluation import record

FROZEN = R / "frozen_selection.json"


def digest(data):
    return sha256(data).hexdigest()


def log(stage, message):
    R.mkdir(exist_ok=True, parents=True)
    with (R / "experiment.log").open("a", encoding="utf8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {stage} {message}\n")


def checked(folder, s, values, n):
    for v in values.values():
        assert np.asarray(v).shape[-1] == n and np.isfinite(v).all()
    log(folder, f"{s} checked {len(values)} predictions sets, n={n}")


def fingerprint():
    # Bind parameter choices to the exact inputs, sources and baseline outputs.
    files = [*PROCESSED, D / "protocol.json", PROJECT_DIR / "requirements.txt",
             PROJECT_DIR / "config.py", PROJECT_DIR / "main.py"]
    files.extend((PROJECT_DIR / "src").rglob("*.py"))
    for folder in (REGRESSION, TIME_SERIES, CLASSIFICATION, R / "m3_enhancement"):
        files.extend(folder.glob("*.csv"))
    files += [TIME_SERIES / n for n in ("selected_models.json", "final_model_parameters.json")]
    return {f.relative_to(PROJECT_DIR).as_posix(): digest(f.read_bytes()) for f in sorted(files)}


def run(stage):
    R.mkdir(exist_ok=True, parents=True)
    assert sys.flags.optimize == 0
    env = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            s.split("==")[0]: version(s.split("==")[0])
            for s in (PROJECT_DIR / "requirements.txt").read_text().splitlines()
            if s
        },
    )
    if env["packages"]["scikit-learn"] != "1.9.1":
        raise RuntimeError("Use the pinned scikit-learn version from requirements.txt.")
    dump(env, "runtime.json")
    policy = load(D / "protocol.json")
    g, d, e, raw = data.read()
    baseline = base.integrate(d, e, raw)
    log(
        "baseline",
        "All sources, UTC windows, original forecasts and exported scores checked",
    )
    if stage == "baseline":
        return
    if stage in ["validate", "all"]:
        dv = d[d.split != "test"]
        a, b = data.split(dv, "val")
        v = b[b.common]
        x, c = baseline["val"]
        m6, w = mix.choose(v, x, policy)
        record(v, m6, "flow", "M6", "val")
        checked("M6", "val", m6, len(v))
        z = lda.features(g[g.split.isin(["train", "val"])], dv)
        tr, va = data.split(z, "val")
        cv, lc = lda.choose(tr, va, c["C1"], policy)
        checked("LDA", "val", cv, len(va))
        m4, p = ar.run(dv, x, "val")
        checked("M4", "val", m4, len(v))
        m5, routes = cond.run(a, v, restrict(va, cv), lc["probability"], policy, "val")
        checked("M5", "val", m5, len(v))
        extra, pen = reg.run(a, v, policy, "val")
        checked("regularisation", "val", extra, len(v))
        finalists = ["M4-AR" + str(p), *routes, *pen, *w["fixed"], "M6-Adaptive"]
        scores = record(
            v,
            {**dict(x.items()), **m6, **m4, **m5, **extra},
            "flow",
            "validation",
            "val",
        )
        best = (
            scores[scores.model.isin(finalists)]
            .sort_values(["RMSE", "MAE", "model"])
            .model.iloc[0]
        )
        decision = dict(
            source=fingerprint(),
            M6=w,
            LDA=lc,
            M4=p,
            M5=routes,
            regularisation=pen,
            flow=finalists,
            primary_flow=best,
        )
        # A fresh validation run freezes a new plan. Test-only runs require a match.
        dump(decision, FROZEN.name)
        log("freeze", digest(FROZEN.read_bytes()))
    if stage in ["test", "all"]:
        plan = load(FROZEN)
        assert plan["source"] == fingerprint()
        log("test", "Using frozen " + digest(FROZEN.read_bytes()))
        a, b = data.split(d, "test")
        v = b[b.common]
        x, c = baseline["test"]
        m6 = mix.combine(x, v.scene, plan["M6"])
        record(v, m6, "flow", "M6", "test")
        checked("M6", "test", m6, len(v))
        z = lda.features(g, d)
        ct = lda.predict(
            z[z.split == "train"], z[z.split == "test"], c["C1"], plan["LDA"]
        )
        checked("LDA", "test", ct, len(b))
        m4, _ = ar.run(d, x, "test", plan["M4"])
        checked("M4", "test", m4, len(v))
        m5, _ = cond.run(
            a,
            v,
            restrict(b, ct),
            plan["LDA"]["probability"],
            policy,
            "test",
            plan["M5"],
        )
        checked("M5", "test", m5, len(v))
        extra, _ = reg.run(a, v, policy, "test", plan["regularisation"])
        checked("regularisation", "test", extra, len(v))
        assert set([*m6, *m4, *m5, *extra]) == set(plan["flow"])
        record(
            v, {**dict(x.items()), **m6, **m4, **m5, **extra}, "flow", "final", "test"
        )
        log("test", "Complete")
    if stage == "all":
        from src.evaluation.final_comparison import report

        report()


def restrict(b, values):
    mask = b.common.to_numpy()
    return {
        k: (np.asarray(p)[mask], np.asarray(h)[mask]) for k, (p, h) in values.items()
    }


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert stage in ["baseline", "validate", "test", "all", "report"]
    try:
        if stage == "report":
            from src.evaluation.final_comparison import report

            report()
        else:
            run(stage)
    except Exception:
        log(stage, traceback.format_exc())
        raise
