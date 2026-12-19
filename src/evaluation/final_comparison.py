"""Aggregate saved forecasts only. Never fit or rank candidates on test here."""

import pandas as pd
from config import EVALUATION
from src.enhancement.config import R, Y, Z, load, timed, BASE, STATES
from src.enhancement.evaluation import flow, classify, reliability


def save(frame, filename):
    path = EVALUATION / filename
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(path, index=False)


def read_frames(s):
    phase = "validation" if s == "val" else "final"
    f = timed(R / f"{phase}/flow_{s}_predictions.csv", "origin_time_utc")
    c = timed(R / f"LDA/classification_{s}_predictions.csv")
    refs = timed(R / f"baseline/classification_{s}_predictions.csv")
    # Compare classifiers only when forecast times and observed labels match row for row.
    assert c.index.equals(refs.index) and c[Z].equals(refs[Z])
    c = pd.concat([c, refs[["Majority", "Majority_p", "Persistence", "Persistence_p"]]], axis=1)
    return f, c


def report(draw=True):
    frozen = load(R / "frozen_selection.json")
    flows = BASE + frozen["flow"]
    labels = ["Majority", "Persistence", "C1", *frozen["LDA"]["models"]]
    fm, cm, sc, trans, compare, days = [], [], [], [], [], []
    for s in ["val", "test"]:
        f, c = read_frames(s)
        save(
            f.loc[:, list(f.columns[:9]) + flows].reset_index(), f"aligned_flow_{s}.csv"
        )
        save(
            c.loc[
                :, list(c.columns[:9]) + [j for k in labels for j in (k, k + "_p")]
            ].reset_index(),
            f"aligned_classification_{s}.csv",
        )
        for name in flows:
            scores = flow(f[Y], f[name])
            fm.append(dict(split=s, model=name, **scores))
            ref = "M3" if name.startswith("M3-") else "M2"
            baseline = flow(f[Y], f[ref])
            compare.append(
                dict(
                    task="flow",
                    model=name,
                    split=s,
                    baseline=ref,
                    **{
                        k + "_improvement_pct": 100
                        * (baseline[k] - scores[k])
                        / baseline[k]
                        for k in ["MAE", "RMSE"]
                    },
                )
            )
            for field in ["scene", "state"]:
                for label, group in f.groupby(field):
                    sc.append(
                        dict(
                            split=s,
                            model=name,
                            grouping=field,
                            segment=label,
                            **flow(group[Y], group[name]),
                        )
                    )
            for date, group in f.groupby(f.time_local.str[:10]):
                days.append(
                    dict(split=s, model=name, date=date, **flow(group[Y], group[name]))
                )
        ref = classify(c, c.C1_p, c.C1)
        for name in labels:
            scores = classify(c, c[name + "_p"], c[name])
            cm.append(
                dict(
                    split=s, model=name, ECE=reliability(c, c[name + "_p"])[1], **scores
                )
            )
            compare.append(
                dict(
                    task="classification",
                    model=name,
                    split=s,
                    baseline="C1",
                    **{
                        k + "_pp": 100 * (scores[k] - ref[k])
                        for k in [
                            "Accuracy",
                            "Precision",
                            "Recall",
                            "F1",
                            "Onset_rate",
                            "Recovery_rate",
                        ]
                    },
                    **{
                        k + "_delta": scores[k] - ref[k]
                        for k in [
                            "Onset_correct",
                            "Recovery_correct",
                            "TP",
                            "FP",
                            "FN",
                            "MCC",
                            "Brier",
                        ]
                    },
                )
            )
            for state in STATES:
                k = state.split()[0]
                trans.append(
                    dict(
                        model=name,
                        split=s,
                        state=state,
                        correct=scores[k + "_correct"],
                        n=scores[k + "_n"],
                        rate=scores[k + "_rate"],
                    )
                )
    for name, rows in [
        ("overall_flow_metrics", fm),
        ("overall_classification_metrics", cm),
        ("enhancement_comparison", compare),
        ("scenario_performance_comparison", sc),
        ("classification_transition_comparison", trans),
        ("daily_flow_metrics", days),
    ]:
        save(pd.DataFrame(rows), name + ".csv")
    # Post-evaluation sensitivity summaries. No results feed model selection.
    runs, delta = [], []
    for s in ["val", "test"]:
        f, c = read_frames(s)
        onset = c[c.state.eq("Onset")]
        groups = onset.index.to_series().diff().ne(pd.Timedelta("5min")).cumsum()
        for j, h in onset.groupby(groups):
            runs.append(
                dict(
                    split=s,
                    run=j,
                    start=h.index.min(),
                    end=h.index.max(),
                    n=len(h),
                    **{k: int(h[k].max()) for k in labels},
                )
            )
        for name in flows:
            diff = (f.M2 - f[Y]) ** 2 - (f[name] - f[Y]) ** 2
            for date, value in diff.groupby(f.time_local.str[:10]).sum().items():
                delta.append(dict(split=s, model=name, date=date, SSE_reduction=value))
    save(pd.DataFrame(runs), "LDA/onset_runs.csv")
    save(pd.DataFrame(delta), "daily_sse_change.csv")
    keys = ["grouping", "group", "alpha"]
    coefs = [
        pd.read_csv(R / f"M5/{s}_coefficients.csv").set_index(keys)
        for s in ["val", "test"]
    ]
    change = coefs[1] - coefs[0].loc[coefs[1].index]
    save(
        change.assign(L2_change=(change**2).sum(axis=1) ** 0.5).reset_index(),
        "M5/standardized_coefficient_change.csv",
    )
    if draw:
        from .plot_style import charts

        charts()


if __name__ == "__main__":
    report()
