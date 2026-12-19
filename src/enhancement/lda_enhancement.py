"""Transition-sensitive decisions and probabilities are evaluated separately."""

import numpy as np
import pandas as pd
from .config import CF, Z, dump, save
from .baseline_integration import lda
from .evaluation import classify, reliability, record

TEMP = ["dv15", "dv30", "accel", "sd30", "docc15"]
SPACE = ["up_dv15", "down_dv15", "shock_gap", "speed_occ"]
COMPACT = [
    "speed_t0",
    "speed_last15",
    "occ_t0",
    "up_speed_t0",
    "down_speed_t0",
    "flow_t0",
]
GROUPS = {
    "C1": CF,
    "C3-Time": CF + TEMP,
    "C3-Space": CF + SPACE,
    "C3-Both": CF + TEMP + SPACE,
    "C5": COMPACT,
    "C6-Local": COMPACT + ["dv15", "sd30", "down_dv15"],
}


def features(g, d):
    assert (g.index.to_series().diff().dropna() == pd.Timedelta("5min")).all()
    t = g.tgt_speed
    z = pd.DataFrame(index=g.index)
    for name, col, k in [
        ("dv15", t, 3),
        ("dv30", t, 6),
        ("docc15", g.tgt_occ, 3),
        ("up_dv15", g.up_speed, 3),
        ("down_dv15", g.down_speed, 3),
    ]:
        z[name] = col.diff(k).where(col.rolling(k + 1).count() == k + 1)
    z["accel"] = t.diff().diff()
    z["sd30"] = t.rolling(6).std()
    z["shock_gap"] = z.dv15 * (g.up_speed - g.down_speed)
    z["speed_occ"] = z.dv15 * z.docc15
    z = z.loc[d.index]
    train = d.split.eq("train")
    med = z.loc[train].median()
    out = d.join(z.fillna(med))
    x = (
        out.loc[train, CF[:17] + CF[18:]]
        .join(pd.get_dummies(out.loc[train, "dow"], drop_first=True))
        .to_numpy(float)
    )
    x = np.column_stack([np.ones(len(x)), x])
    rows = []
    for k in TEMP + SPACE:
        y = out.loc[train, k].to_numpy()
        error = np.linalg.norm(
            y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        ) / np.linalg.norm(y - y.mean())
        assert error > 1e-8
        rows.append(
            dict(
                feature=k,
                train_median=med[k],
                relative_projection_residual=error,
                **{
                    s + "_missing": z.loc[d.split.eq(s), k].isna().sum()
                    for s in d.split.unique()
                },
            )
        )
        x = np.column_stack([x, y])
    save(pd.DataFrame(rows), "LDA/feature_checks_" + d.split.iloc[-1] + ".csv")
    return out


def probability(a, b, spec):
    fields = spec["fields"]
    if not spec.get("conditional"):
        return lda(a, b, fields, spec.get("lambda"))[0]
    pr = np.full(len(b), np.nan)
    for state in [0, 1]:
        mask = b.current.eq(state)
        sub = a.loc[a.current.eq(state)]
        assert sub[Z].value_counts().min() > 5 * len(fields)
        pr[mask] = lda(sub, b[mask], fields)[0]
    return pr


def decision(b, p, spec):
    lo, hi = spec.get("thresholds", [0.5, 0.5])
    return p, (p > np.where(b.current, hi, lo)).astype(int)


def diagnostic(a, b):
    _, x = lda(a, b)
    centered = x.copy()
    for j in [0, 1]:
        i = a[Z].eq(j).to_numpy()
        centered[i] -= x[i].mean(axis=0)
    cov = centered.T @ centered / len(x)
    save(pd.crosstab(a.current, a[Z]).reset_index(), "LDA/train_counts.csv")
    return x, cov


def assess(b, values, s):
    table = record(b, values, "classification", "LDA", s)
    bins, blocks = [], []
    for k, (p, h) in values.items():
        bins.append(reliability(b, p)[0].assign(model=k))
        for j, i in enumerate(np.array_split(np.arange(len(b)), 3)):
            sub = b.iloc[i]
            blocks.append(
                dict(
                    model=k,
                    block=j + 1,
                    start=sub.index[0],
                    end=sub.index[-1],
                    **classify(sub, np.asarray(p)[i], np.asarray(h)[i]),
                )
            )
    save(pd.concat(bins), f"LDA/reliability_{s}.csv")
    blocks = pd.DataFrame(blocks)
    save(blocks, f"LDA/blocks_{s}.csv")
    return table.set_index("model"), blocks.pivot(
        index="model", columns="block", values="Brier"
    )


def choose(a, b, c1, policy):
    assert b.split.eq("val").all()
    x, cov = diagnostic(a, b)
    conditions = []
    for lam in [0] + policy["shrink"]:
        shrunk = (1 - lam) * cov + lam * np.trace(cov) / len(cov) * np.eye(len(cov))
        conditions.append(
            dict(
                shrink=lam,
                p=x.shape[1],
                rank=np.linalg.matrix_rank(x),
                X_condition=np.linalg.cond(x),
                within_condition=np.linalg.cond(shrunk),
                min_eigenvalue=np.linalg.eigvalsh(shrunk).min(),
            )
        )
    save(pd.DataFrame(conditions), "LDA/condition.csv")
    specs = {"C1": dict(fields=CF)}
    values = {"C1": c1}

    def add(name, spec, p=None):
        if p is None:
            p = probability(a, b, spec)
        values[name] = decision(b, p, spec)
        specs[name] = spec

    for t in policy["thresholds"]:
        add(f"C2-U-{t}", dict(fields=CF, thresholds=[t, t]), c1[0])
    for lo in policy["onset"]:
        for hi in policy["persistence"]:
            add(f"C2-S-{lo}-{hi}", dict(fields=CF, thresholds=[lo, hi]), c1[0])
    for k, fields in GROUPS.items():
        if k != "C1":
            add(k, dict(fields=fields, conditional=k in ["C5", "C6-Local"]))
    for t in policy["shrink"]:
        add(f"C4-{t}", {"fields": CF, "lambda": t})
    base = classify(b, *c1)

    def eligible(r):
        return bool(
            r["FPR"] <= policy["fpr"]
            and 1 - r["Stable_rate"] <= policy["stable_fpr"]
            and r["MCC"] >= base["MCC"] - policy["mcc_loss"]
        )

    # Among candidates that meet the false-alarm and MCC limits, prefer higher onset recall.
    def rank(k):
        r = metrics[k]
        ok = eligible(r)
        return (not ok, -r["Onset_rate"] if ok else 0, -r["MCC"], -r["F1"], r["FP"], k)

    metrics = {k: classify(b, *v) for k, v in values.items()}

    def winner(prefix):
        return min([k for k in metrics if k.startswith(prefix)], key=rank)

    c3, c4 = winner("C3"), winner("C4")
    add("C6-Shrink", dict(specs[c4], fields=specs[c3]["fields"]))
    add(
        "C6-Threshold",
        dict(specs["C5"], thresholds=specs[winner("C2-S")]["thresholds"]),
        values["C5"][0],
    )
    table, blocks = assess(b, values, "val")
    metrics = table.to_dict("index")
    table["eligible"] = [eligible(r) for r in metrics.values()]
    table["threshold_free"] = [
        specs[k].get("thresholds", [0.5, 0.5])[0] for k in table.index
    ]
    table["threshold_busy"] = [
        specs[k].get("thresholds", [0.5, 0.5])[1] for k in table.index
    ]
    save(table.reset_index(), "LDA/validation_candidates.csv")
    save(
        table.loc[["C1", "C3-Time", "C3-Space", "C3-Both"]].reset_index(),
        "LDA/ablation.csv",
    )
    p0 = table.loc["C1"]
    allowed = [
        k
        for k, r in table.iterrows()
        if not k.startswith(("C1", "C2"))
        and r.Brier < p0.Brier
        and r.ECE < p0.ECE
        and r.AP >= p0.AP - 0.01
        and (blocks.loc[k] < blocks.loc["C1"]).sum() >= 2
    ]
    prob = min(allowed, key=lambda k: (table.at[k, "Brier"], k)) if allowed else None
    keep = [winner(k) for k in ["C2-U", "C2-S", "C3", "C4", "C5", "C6"]]
    if prob and prob not in keep:
        keep.append(prob)
    params = dict(
        primary=min(["C1"] + keep, key=rank),
        probability=prob,
        models={k: specs[k] for k in keep},
    )
    dump(specs, "LDA/candidates.json")
    dump(params, "LDA/selected.json")
    return values, params


def predict(a, b, c1, params):
    vals = {"C1": c1}
    for k, spec in params["models"].items():
        p = c1[0] if k.startswith("C2") else probability(a, b, spec)
        vals[k] = decision(b, p, spec)
    assess(b, vals, "test")
    return vals
