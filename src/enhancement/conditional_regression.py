"""At inference the gate receives only current status or LDA outputs."""

import numpy as np
import pandas as pd
from .config import FULL, Z, save, dump
from .baseline_integration import regression
from .evaluation import record


def gates(current, probs, enhanced):
    routes = {
        "M5-1": np.asarray(current),
        "M5-2": np.asarray(probs["C1"][1]),
        "M5-3": np.asarray(probs["C1"][0]),
    }
    if enhanced:
        routes["M5-4"] = np.asarray(probs[enhanced][0])
    return routes


def run(a, v, probs, enhanced, policy, s, selected=None):
    routes = gates(v.current, probs, enhanced)
    specs = selected or {
        k + (f"-R{alpha}" if alpha else ""): [k, alpha]
        for k in routes
        for alpha in [0] + policy["ridge"]
    }
    cache, values, diagnostics, coeff = {}, {}, [], []
    gate_table = v[["current"]].copy()
    for key, (k, alpha) in specs.items():
        field = "current" if k == "M5-1" else Z
        if (field, alpha) not in cache:
            pair = []
            for group in [0, 1]:
                sub = a[a[field].eq(group)]
                assert sub.end_utc.max() < v.index.min()
                pred, beta, x = regression(
                    sub, v, FULL, "Ridge" if alpha else "OLS", alpha
                )
                pair.append(pred)
                sv = np.linalg.svd(x, compute_uv=False)
                diagnostics.append(
                    dict(
                        grouping=field,
                        group=group,
                        alpha=alpha,
                        n=len(x),
                        p=x.shape[1],
                        rank=np.linalg.matrix_rank(x),
                        constant=(x.std(axis=0) < 1e-10).sum(),
                        condition=sv[0] / max(sv[-1], 1e-30),
                        norm=np.linalg.norm(beta),
                        max_abs=np.abs(beta).max(),
                    )
                )
                coeff.append(
                    dict(
                        grouping=field,
                        group=group,
                        alpha=alpha,
                        **dict(zip(FULL, beta)),
                    )
                )
            cache[field, alpha] = pair
        free, busy = cache[field, alpha]
        # At forecast time, use the current state or a classifier output to weight the two regressions.
        w = routes[k]
        assert np.all((w >= 0) & (w <= 1))
        values[key] = (1 - w) * free + w * busy
        gate_table[k] = w
    save(gate_table.reset_index(), f"M5/{s}_gates.csv")
    save(pd.DataFrame(diagnostics), f"M5/{s}_diagnostics.csv")
    save(pd.DataFrame(coeff), f"M5/{s}_coefficients.csv")
    t = record(v, values, "flow", "M5", s)
    if s == "val":
        best = (
            t[t.model.str.contains("-R")]
            .sort_values(["RMSE", "MAE", "model"])
            .model.iloc[0]
        )
        selected = {k: p for k, p in specs.items() if p[1] == 0 or k == best}
        dump(selected, "M5/selected.json")
    return values, selected
