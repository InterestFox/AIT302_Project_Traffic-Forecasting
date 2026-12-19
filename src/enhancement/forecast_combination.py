import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .config import SCENES, Y, save, dump
from .evaluation import flow

NAMES = ["M2", "AR", "ARIMA"]


def weights(x, y, cols):
    z = x[cols].to_numpy()
    n = len(cols)
    ans = minimize(
        lambda w: np.mean(((z @ w - y) / 100) ** 2),
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-13},
    )
    assert ans.success, ans.message
    w = pd.Series(ans.x, index=cols).reindex(NAMES, fill_value=0).to_numpy()
    return (w / w.sum()).tolist()


def combine(x, scene, params):
    z = x[NAMES].to_numpy()
    result = {name: z @ np.array(w) for name, w in params["fixed"].items()}
    matrix = np.array([params["local"][s] for s in scene])
    result["M6-Adaptive"] = (z * matrix).sum(axis=1)
    return result


def choose(v, x, policy):
    assert v.split.eq("val").all() and v.index.equals(x.index)
    y = v[Y].to_numpy()
    save(
        x[NAMES].sub(y, axis=0).corr().rename_axis("model").reset_index(),
        "M6/error_correlations.csv",
    )
    fixed = {"M6-Equal": [1 / 3] * 3}
    for label, names in [("AR", NAMES[:2]), ("ARIMA", NAMES[::2]), ("Triple", NAMES)]:
        fixed["M6-" + label] = weights(x, y, names)
    local = {}
    rows = []
    for label in SCENES:
        i = v.scene.eq(label).to_numpy()
        # Use pooled validation weights when a period has too few observations for a stable fit.
        fallback = i.sum() < policy["min_scene"]
        local[label] = (
            fixed["M6-Triple"] if fallback else weights(x.loc[i], y[i], NAMES)
        )
        rows.append(
            dict(
                scene=label,
                n=i.sum(),
                fallback=fallback,
                **dict(zip(NAMES, local[label])),
            )
        )
    save(pd.DataFrame(rows), "M6/scene_weights.csv")
    params = dict(fixed=fixed, local=local)
    preds = combine(x, v.scene, params)
    best = min(
        list(fixed)[1:],
        # Floating-point noise can separate a two-model blend from the
        # same solution with a zero third weight. Resolve ties by MAE and ID.
        key=lambda k: (round(flow(y, preds[k])["RMSE"], 7),
                       round(flow(y, preds[k])["MAE"], 7), k),
    )
    params["fixed"] = {k: fixed[k] for k in ["M6-Equal", best]}
    dump(params, "M6/selected.json")
    return preds, params
