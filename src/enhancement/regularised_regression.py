from .config import FULL, EXTRA, dump
from .baseline_integration import regression
from .evaluation import record


def run(a, v, policy, s, selected=None):
    specs = selected or {
        f"{base}-{kind}-{alpha}": [base, kind, alpha]
        for base, kind in [("M2", "Ridge"), ("M2", "Lasso"), ("M3", "Ridge")]
        for alpha in policy[kind.lower()]
    }
    values = {
        k: regression(a, v, FULL if base == "M2" else FULL + EXTRA, kind, alpha)[0]
        for k, (base, kind, alpha) in specs.items()
    }
    t = record(v, values, "flow", "regularisation", s)
    if s == "val":
        order = t.sort_values(["RMSE", "MAE", "model"]).model
        winners = order.groupby(order.str.rsplit("-", n=1).str[0]).first()
        selected = {k: specs[k] for k in winners}
        dump(selected, "regularisation/selected.json")
    return values, selected
