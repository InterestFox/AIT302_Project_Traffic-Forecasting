"""Compare the replay run to the team's archived validation and test summaries."""
import pandas as pd
from config import RESULTS, EVALUATION


def metrics(path):
    frame = pd.read_csv(path).set_index(["split", "model"]).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicated model/split rows in {path}")
    return frame


if __name__ == "__main__":
    for task, tolerance in [("flow", 1e-5), ("classification", 1e-10)]:
        filename = f"overall_{task}_metrics.csv"
        expected = metrics(RESULTS / "reference" / filename)
        actual = metrics(EVALUATION / filename)
        pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=tolerance)
        print(f"PASS {task} | {len(actual)} model/split rows | max absolute difference "
              f"{(actual - expected).abs().max().max():.3g}")
