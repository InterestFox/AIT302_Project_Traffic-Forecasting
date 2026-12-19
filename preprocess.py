"""Part 1. Rebuild the four shared files from the original PORTAL archive."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import config as cfg


def compare(outputs):
    """Check all four regenerated tables without replacing the study data."""
    import pandas as pd
    failed = []
    for new, original in outputs:
        try:
            actual, expected = pd.read_csv(new), pd.read_csv(original)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                          rtol=1e-10, atol=1e-10)
        except (AssertionError, FileNotFoundError) as exc:
            print(f"FAIL {original.name} | {str(exc)[:450]}")
            failed.append(original.name)
        else:
            print(f"PASS {original.name} | {len(actual)} rows, {len(actual.columns)} columns")
    if failed:
        raise SystemExit("Processed data unchanged. Differences in " + ", ".join(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Compare rebuilt data to the existing tables without replacing them.")
    args = parser.parse_args(argv)
    missing = [p.name for p in cfg.RAW if not p.is_file()]
    if missing:
        raise SystemExit("Missing raw files in data/raw/:\n  " + "\n  ".join(missing)
                         + "\nExisting processed files are untouched. To fit models, run python main.py.")
    os.environ["MPLBACKEND"] = "Agg"
    from src.preprocessing.preprocess import build
    cfg.OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Publish only after the full pipeline (including diagnostics) succeeds.
    with TemporaryDirectory(dir=cfg.OUT_DATA_DIR.parent) as temp:
        build(Path(temp))
        outputs = [(Path(temp) / path.name, path) for path in cfg.PROCESSED]
        if any(not f.is_file() or f.stat().st_size == 0 for f, _ in outputs):
            raise RuntimeError("Preprocessing produced incomplete outputs.")
        if args.check:
            compare(outputs)
            return
        for source, dest in outputs:
            source.replace(dest)
            print(f"Created {dest.relative_to(cfg.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
