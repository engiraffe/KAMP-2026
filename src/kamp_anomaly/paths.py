"""Input and artifact paths shared by the pipeline."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("KAMP_DATA_DIR", ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.environ.get("KAMP_OUTPUT_DIR", ROOT / "outputs")).resolve()
RAW_FILES = {"normal": "press_data_normal.csv", "abnormal": "outlier_data.csv"}
MANIFEST = DATA_DIR / "baseline_manifest.csv"
PREPROCESSED = OUTPUT_DIR / "preprocessing/preprocessed_data.csv"
CYCLE_FEATURES = OUTPUT_DIR / "cycle_features"
CYCLE_ANALYSIS = OUTPUT_DIR / "cycle_analysis"
FEATURE_VALIDATION = OUTPUT_DIR / "feature_validation"
FEATURE_SELECTION = OUTPUT_DIR / "feature_selection"
MODELING = OUTPUT_DIR / "modeling"
ERROR_ANALYSIS = MODELING / "error_analysis"
ALARM_POLICY = MODELING / "alarm_policy"
INTERPRETATION = OUTPUT_DIR / "interpretation"
DECISIONS = OUTPUT_DIR / "decisions"
EDA = OUTPUT_DIR / "eda"
COMPARISON = "comparison"
TRACE_KEY = ["source", "segment_id", "source_row"]


def require_file(path, hint="Run the prerequisite stage with python run_all.py."):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}. {hint}")
    return path


def require_manifest(path=MANIFEST):
    return require_file(path, "Place the authorized team RMS-IQR manifest in the data directory as baseline_manifest.csv. See docs/data_access.md.")


def relative_artifact(path):
    path = Path(path).resolve()
    for base, prefix in ((OUTPUT_DIR, "outputs"), (DATA_DIR, "data")):
        if path.is_relative_to(base):
            return (Path(prefix) / path.relative_to(base)).as_posix()
    return path.name


def protect_output(output, data=DATA_DIR, art=OUTPUT_DIR):
    output = output.resolve()
    for protected in (data.resolve(), (art / "modeling").resolve(),
                      (art / "preprocessing").resolve(),
                      (art / "cycle_features").resolve(),
                      (art / "cycle_analysis").resolve(),
                      (art / "feature_validation").resolve(),
                      (art / "feature_selection").resolve(),
                      ROOT / "src", ROOT / "configs"):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError(f"Analysis output overlaps a protected path: {output}")


def cli(main, description):
    parser = argparse.ArgumentParser(description=description)
    parser.parse_args()
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
