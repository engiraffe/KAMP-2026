"""Run the KAMP press anomaly detection pipeline."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from kamp_anomaly import paths

STEPS = (
    ("preprocess", "preprocessing", ()),
    ("baseline_manifest", "baseline_manifest", (paths.PREPROCESSED,)),
    ("cycle_features", "cycle_features", (paths.PREPROCESSED,)),
    ("cycle_analysis", "cycle_analysis", (paths.PREPROCESSED, paths.CYCLE_FEATURES / "cycle_feature_table_all.csv")),
    ("cycle_merge", "cycle_merge", tuple(paths.CYCLE_ANALYSIS / f"cycle_{part}.csv" for part in ("rows", "units"))),
    ("feature_validation", "feature_validation", (paths.CYCLE_FEATURES / "cycle_feature_table_all.csv",)),
    ("feature_selection", "feature_selection", tuple(
        paths.FEATURE_VALIDATION / f"feature_{name}.csv"
        for name in ("quality_check", "auc_ranking", "threshold_validation", "shortlist_candidates",
                     "spearman_correlation")
    ) + tuple(paths.FEATURE_VALIDATION / f"{name}.csv"
              for name in ("high_correlation_pairs", "phase_feature_ranking", "core_feature_validation", "family_best_features"))
        + (paths.CYCLE_FEATURES / "cycle_feature_table_all.csv",)),
    ("model_comparison", "model_comparison", (paths.PREPROCESSED,)),
    ("error_analysis", "error_analysis", (
        paths.MODELING / "model_config.json",
        *(paths.MODELING / f"{split}_predictions_{model}.csv" for split in ("test", "oof") for model in ("a", "b")),
        paths.FEATURE_SELECTION / "feature_decision_table.csv",
        paths.FEATURE_SELECTION / "final_core_feature_table.csv",
        paths.FEATURE_VALIDATION / "feature_threshold_validation.csv",
    )),
    ("alarm_policy", "alarm_policy", (
        paths.PREPROCESSED, paths.MODELING / "model_config.json", paths.MODELING / "model_comparison.csv",
        *(paths.MODELING / f"{split}_predictions_{model}.csv" for split in ("test", "oof") for model in ("a", "b")),
    )),
    ("interpretation", "independent_analysis", (
        paths.PREPROCESSED,
        paths.ERROR_ANALYSIS / paths.COMPARISON / "common_reason_thresholds.csv",
        *(paths.ALARM_POLICY / f"{name}.csv" for name in ("test_predictions_final", "rows_final_status",
          "importance_family", "importance_feature", "ablation_table", "policy_comparison")),
        paths.ALARM_POLICY / "final_config.json",
    )),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = [step[0] for step in STEPS]
    parser.add_argument("--from", dest="start", choices=names, default=names[0])
    args = parser.parse_args()
    start = names.index(args.start)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    try:
        if args.start == "preprocess":
            for file in paths.RAW_FILES.values():
                paths.require_file(paths.DATA_DIR / file, "See docs/data_access.md for the raw CSV layout.")
        elif start > names.index("baseline_manifest"):
            paths.require_file(paths.MANIFEST, "Create it with python run_all.py --from baseline_manifest.")
        for name, module, inputs in STEPS[start:]:
            for path in inputs:
                paths.require_file(path, "Rerun from the prerequisite stage with python run_all.py --from STAGE.")
            print(f"\n[{name}]", flush=True)
            began = perf_counter()
            result = subprocess.run([sys.executable, "-m", f"kamp_anomaly.{module}"], env=env)
            if result.returncode:
                parser.exit(result.returncode, f"Stage failed: {name}\n")
            print(f"Completed in {perf_counter() - began:.1f}s", flush=True)
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
