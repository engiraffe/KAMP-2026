"""Run interpretation and decision support with read-only model inputs."""
import argparse
from pathlib import Path

from . import decision_support, process_interpretation
from .paths import DATA_DIR, OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="Directory for interpretation and decisions")
    args = parser.parse_args()
    interpretation = args.output / "interpretation"
    decisions = args.output / "decisions"
    try:
        process_interpretation.main(DATA_DIR, OUTPUT_DIR, interpretation)
        decision_support.main(DATA_DIR, OUTPUT_DIR, interpretation, decisions)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
