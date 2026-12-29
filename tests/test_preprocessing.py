import tempfile
import unittest
from pathlib import Path

import pandas as pd

from kamp_anomaly.preprocessing import SIGNALS, load_and_clean_file


def fixture():
    start = pd.Timestamp("2000-01-01")
    ms = [0, 100, 250, 401, 401, 300, 400]
    data = pd.DataFrame({"TimeStamp": [(start + pd.Timedelta(milliseconds=x)).isoformat(timespec="milliseconds") for x in ms]})
    for signal in SIGNALS:
        data[signal] = [1, 2, 3, 4, 4, 5, None]
    data["Equipment_state"] = 0
    return data


class PreprocessingTest(unittest.TestCase):
    def test_gaps_cleaning_and_original_row_positions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            fixture().to_csv(path, index=False)
            rows, counts = load_and_clean_file(path, "normal")
        self.assertEqual(rows.source_row.tolist(), [0, 1, 2, 3, 5])
        self.assertEqual(rows.segment_id.tolist(), ["N0000"] * 3 + ["N0001", "N0002"])
        self.assertEqual(rows.pos_in_seg.tolist(), [0, 1, 2, 0, 0])
        self.assertEqual(counts["large_gaps"], 1)
        self.assertEqual(counts["non_increasing"], 1)
        self.assertEqual(counts["duplicates_removed"], 1)

    def test_schema_error_identifies_missing_column(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            fixture().drop(columns="AI2_Current").to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "input.csv.*AI2_Current"):
                load_and_clean_file(path, "normal")
