import unittest

import numpy as np
import pandas as pd

from kamp_anomaly.feature_engineering import META, make_windows


class WindowTest(unittest.TestCase):
    def test_window_is_trailing_and_cannot_cross_segment_boundary(self):
        blocks = []
        for segment, length, offset in [("N0000", 9, 100), ("N0001", 11, 0), ("N0002", 10, 200)]:
            values = np.arange(length) + offset
            blocks.append(pd.DataFrame({
                "source": "normal", "segment_id": segment, "pos_in_seg": np.arange(length),
                "source_row": values, "TimeStamp": pd.date_range("2000-01-01", periods=length, freq="100ms"),
                "AI0_Vibration": values, "AI1_Vibration": values * 2, "AI2_Current": values * 3,
                "Equipment_state": 0,
            }))
        rows = make_windows(pd.concat(blocks, ignore_index=True))
        self.assertEqual(rows.segment_id.tolist(), ["N0001", "N0001", "N0002"])
        self.assertEqual(rows.source_row.tolist(), [9, 10, 209])
        self.assertEqual(rows.pos_in_seg.tolist(), [9, 10, 9])
        self.assertEqual(rows.split.tolist(), ["train", "train", "test"])
        np.testing.assert_allclose(rows.v0_mean.to_numpy(), [4.5, 5.5, 204.5])
        self.assertEqual(len(rows.columns.difference(META)), 56)
