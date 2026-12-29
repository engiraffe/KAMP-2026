import unittest

import numpy as np
import pandas as pd

from kamp_anomaly.baseline_manifest import COLUMNS, build_manifest


def segment(source, name, first_row, length, scale, rng):
    current = 100 + 10 * rng.random(length)
    return pd.DataFrame({"source": source, "segment_id": name, "source_row": np.arange(first_row, first_row + length),
                         "AI0_Vibration": scale * rng.normal(size=length), "AI1_Vibration": scale * rng.normal(size=length),
                         "AI2_Current": current})


class BaselineManifestTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.data = pd.concat([segment("normal", "N0000", 0, 200, .1, rng), segment("normal", "N0001", 200, 9, .1, rng),
                               segment("abnormal", "A0000", 0, 20, 5, rng)], ignore_index=True)

    def test_short_history_is_not_evaluable_and_rms_stays_inside_segment(self):
        out = build_manifest(self.data)
        self.assertEqual(list(out), COLUMNS)
        self.assertEqual(len(out), len(self.data))
        skipped = out[out.Outlier_Category.eq("not_evaluable")]
        self.assertEqual(skipped.groupby("segment_id").size().to_dict(), {"A0000": 9, "N0000": 9, "N0001": 9})
        self.assertFalse(skipped.RMS_Detected.any())
        self.assertTrue(skipped.H2_ND.isna().all())

    def test_abnormal_values_do_not_move_the_normal_reference(self):
        out = build_manifest(self.data)
        self.assertTrue(out[(out.source == "abnormal") & out.H2_ND.notna()].RMS_Detected.all())
        changed = self.data.copy()
        changed.loc[changed.source.eq("abnormal"), "AI0_Vibration"] *= 100
        again = build_manifest(changed)
        normal = out.source.eq("normal")
        pd.testing.assert_frame_equal(out[normal], again[normal])

    def test_input_row_order_does_not_change_the_result(self):
        pd.testing.assert_frame_equal(build_manifest(self.data), build_manifest(self.data.iloc[::-1]))


if __name__ == "__main__":
    unittest.main()
