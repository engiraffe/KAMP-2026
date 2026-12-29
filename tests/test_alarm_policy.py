import unittest

import numpy as np
import pandas as pd

from kamp_anomaly.alarm_policy import persistent, policies
from kamp_anomaly.calibration import calibrate


class AlarmPolicyTest(unittest.TestCase):
    def test_consensus_and_persistence_reset_at_segment_boundary(self):
        data = pd.DataFrame({
            "segment_id": ["N0000"] * 3 + ["A0001"] * 3,
            "pos_in_seg": [9, 10, 11] * 2, "A_alarm": [1, 1, 1, 1, 0, 1],
            "B_alarm": [0, 1, 1, 1, 0, 1], "label": [0] * 3 + [1] * 3,
            "eval_set": ["OOF"] * 3 + ["TEST"] * 3,
        })
        flags, _ = policies(data)
        self.assertEqual(flags.level.tolist(), [1, 2, 2, 2, 0, 2])
        self.assertEqual(persistent(flags, "flag_AND", 2).tolist(), [0, 0, 1, 0, 0, 0])

    def test_calibration_uses_only_oof_and_b_reference_only_oof_normal(self):
        data = pd.DataFrame({"eval_set": ["OOF"] * 4 + ["TEST"] * 2, "label": [0, 0, 1, 1, 0, 1],
                             "A_score": [.1, .2, .8, .9, .25, .5], "B_score": [2, 4, 8, 9, 3, 10]})
        fitted, _ = calibrate(data.copy())
        changed = data.copy()
        changed.loc[changed.eval_set.eq("TEST"), "label"] = [1, 0]
        refitted, _ = calibrate(changed)
        np.testing.assert_array_equal(fitted.A_prob, refitted.A_prob)
        self.assertEqual(fitted.B_normal_pct.tolist(), [50, 100, 100, 100, 50, 100])
