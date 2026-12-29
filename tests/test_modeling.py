import unittest

import numpy as np
import pandas as pd

from kamp_anomaly.model_comparison import H1Residual, N_FOLDS, SEED, StratifiedGroupKFold


class ModelingTest(unittest.TestCase):
    def test_regression_fits_only_normal_training_samples(self):
        features = pd.DataFrame({"cur_rms": [0, 1, 2, 3], "v0_rms": [1, 2, 4, 500], "v1_rms": [3, 5, 8, 600]})
        model = H1Residual().fit(features, [0, 0, 0, 1])
        for v in ("v0", "v1"):
            expected = np.polyfit(features.cur_rms.iloc[:3], features[f"{v}_rms"].iloc[:3], 1)
            np.testing.assert_allclose(model.coef_[v], expected)
        model.transform(features.assign(v0_rms=1000))
        np.testing.assert_allclose(model.coef_["v0"], [1.5, 5 / 6])

    def test_group_cross_validation_keeps_segments_together(self):
        groups = np.repeat(np.arange(20), 3)
        labels = groups % 2
        folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
        seen = []
        for train, val in folds.split(np.zeros(len(labels)), labels, groups):
            self.assertTrue(set(groups[train]).isdisjoint(groups[val]))
            seen.extend(val)
        self.assertEqual(sorted(seen), list(range(len(labels))))
        self.assertEqual(SEED, 42)
