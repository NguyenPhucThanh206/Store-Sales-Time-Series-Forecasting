"""T11: kiểm tra các hàm cấu hình / cửa sổ dữ liệu của catboost_tune (không huấn luyện)."""

import unittest

import numpy as np
import pandas as pd

from src.features.build_features import BASE_FEATURES, FEATURES, TARGET
from src.models import catboost_tune as t


class TuneHelpers(unittest.TestCase):
    def test_make_config_merges_params(self):
        cfg = t.make_config({"params": {"depth": 6}, "window_days": 365})
        self.assertEqual(cfg["params"], {"depth": 6})
        self.assertEqual(cfg["window_days"], 365)
        self.assertEqual(cfg["features"], "base")
        self.assertEqual(t.make_config({}), {**t.BASE_CONFIG, "params": {}})

    def test_combine_unions_params_and_drops(self):
        d = t.combine([{"params": {"l2_leaf_reg": 10.0}, "drop": ["oil"]},
                       {"params": {"rsm": 0.7}, "drop": ["is_bridge"]}])
        self.assertEqual(d["params"], {"l2_leaf_reg": 10.0, "rsm": 0.7})
        self.assertEqual(d["drop"], ["is_bridge", "oil"])

    def test_feature_list(self):
        self.assertEqual(t.feature_list(t.make_config({})), list(BASE_FEATURES))
        self.assertEqual(t.feature_list(t.make_config({"features": "all"})), list(FEATURES))
        dropped = t.feature_list(t.make_config({"drop": t.OIL_FEATURES}))
        self.assertFalse(set(t.OIL_FEATURES) & set(dropped))
        self.assertEqual(len(dropped), len(BASE_FEATURES) - 3)

    def test_window_mask_excludes_fold_and_old_rows(self):
        dates = pd.date_range("2017-01-01", periods=40)
        train = pd.DataFrame({"date": dates, TARGET: np.arange(40.0), "is_closed": 0})
        train.loc[5, TARGET] = np.nan
        end = pd.Timestamp("2017-01-31")
        m = t.window_mask(train, end, window_days=20)
        kept = train.loc[m, "date"]
        self.assertTrue((kept < end).all())
        self.assertEqual(kept.min(), end - pd.Timedelta(days=20))
        self.assertEqual(int(t.window_mask(train, end, None).sum()), 29)  # 30 ngày - 1 NaN

    def test_best_rounds_from_mean_curve(self):
        # fold 1 đáy ở bước 2, fold 2 đáy ở bước 4; trung bình đáy ở bước 3 -> 3 * step cây
        c1 = [0.50, 0.40, 0.41, 0.45, 0.48]
        c2 = [0.60, 0.55, 0.50, 0.49, 0.52]
        rounds, score = t.best_rounds_from_curves([c1, c2], step=5)
        self.assertEqual(rounds, 15)
        self.assertAlmostEqual(score, (0.41 + 0.50) / 2)

    def test_folds_do_not_overlap(self):
        starts = sorted(pd.Timestamp(d) for d in t.FOLDS.values())
        gaps = np.diff(starts) / pd.Timedelta(days=1)
        self.assertTrue((gaps >= t.HORIZON).all())


if __name__ == "__main__":
    unittest.main()
