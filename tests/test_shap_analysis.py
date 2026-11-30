import unittest

import numpy as np
import pandas as pd
import xgboost as xgb

from src.xai.shap_analysis import (explain, feature_group_map, group_errors, residual_frame,
                                   waterfall_explanation)


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "family": pd.Categorical(rng.choice(["A", "B", "C"], n)),
        "promo": rng.integers(0, 20, n).astype("float32"),
        "level": rng.normal(2, 1, n).astype("float32"),
    })


class ExplainTests(unittest.TestCase):
    def test_shap_plus_margin_reconstructs_prediction(self):
        X = _frame()
        base_margin = X["level"].to_numpy(dtype="float32")
        y = base_margin + 0.05 * X["promo"].to_numpy() + X["family"].cat.codes.to_numpy() * 0.3
        boosters = []
        for seed in (0, 1):
            d = xgb.DMatrix(X, label=y, base_margin=base_margin, enable_categorical=True)
            boosters.append(xgb.train({"tree_method": "hist", "max_depth": 3, "subsample": 0.8,
                                       "seed": seed}, d, num_boost_round=20))
        values, tree_base, pred = explain(boosters, X, base_margin)
        self.assertEqual(values.shape, X.shape)
        expected = np.mean([b.predict(xgb.DMatrix(X, base_margin=base_margin, enable_categorical=True))
                            for b in boosters], axis=0)
        np.testing.assert_allclose(pred, expected, atol=1e-5)
        np.testing.assert_allclose(base_margin + tree_base + values.sum(axis=1), pred, atol=1e-3)

        wf = waterfall_explanation(values, tree_base, base_margin, X, 3, list(X.columns))
        self.assertAlmostEqual(float(wf.base_values + wf.values.sum()), float(pred[3]), places=3)
        self.assertEqual(wf.display_data[0], X["family"].iloc[3])


class ResidualTests(unittest.TestCase):
    def test_group_errors_and_residual_frame(self):
        val = pd.DataFrame({
            "date": pd.to_datetime(["2017-07-31", "2017-07-31", "2017-08-01", "2017-08-01"]),
            "family": ["A", "B", "A", "B"],
            "onpromotion": [0, 3, 0, 0], "is_holiday": [0, 0, 1, 1],
            "rolling_mean_28": [0.1, 3.0, np.nan, 7.0],
            "sales_log1p": [1.0, 2.0, np.nan, 4.0],
        })
        res = residual_frame(val, np.array([1.5, 2.0, 9.0, 3.0]))
        self.assertEqual(len(res), 3)  # dòng nhãn NaN bị loại khỏi chấm điểm
        np.testing.assert_allclose(res["residual"], [0.5, 0.0, -1.0])
        self.assertEqual(res["horizon_day"].tolist(), [1, 1, 2])

        table = group_errors(res, res["residual"].to_numpy(), "family").set_index("family")
        self.assertAlmostEqual(table.loc["A", "rmsle"], 0.5)
        self.assertAlmostEqual(table.loc["B", "rmsle"], np.sqrt(0.5))
        self.assertAlmostEqual(table.loc["B", "bias"], -0.5)
        self.assertAlmostEqual(table["sse_share"].sum(), 1.0)
        self.assertAlmostEqual(table.loc["B", "sse_share"], 1.0 / 1.25)

        with self.assertRaises(ValueError):
            residual_frame(val, np.zeros(3))

    def test_every_guided_feature_has_a_group(self):
        from src.features.build_features import FEATURES
        groups = feature_group_map(FEATURES)
        self.assertNotIn("Khác", set(groups.values()))


if __name__ == "__main__":
    unittest.main()
