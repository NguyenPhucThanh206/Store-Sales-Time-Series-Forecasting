import unittest

import numpy as np
import pandas as pd

from src.models import xgboost_direct as direct


def _panel(n_days=500, n_series=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days)
    cats = {"store_nbr": [1, 2], "family": ["A", "B"], "city": ["Q"], "state": ["P"],
            "store_type": ["D"], "cluster": [3]}
    frames = []
    for sid in range(n_series):
        f = pd.DataFrame({"series_id": sid, "date": dates})
        for c, vals in cats.items():
            f[c] = vals[sid % len(vals)]
        for c in direct.KNOWN_FEATURES:
            if c not in cats:
                f[c] = rng.random(n_days).astype("float32")
        f[direct.TARGET] = np.log1p(rng.poisson(5, n_days)).astype("float32")
        frames.append(f)
    full = pd.concat(frames, ignore_index=True)
    for c, vals in cats.items():
        full[c] = pd.Categorical(full[c], categories=sorted(vals))
    last = dates[-16]
    train = full[full["date"] < last].copy()
    train["is_val"] = train["date"].ge(last - pd.Timedelta(days=16)).astype("int8")
    test = full[full["date"] >= last].drop(columns=direct.TARGET).copy()
    test["id"] = np.arange(len(test))[::-1]
    test["is_zero_series"] = np.int8(0)
    return direct.Panel(train.reset_index(drop=True), test.reset_index(drop=True))


class DirectFeatureTests(unittest.TestCase):
    def test_features_ignore_sales_after_origin(self):
        panel = _panel()
        j = 450
        masked = panel.Y.copy()
        masked[:, j + 1:] = np.nan
        a = direct.origin_features(panel.Y, panel.P, j, panel.store, panel.family)
        b = direct.origin_features(masked, panel.P, j, panel.store, panel.family)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        for h in range(1, 17):
            a = direct.horizon_features(panel.Y, j, h)
            b = direct.horizon_features(masked, j, h)
            for k in a:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{k} h={h}")

    def test_values_against_direct_lookup(self):
        panel = _panel()
        j, h = 460, 9
        of = direct.origin_features(panel.Y, panel.P, j, panel.store, panel.family)
        np.testing.assert_allclose(of["o_mean_7"], panel.Y[:, j - 6:j + 1].mean(axis=1), rtol=1e-6)
        hf = direct.horizon_features(panel.Y, j, h)
        # target day j+9: same weekday 14, 21, 28, 35 days earlier -> all <= j
        idx = [j + h - 7 * m for m in (2, 3, 4, 5)]
        np.testing.assert_allclose(hf["dw_mean_4"], panel.Y[:, idx].mean(axis=1), rtol=1e-6)
        np.testing.assert_array_equal(hf["yr_lag_364"], panel.Y[:, j + h - 364])

    def test_rows_respect_cutoff_and_order(self):
        panel = _panel()
        s = panel.index(panel.dates[-32])
        config = {**direct.DEFAULT_CONFIG, "history_days": 30}
        tr = direct.build_rows(panel, direct.train_origins(panel, s, config), range(1, 17),
                               last_target=s - 1)
        self.assertTrue((tr["date"] < panel.dates[s]).all())
        origin_dates = panel.dates[tr["origin"].to_numpy()]
        np.testing.assert_array_equal((tr["date"] - origin_dates).dt.days, tr["h"].astype(int))
        ev = direct.build_rows(panel, [s - 1], range(1, 17), need_label=False)
        self.assertEqual(len(ev), panel.n_series * 16)
        pd.testing.assert_frame_equal(
            ev[["series_id", "date"]],
            ev[["series_id", "date"]].sort_values(["series_id", "date"]).reset_index(drop=True))


if __name__ == "__main__":
    unittest.main()
