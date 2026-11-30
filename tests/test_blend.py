import unittest

import numpy as np

from src.ensemble.blend import optimize_weights, shrink_weights


class BlendWeightTests(unittest.TestCase):
    def test_weights_find_better_source_and_respect_bounds(self):
        rng = np.random.default_rng(0)
        y = rng.random(5000)
        good = y + rng.normal(0, 0.1, y.size)
        bad = y + rng.normal(0, 0.5, y.size)
        w = optimize_weights(np.stack([good, bad]), y)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertGreater(w[0], 0.9)
        w = optimize_weights(np.stack([good, bad]), y, lower=[0, 0.5])
        self.assertGreaterEqual(w[1], 0.5 - 1e-6)
        s = shrink_weights(w, 0.5, lower=[0, 0.5])
        self.assertAlmostEqual(s.sum(), 1)
        self.assertGreaterEqual(s[1], 0.5 - 1e-6)


class LoadSourcesTests(unittest.TestCase):
    def test_fallback_order_val_only_and_gru_shape(self):
        import tempfile
        from pathlib import Path
        from src.ensemble.blend import N_TEST, N_VAL, load_sources
        sources = {"cat": [("v_v2.npy", "t_v2.npy"), ("v_v1.npy", "t_v1.npy")],
                   "lgb": [("v_l.npy", "t_l.npy")],
                   "gru": [("v_g.npy", "t_g.npy")]}
        with tempfile.TemporaryDirectory() as tmp:
            val, test = Path(tmp) / "val", Path(tmp) / "test"
            val.mkdir(); test.mkdir()
            np.save(val / "v_v2.npy", np.zeros(N_VAL))            # v2 thiếu test -> dùng v1
            np.save(val / "v_v1.npy", np.ones(N_VAL)); np.save(test / "t_v1.npy", np.ones(N_TEST))
            np.save(val / "v_l.npy", np.full(N_VAL, 2.0))         # chỉ có val
            np.save(val / "v_g.npy", np.full(N_VAL, 3.0))
            np.save(test / "t_g.npy", np.full((1782, 16), 3.0))   # dạng (chuỗi, ngày) của GRU
            blend, val_only, used = load_sources(val, test, gru_fallback=False, sources=sources)
        self.assertEqual(sorted(blend), ["cat", "gru"])
        self.assertEqual(used["cat"], ("v_v1.npy", "t_v1.npy"))
        self.assertEqual(blend["gru"][1].shape, (N_TEST,))
        self.assertEqual(list(val_only), ["lgb"])
        self.assertEqual(used["lgb"], ("v_l.npy", None))


if __name__ == "__main__":
    unittest.main()
