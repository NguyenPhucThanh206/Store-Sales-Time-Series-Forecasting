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


if __name__ == "__main__":
    unittest.main()
