import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mumbai_malaria.mechanistic import r0, simulate


class MechanisticTests(unittest.TestCase):
    def test_basic_reproduction_numbers(self):
        self.assertAlmostEqual(r0("sir", {"beta": .3, "gamma": .1}), 3.0)
        self.assertAlmostEqual(r0("seir", {"beta": .3, "sigma": .2, "gamma": .1}), 3.0)
        p = {"a": .3, "b": .3, "c": .2, "r": .1, "mu": .1, "m": 10}
        self.assertAlmostEqual(r0("ross_macdonald", p), np.sqrt(5.4))

    def test_trajectories_are_finite_and_nonnegative(self):
        t = np.arange(10, dtype=float)
        sir = simulate("sir", {"beta": .3, "gamma": .1}, t, [999, 1, 0])
        seir = simulate("seir", {"beta": .3, "sigma": .2, "gamma": .1}, t, [998, 1, 1, 0])
        self.assertTrue(np.isfinite(sir).all() and (sir >= 0).all())
        self.assertTrue(np.isfinite(seir).all() and (seir >= 0).all())
        self.assertEqual(sir.shape, (10, 3))
        self.assertEqual(seir.shape, (10, 4))


if __name__ == "__main__":
    unittest.main()

