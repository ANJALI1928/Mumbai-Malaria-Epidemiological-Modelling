import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mumbai_malaria.model import HierarchicalNB, nb_logpmf

class RegressionTests(unittest.TestCase):
    def test_integer_counts_preserve_fractional_dispersion(self):
        np.testing.assert_allclose(nb_logpmf(np.array([0, 2, 5]), np.array([1., 2., 3.]), 2.5), nb_logpmf(np.array([0., 2., 5.]), np.array([1., 2., 3.]), 2.5))
    def test_nondivisible_thinning(self):
        model = HierarchicalNB(['A', 'B'], 2020, 1)
        fit = model.fit([2,3,4,5], [0,0,1,1], [2020,2021,2020,2021], chains=2, burn=2, draws=9, thin=2, seed=1)
        self.assertEqual(fit.draws.shape, (2,5,6))
        self.assertTrue(np.isfinite(fit.draws).all())
    def test_invalid_thin(self):
        with self.assertRaises(ValueError):
            HierarchicalNB(['A'],2020,1).fit([1],[0],[2020],thin=0)
