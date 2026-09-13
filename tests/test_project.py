import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from mumbai_malaria.model import _gammaln, nb_logpmf
from mumbai_malaria.mechanistic import SPECS
from run_analysis import load_data


class DataTests(unittest.TestCase):
    def test_shape_and_years(self):
        wards, years, matrix = load_data()
        self.assertEqual(len(set(wards)), 24)
        self.assertEqual(matrix.shape, (24, 12))
        np.testing.assert_array_equal(years, np.arange(2012, 2024))

    def test_transcription_control_totals(self):
        wards, years, matrix = load_data()
        totals = dict(zip(years, matrix.sum(axis=0)))
        self.assertEqual(totals[2012], 7239)
        self.assertEqual(totals[2021], 3609)
        self.assertEqual(totals[2022], 4803)
        self.assertEqual(totals[2023], 2063)

    def test_published_anomaly_is_preserved(self):
        wards, years, matrix = load_data()
        self.assertEqual(matrix[wards.index("A"), list(years).index(2022)], 2382)


class DistributionTests(unittest.TestCase):
    def test_gammaln_known_values(self):
        got = _gammaln(np.array([1.0, 2.0, 5.0]))
        np.testing.assert_allclose(got, [0.0, 0.0, np.log(24.0)], atol=1e-10)

    def test_nb_logpmf_finite(self):
        got = nb_logpmf(np.array([0.0, 5.0, 100.0]), np.array([1.0, 5.0, 80.0]), 3.0)
        self.assertTrue(np.isfinite(got).all())

    def test_compartment_conservation(self):
        for spec in SPECS[:2]:
            _, states = spec.expected(spec.truth)
            np.testing.assert_allclose(states.sum(axis=1), 1.0, atol=2e-8)

    def test_r0_definitions(self):
        self.assertAlmostEqual(SPECS[0].r0(SPECS[0].truth), 3.0)
        self.assertAlmostEqual(SPECS[1].r0(SPECS[1].truth), 4.8)
        self.assertAlmostEqual(SPECS[2].r0(SPECS[2].truth), 6.72)


if __name__ == "__main__":
    unittest.main()
