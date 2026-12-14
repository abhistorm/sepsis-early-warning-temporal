import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import VITALS, generate_cohort, split_by_patient
from src.features import (HORIZON, build_dataset, feature_names,
                          patient_features, shock_index)


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = generate_cohort(n_patients=300, seed=11)

    def test_shapes(self):
        self.assertEqual(self.cohort.series.shape, (300, 48, len(VITALS)))
        self.assertEqual(self.cohort.onset.shape, (300,))

    def test_deterministic_seed(self):
        again = generate_cohort(n_patients=300, seed=11)
        np.testing.assert_array_equal(self.cohort.series, again.series)

    def test_different_seed_differs(self):
        other = generate_cohort(n_patients=300, seed=12)
        self.assertFalse(np.allclose(self.cohort.series, other.series))

    def test_sepsis_fraction(self):
        self.assertAlmostEqual(self.cohort.is_sepsis.mean(), 0.30, delta=0.02)

    def test_onset_range(self):
        onsets = self.cohort.onset[self.cohort.is_sepsis]
        self.assertTrue(((onsets >= 20) & (onsets <= 43)).all())

    def test_vitals_in_physiological_bounds(self):
        s = self.cohort.series
        self.assertTrue((s[:, :, VITALS.index("spo2")] <= 100).all())
        self.assertTrue((s[:, :, VITALS.index("hr")] > 30).all())
        self.assertTrue(np.isfinite(s).all())

    def test_sepsis_patients_deteriorate(self):
        hr = VITALS.index("hr")
        sep, ctl = self.cohort.is_sepsis, ~self.cohort.is_sepsis
        late_sep = np.mean([self.cohort.series[p, o - 1, hr]
                            for p, o in enumerate(self.cohort.onset) if o > 0])
        self.assertGreater(late_sep, self.cohort.series[ctl, -6:, hr].mean() + 8)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            generate_cohort(n_patients=5)
        with self.assertRaises(ValueError):
            generate_cohort(sepsis_fraction=1.5)

    def test_split_by_patient_disjoint_and_complete(self):
        tr, va, te = split_by_patient(self.cohort)
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(tr) + len(va) + len(te), 300)

    def test_split_is_stratified(self):
        tr, va, te = split_by_patient(self.cohort)
        for idx in (tr, va, te):
            self.assertAlmostEqual(self.cohort.is_sepsis[idx].mean(), 0.30,
                                   delta=0.05)


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = generate_cohort(n_patients=200, seed=5)
        cls.X, cls.y, cls.meta = build_dataset(
            cls.cohort, np.arange(200))

    def test_feature_count_matches_names(self):
        self.assertEqual(self.X.shape[1], len(feature_names()))
        self.assertEqual(self.X.shape[1], 47)

    def test_no_nan_features(self):
        self.assertTrue(np.isfinite(self.X).all())

    def test_labels_only_within_horizon(self):
        for (_, t, onset), label in zip(self.meta, self.y):
            if label == 1:
                self.assertTrue(0 < onset - t <= HORIZON)
            if onset > 0 and 0 < onset - t <= HORIZON:
                self.assertEqual(label, 1)

    def test_no_post_onset_samples(self):
        for _, t, onset in self.meta:
            if onset > 0:
                self.assertLess(t, onset)

    def test_controls_never_positive(self):
        self.assertEqual(self.y[self.meta[:, 2] < 0].sum(), 0)

    def test_positive_rate_plausible(self):
        self.assertTrue(0.02 < self.y.mean() < 0.12)

    def test_shock_index_definition(self):
        traj = self.cohort.series[0]
        si = shock_index(traj)
        expected = traj[:, 0] / traj[:, 1]
        np.testing.assert_allclose(si, expected)

    def test_patient_features_uses_only_past(self):
        traj = self.cohort.series[0].copy()
        before = patient_features(traj, 20, 60.0, 1.0)
        traj[21:] += 1000.0          # corrupt the future
        after = patient_features(traj, 20, 60.0, 1.0)
        np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()


class TestVectorisedBlock(unittest.TestCase):
    def test_block_matches_patient_features(self):
        cohort = generate_cohort(n_patients=30, seed=21)
        X, y, meta = build_dataset(cohort, np.array([0, 1, 2]))
        for row, (p, t, onset) in zip(X[:25], meta[:25]):
            expected = patient_features(cohort.series[p], int(t),
                                        cohort.age[p], cohort.comorbidity[p])
            np.testing.assert_allclose(row, expected, rtol=1e-10, atol=1e-10)
