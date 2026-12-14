import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline import news2_style_score
from src.data import VITALS
from src.metrics import (calibration_table, confusion_at, lead_times,
                         pr_auc, roc_auc, threshold_for_specificity)
from src.model import MLPClassifier, PlattCalibrator, Standardizer, sigmoid


def vitals_row(hr=75, sbp=125, map_=88, temp=36.9, rr=15, spo2=98,
               lactate=1.0, wbc=7.0):
    row = dict(zip(VITALS, [hr, sbp, map_, temp, rr, spo2, lactate, wbc]))
    return np.array([row[v] for v in VITALS], dtype=float)


class TestBaseline(unittest.TestCase):
    def test_healthy_patient_scores_zero(self):
        self.assertEqual(news2_style_score(vitals_row()), 0)

    def test_very_sick_patient_scores_high(self):
        score = news2_style_score(vitals_row(hr=135, sbp=85, temp=39.5,
                                             rr=28, spo2=90))
        self.assertGreaterEqual(score, 12)

    def test_score_monotonic_in_hr(self):
        scores = [news2_style_score(vitals_row(hr=h))
                  for h in (70, 95, 115, 140)]
        self.assertEqual(scores, sorted(scores))

    def test_batch_shape(self):
        rows = np.stack([vitals_row(), vitals_row(hr=140)])
        self.assertEqual(news2_style_score(rows).shape, (2,))


class TestMetrics(unittest.TestCase):
    def test_roc_auc_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_roc_auc_ties(self):
        y = np.array([0, 1])
        self.assertEqual(roc_auc(y, np.array([0.5, 0.5])), 0.5)

    def test_pr_auc_perfect(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)

    def test_metrics_reject_single_class(self):
        with self.assertRaises(ValueError):
            roc_auc(np.ones(4), np.arange(4.0))

    def test_confusion_counts(self):
        c = confusion_at(np.array([0, 0, 1, 1]),
                         np.array([0.1, 0.9, 0.8, 0.2]), 0.5)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (1, 1, 1, 1))
        self.assertEqual(c["sensitivity"], 0.5)

    def test_threshold_for_specificity(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 1000 + [1] * 100)
        s = np.concatenate([rng.normal(0, 1, 1000), rng.normal(2, 1, 100)])
        th = threshold_for_specificity(y, s, 0.90)
        self.assertGreaterEqual(confusion_at(y, s, th)["specificity"], 0.90)

    def test_calibration_table_counts(self):
        rng = np.random.default_rng(1)
        p = rng.random(500)
        y = (rng.random(500) < p).astype(int)
        table = calibration_table(y, p)
        self.assertEqual(sum(r["n"] for r in table), 500)

    def test_lead_times(self):
        meta = np.array([[0, 10, 20], [0, 15, 20], [0, 16, 20],
                         [1, 10, 18], [1, 17, 18]])
        scores = np.array([0.1, 0.9, 0.9, 0.1, 0.2])
        out = lead_times(meta, scores, 0.5)
        self.assertEqual(out["detected_before_onset"], 1)
        self.assertEqual(out["median_lead_hours"], 5.0)


class TestModel(unittest.TestCase):
    def test_sigmoid_bounds(self):
        out = sigmoid(np.array([-100.0, 0.0, 100.0]))
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        self.assertAlmostEqual(out[1], 0.5)

    def test_standardizer(self):
        X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
        Z = Standardizer().fit_transform(X)
        np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)

    def test_mlp_learns_separable_problem(self):
        rng = np.random.default_rng(2)
        X0 = rng.normal(-1.5, 0.7, (300, 6))
        X1 = rng.normal(1.5, 0.7, (300, 6))
        X = np.vstack([X0, X1]); y = np.array([0] * 300 + [1] * 300)
        model = MLPClassifier(input_dim=6, hidden=(16, 8), seed=3)
        model.fit(X, y, epochs=40, batch_size=64)
        acc = ((model.predict_proba(X) >= 0.5).astype(int) == y).mean()
        self.assertGreater(acc, 0.95)

    def test_mlp_probabilities_in_range(self):
        model = MLPClassifier(input_dim=4)
        p = model.predict_proba(np.random.default_rng(0).normal(size=(20, 4)))
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_mlp_gradient_matches_numerical(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(12, 5)); y = (rng.random(12) > 0.5).astype(float)
        model = MLPClassifier(input_dim=5, hidden=(7, 5), seed=9,
                              weight_decay=0.0)
        _, gW, _ = model._gradients(X, y, 1.0)
        eps = 1e-6
        model.W[0][0, 0] += eps
        loss_plus, _, _ = model._gradients(X, y, 1.0)
        model.W[0][0, 0] -= 2 * eps
        loss_minus, _, _ = model._gradients(X, y, 1.0)
        numeric = (loss_plus - loss_minus) / (2 * eps)
        self.assertAlmostEqual(numeric, gW[0][0, 0], delta=1e-5)

    def test_platt_calibrator_monotonic(self):
        rng = np.random.default_rng(6)
        scores = rng.integers(0, 12, 800).astype(float)
        y = (rng.random(800) < sigmoid(0.6 * scores - 3)).astype(int)
        cal = PlattCalibrator().fit(scores, y)
        probs = cal.predict_proba(np.arange(12.0))
        self.assertTrue((np.diff(probs) > 0).all())


if __name__ == "__main__":
    unittest.main()
