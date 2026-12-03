import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.cost_sensitive_phishing import (
    COST_FN,
    COST_FP,
    THEORETICAL_THRESHOLD,
    best_empirical_threshold,
    evaluate_at_threshold,
    plot_cost_vs_threshold,
    sweep_thresholds,
)


class TestCostSensitivePhishing(unittest.TestCase):
    def test_theoretical_threshold_and_cost_formula(self):
        self.assertAlmostEqual(THEORETICAL_THRESHOLD, 1 / 3)
        labels = np.array([1, 1, 1, 0, 0, 0])
        scores = np.array([0.8, 0.4, 0.2, 0.6, 0.3, 0.1])

        baseline = evaluate_at_threshold("M", "baseline", labels, scores, 0.50)
        # Preds at 0.50: [1, 0, 0, 1, 0, 0] -> FN=2, FP=1 -> cost = 2*2 + 1 = 5
        self.assertEqual(baseline["fn"], 2)
        self.assertEqual(baseline["fp"], 1)
        self.assertEqual(baseline["total_cost"], COST_FN * 2 + COST_FP * 1)

        theoretical = evaluate_at_threshold(
            "M", "theoretical", labels, scores, THEORETICAL_THRESHOLD
        )
        # Preds at 1/3: [1, 1, 0, 1, 0, 0] -> FN=1, FP=1 -> cost = 2*1 + 1 = 3
        self.assertEqual(theoretical["fn"], 1)
        self.assertEqual(theoretical["fp"], 1)
        self.assertEqual(theoretical["total_cost"], 3)
        # ROC-AUC is threshold-invariant.
        self.assertAlmostEqual(baseline["roc_auc"], theoretical["roc_auc"])

    def test_sweep_and_plot_generation(self):
        labels = np.array([1, 1, 1, 0, 0, 0])
        scores = np.array([0.85, 0.42, 0.20, 0.55, 0.30, 0.10])
        sweep_df = sweep_thresholds(labels, scores)
        self.assertEqual(len(sweep_df), 91)  # 0.05 .. 0.95 step 0.01
        best_t = best_empirical_threshold(sweep_df)
        # At t=0.20: FN=0, FP=2 -> cost=2 (beats t=0.35 where FN=1, FP=1 -> cost=3).
        self.assertAlmostEqual(best_t, 0.20)
        self.assertEqual(int(sweep_df["total_cost"].min()), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "cost_curve.png"
            written = plot_cost_vs_threshold({"CART scratch": sweep_df}, plot_path)
            self.assertTrue(written.is_file())
            self.assertGreater(written.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
