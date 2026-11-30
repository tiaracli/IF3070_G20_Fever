import unittest

import pandas as pd

from src.compare_phishing_models import align_predictions


class TestPhishingComparison(unittest.TestCase):
    def setUp(self):
        self.holdout = pd.Series([0, 1], index=pd.Index(["001", "002"], name="id"))
        self.predictions = pd.DataFrame({
            "id": ["002", "001"], "target": [1, 0],
            "prediction": [1, 0], "phishing_score": [0.9, 0.1],
        })

    def test_aligns_out_of_order_ids(self):
        labels, scores = align_predictions(
            self.predictions, self.holdout, "prediction", "phishing_score"
        )
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(scores.tolist(), [0.1, 0.9])

    def test_rejects_wrong_id_even_with_same_row_count(self):
        self.predictions.loc[0, "id"] = "003"
        with self.assertRaisesRegex(ValueError, "holdout"):
            align_predictions(self.predictions, self.holdout, "prediction", "phishing_score")

    def test_rejects_duplicate_ids(self):
        self.predictions.loc[0, "id"] = "001"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            align_predictions(self.predictions, self.holdout, "prediction", "phishing_score")

    def test_rejects_mismatched_labels(self):
        self.predictions.loc[0, "target"] = 0
        with self.assertRaisesRegex(ValueError, "target"):
            align_predictions(self.predictions, self.holdout, "prediction", "phishing_score")

    def test_rejects_invalid_scores_and_predictions(self):
        for column, value in [("phishing_score", float("inf")), ("prediction", 2)]:
            with self.subTest(column=column):
                original = self.predictions.copy()
                original.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, column):
                    align_predictions(original, self.holdout, "prediction", "phishing_score")
