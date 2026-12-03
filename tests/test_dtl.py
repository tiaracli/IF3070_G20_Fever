import pickle
import unittest

import numpy as np

from src.dtl import DecisionTreeScratch


class TestCART(unittest.TestCase):
    def test_numeric_threshold_boundary(self):
        model = DecisionTreeScratch(max_depth=1).fit([[1], [2], [3], [4]], [0, 0, 1, 1])
        self.assertEqual(model.root_.threshold, 2.5)
        np.testing.assert_array_equal(model.predict([[2.5], [2.6]]), [0, 1])

    def test_category_subset_and_missing(self):
        model = DecisionTreeScratch(max_depth=1, categorical_features=(0,)).fit(
            [["A"], ["B"], ["C"], ["D"], [None]], [0, 0, 1, 1, 1]
        )
        np.testing.assert_array_equal(
            model.predict([["B"], ["C"], [float("nan")]]), [0, 1, 1]
        )

    def test_many_categories_use_ordered_partitions(self):
        categories = [[f"category-{i}"] for i in range(12)]
        labels = [i % 2 for i in range(len(categories))]
        model = DecisionTreeScratch(max_depth=1, categorical_features=(0,)).fit(
            categories, labels
        )
        np.testing.assert_array_equal(model.predict(categories), labels)

    def test_numeric_missing_direction_is_learned(self):
        for missing_label, goes_left in [(0, True), (1, False)]:
            with self.subTest(missing_label=missing_label):
                model = DecisionTreeScratch(max_depth=1).fit(
                    [[1], [2], [10], [11], [np.nan]], [0, 0, 1, 1, missing_label]
                )
                self.assertEqual(model.root_.missing_go_left, goes_left)
                np.testing.assert_array_equal(model.predict([[None], [2], [10]]), [missing_label, 0, 1])

    def test_numeric_strings_follow_float_conversion_during_prediction(self):
        model = DecisionTreeScratch(max_depth=1).fit(
            [[1], [2], [10], [11], ["nan"]], [0, 0, 1, 1, 0]
        )
        np.testing.assert_array_equal(model.predict([["nan"], [np.nan], ["10"]]), [0, 0, 1])

    def test_missing_label_cannot_be_coerced_to_a_string_class(self):
        with self.assertRaisesRegex(ValueError, "labels cannot be missing"):
            DecisionTreeScratch().fit([[1], [2]], ["a", np.nan])

    def test_missing_alone_can_be_informative(self):
        model = DecisionTreeScratch().fit([[3], [3], [None], [np.nan]], [0, 0, 1, 1])
        np.testing.assert_array_equal(model.predict([[3], [None]]), [0, 1])

    def test_probability_order_leaf_limit_and_serialization(self):
        model = DecisionTreeScratch(min_samples_leaf=3).fit([[1], [2], [3]], [-1, 1, 1])
        restored = pickle.loads(pickle.dumps(model))
        self.assertIsNone(restored.root_.feature_idx)
        np.testing.assert_array_equal(restored.classes_, [-1, 1])
        np.testing.assert_allclose(restored.predict_proba([[9]]), [[1 / 3, 2 / 3]])
        np.testing.assert_array_equal(restored.predict([[9]]), [1])

    def test_mixed_features_predict_after_recursion(self):
        model = DecisionTreeScratch(categorical_features=(1,)).fit(
            [[0, "A"], [0, "B"], [1, "A"], [1, "B"]], [0, 0, 0, 1]
        )
        np.testing.assert_array_equal(model.predict([[0, "B"], [1, "A"], [1, "B"]]), [0, 0, 1])

    def test_class_weight_adjusts_leaf_probabilities_and_predictions(self):
        # 2 benign (class 0) and 1 phishing (class 1) in one leaf:
        # unweighted -> P(1) = 1/3 -> predict 0
        # class_weight={0: 1.0, 1: 3.0} -> weighted P(1) = 3/5 -> predict 1
        X = [[1.0], [1.0], [1.0]]
        y = [0, 0, 1]
        unweighted = DecisionTreeScratch(max_depth=1).fit(X, y)
        weighted = DecisionTreeScratch(max_depth=1, class_weight={0: 1.0, 1: 3.0}).fit(X, y)
        np.testing.assert_allclose(unweighted.predict_proba([[1.0]]), [[2 / 3, 1 / 3]])
        np.testing.assert_array_equal(unweighted.predict([[1.0]]), [0])
        np.testing.assert_allclose(weighted.predict_proba([[1.0]]), [[2 / 5, 3 / 5]])
        np.testing.assert_array_equal(weighted.predict([[1.0]]), [1])

    def test_class_weight_balanced_and_validation(self):
        X = [[0.0], [0.0], [0.0], [1.0]]
        y = [0, 0, 0, 1]
        balanced = DecisionTreeScratch(max_depth=0, class_weight="balanced").fit(X, y)
        np.testing.assert_allclose(balanced.predict_proba([[0.0]]), [[0.5, 0.5]])
        with self.assertRaisesRegex(ValueError, "class_weight"):
            DecisionTreeScratch(class_weight="invalid")
        with self.assertRaisesRegex(ValueError, "positive finite"):
            DecisionTreeScratch(class_weight={0: 1.0, 1: 0.0}).fit(X, y)

    def test_leaf_smoothing_m_estimate_and_validation(self):
        # 2 negative, 6 positive -> prior = [0.25, 0.75]
        # Leaf with [0, 2] (n=2) and m=4 -> (0 + 4*0.25)/6 = 1/6, (2 + 4*0.75)/6 = 5/6
        X = [[0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0]]
        y = [0, 0, 1, 1, 1, 1, 1, 1]
        model = DecisionTreeScratch(max_depth=1, leaf_smoothing=4.0).fit(X, y)
        # Left leaf has 2 class-0 samples: (2 + 4*0.25)/6 = 3/6 = 0.5, (0 + 4*0.75)/6 = 3/6 = 0.5
        # Right leaf has 6 class-1 samples: (0 + 4*0.25)/10 = 0.1, (6 + 4*0.75)/10 = 0.9
        np.testing.assert_allclose(model.predict_proba([[0.0], [1.0]]), [[0.5, 0.5], [0.1, 0.9]])
        with self.assertRaisesRegex(ValueError, "leaf_smoothing"):
            DecisionTreeScratch(leaf_smoothing=-1.0)

    def test_entropy_criterion_splits_cleanly(self):
        model = DecisionTreeScratch(criterion="entropy", max_depth=1).fit(
            [[1], [2], [3], [4]], [0, 0, 1, 1]
        )
        self.assertEqual(model.root_.threshold, 2.5)
        np.testing.assert_array_equal(model.predict([[2.0], [3.5]]), [0, 1])
        with self.assertRaisesRegex(ValueError, "criterion"):
            DecisionTreeScratch(criterion="unknown")
