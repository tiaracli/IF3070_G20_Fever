"""Uji dtl_tools pada CART dtl.py. Jalankan dari root repo:

    python -m unittest tests.test_dtl_tools -v

scikit-learn hanya dipakai di uji ini (dataset breast_cancer dan pembanding),
bukan di kode from scratch.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.dtl import DecisionTreeScratch
from src.dtl_tools import (apply_tree, assign_missing_directions, count_nodes,
                           dumps_model, export_dot, export_graph, from_sklearn,
                           iter_nodes, load_model, missing_report, models_equal,
                           predict_proba_tree, save_model, select_nodes,
                           trees_equal)
from src.dtl_tools.tree_io import model_from_dict, model_to_dict
from src.dtl_tools.tree_viz import split_text

PARAMS = dict(max_depth=5, min_samples_split=8, min_samples_leaf=4)
MISSING_RATE = 0.10
SEED = 42


def breast_cancer_with_nulls(rate=MISSING_RATE, seed=SEED):
    """breast_cancer + null acak (MCAR) di train dan validasi."""
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    X_tr, X_val = X_tr.copy(), X_val.copy()
    X_tr[rng.random(X_tr.shape) < rate] = np.nan
    X_val[rng.random(X_val.shape) < rate] = np.nan
    return X_tr, X_val, y_tr, y_val


class TestNullBreastCancer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_tr, cls.X_val, cls.y_tr, cls.y_val = breast_cancer_with_nulls()
        cls.model = DecisionTreeScratch(**PARAMS).fit(cls.X_tr, cls.y_tr)

    def test_data_really_has_nulls(self):
        self.assertGreater(np.isnan(self.X_tr).mean(), 0.09)
        self.assertGreater(np.isnan(self.X_val).mean(), 0.09)

    def test_model_quality_close_to_sklearn(self):
        ours = self.model.predict_proba(self.X_val)[:, 1]
        sk = DecisionTreeClassifier(criterion="gini", random_state=SEED, **PARAMS)
        sk.fit(self.X_tr, self.y_tr)
        auc_ours = roc_auc_score(self.y_val, ours)
        auc_sk = roc_auc_score(self.y_val, sk.predict_proba(self.X_val)[:, 1])
        print(f"\n  breast_cancer + {MISSING_RATE:.0%} null: AUC CART scratch={auc_ours:.4f}, "
              f"sklearn={auc_sk:.4f}")
        self.assertGreater(auc_ours, 0.90)
        self.assertLess(abs(auc_ours - auc_sk), 0.05)

    def test_null_rows_reach_a_leaf_and_proba_is_valid(self):
        all_null = np.full((1, self.X_val.shape[1]), np.nan)
        proba = self.model.predict_proba(np.vstack([self.X_val, all_null]))
        self.assertFalse(np.isnan(proba).any())
        np.testing.assert_allclose(proba.sum(axis=1), 1)

    def test_all_null_row_follows_missing_go_left(self):
        node = self.model.root_
        while node.feature_idx is not None:
            node = node.left if (node.split_kind == "missing" or node.missing_go_left) else node.right
        all_null = np.full((1, self.X_val.shape[1]), np.nan)
        np.testing.assert_array_equal(self.model.predict_proba(all_null)[0], node.proba)

    def test_apply_tree_matches_model_predict(self):
        np.testing.assert_array_equal(predict_proba_tree(self.model, self.X_val),
                                      self.model.predict_proba(self.X_val))
        leaves = apply_tree(self.model, self.X_tr)
        n_per_leaf = {}
        for leaf in leaves:
            n_per_leaf[id(leaf)] = n_per_leaf.get(id(leaf), 0) + 1
        # rute data latih (termasuk null) sampai ke daun yang sama dengan saat fit
        for node in iter_nodes(self.model.root_):
            if node.feature_idx is None:
                self.assertEqual(n_per_leaf.get(id(node), 0), node.n_samples)

    def test_stored_directions_follow_the_impurity_rule(self):
        rows = missing_report(self.model, self.X_tr, self.y_tr)
        self.assertTrue(any(r["n_null"] > 0 for r in rows))
        self.assertTrue(all(r["cocok"] for r in rows), [r for r in rows if not r["cocok"]])

    def test_assign_missing_directions_reproduces_cart(self):
        copy = model_from_dict(model_to_dict(self.model))
        for node in iter_nodes(copy.root_):
            if node.split_kind in ("numeric", "categorical"):
                node.missing_go_left = not node.missing_go_left
        self.assertFalse(trees_equal(copy, self.model))
        assign_missing_directions(copy, self.X_tr, self.y_tr)
        self.assertTrue(trees_equal(copy, self.model))

    def test_save_load_json_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_model(self.model, Path(tmp) / "cart.json", dataset="breast_cancer")
            loaded, meta = load_model(path)
            self.assertEqual(meta, {"dataset": "breast_cancer"})
            self.assertTrue(models_equal(loaded, self.model))
            np.testing.assert_array_equal(loaded.predict_proba(self.X_val),
                                          self.model.predict_proba(self.X_val))
            np.testing.assert_array_equal(loaded.predict(self.X_val), self.model.predict(self.X_val))
            # simpan ulang hasil load -> isi file sama persis
            self.assertEqual(dumps_model(loaded, dataset="breast_cancer"), path.read_text())

    def test_sklearn_tree_converts_and_predicts_the_same(self):
        sk = DecisionTreeClassifier(criterion="gini", random_state=SEED, **PARAMS)
        sk.fit(self.X_tr, self.y_tr)
        converted = from_sklearn(sk)
        X32 = self.X_val.astype(np.float32).astype(float)
        np.testing.assert_array_equal(converted.predict(X32), sk.predict(X32))
        np.testing.assert_allclose(converted.predict_proba(X32), sk.predict_proba(X32))
        loaded = model_from_dict(json.loads(dumps_model(converted)))
        self.assertTrue(models_equal(loaded, converted))


class TestCategoricalAndMissingSplit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 400
        color = rng.choice(["merah", "hijau", "biru", None], size=n, p=[.3, .3, .3, .1])
        size = rng.integers(0, 5, size=n)
        score = rng.normal(size=n)
        score[rng.random(n) < 0.15] = np.nan
        y = ((np.isin(color, ["merah", "biru"]) & (score > -0.5)) | np.isnan(score)).astype(int)
        self.X = np.column_stack([color, size, score]).astype(object)
        self.y = np.where(y == 1, "phishing", "aman")
        self.model = DecisionTreeScratch(max_depth=4, categorical_features=(0, 1)).fit(self.X, self.y)

    def test_tree_uses_categorical_and_missing_splits(self):
        kinds = {node.split_kind for node in iter_nodes(self.model.root_)}
        self.assertIn("categorical", kinds)
        self.assertIn("missing", kinds)

    def test_save_load_identical_with_categories_and_string_classes(self):
        loaded = model_from_dict(json.loads(dumps_model(self.model)))
        self.assertTrue(models_equal(loaded, self.model))
        self.assertEqual(loaded.classes_.dtype, self.model.classes_.dtype)
        np.testing.assert_array_equal(loaded.predict(self.X), self.model.predict(self.X))
        self.assertEqual(dumps_model(loaded), dumps_model(self.model))

    def test_apply_tree_and_report(self):
        np.testing.assert_array_equal(predict_proba_tree(self.model, self.X),
                                      self.model.predict_proba(self.X))
        rows = missing_report(self.model, self.X, self.y)
        self.assertTrue(all(r["cocok"] for r in rows))

    def test_labels(self):
        texts = [split_text(n, ["warna", "ukuran", "skor"]) for n in iter_nodes(self.model.root_)
                 if n.feature_idx is not None]
        self.assertTrue(any(" in {" in t for t in texts))
        self.assertTrue(any(t.endswith("= null") for t in texts))


class TestTopN(unittest.TestCase):
    def test_top_n_counts_and_files(self):
        X, _, y, _ = breast_cancer_with_nulls()
        model = DecisionTreeScratch(**PARAMS).fit(X, y)
        total = count_nodes(model.root_)
        for n in (1, 7, 31, 10_000):
            for strategy in ("bfs", "gain"):
                self.assertEqual(len(select_nodes(model.root_, n, strategy)), min(n, total))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            for n in (7, 31):
                path = Path(tmp) / f"top{n}.png"
                plt.close(export_graph(model, top_n=n, path=path))
                self.assertGreater(path.stat().st_size, 1000)
        self.assertIn("digraph", export_dot(model, top_n=7))


if __name__ == "__main__":
    unittest.main()
