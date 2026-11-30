"""CART classification with Gini impurity, implemented with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np


@dataclass
class Node:
    n_samples: int
    proba: np.ndarray
    feature_idx: int | None = None
    split_kind: str | None = None
    threshold: float | None = None
    categories_left: frozenset | None = None
    missing_go_left: bool = False
    left: Node | None = None
    right: Node | None = None


def _is_missing(value):
    return value is None or (
        isinstance(value, (float, np.floating)) and np.isnan(value)
    )


def _gini(counts):
    totals = counts.sum(axis=-1, keepdims=True)
    probabilities = counts / np.maximum(totals, 1)
    return 1.0 - np.square(probabilities).sum(axis=-1)


def _split_cost(left_counts, right_counts, min_samples_leaf):
    n_left = left_counts.sum(axis=-1)
    n_right = right_counts.sum(axis=-1)
    cost = n_left * _gini(left_counts) + n_right * _gini(right_counts)
    valid = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    return np.where(valid, cost, np.inf)


class DecisionTreeScratch:
    """Binary splits for classification with two or more classes.

    Categorical columns are specified by position and contain hashable scalar
    values. None and NaN are missing. Unseen categories go to the right.
    Categorical partition search is exhaustive through eight known categories.
    Above that, candidates are prefixes ordered by each class's frequency.
    """

    def __init__(
        self,
        *,
        criterion="gini",
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        categorical_features=(),
    ):
        if criterion != "gini":
            raise ValueError("CART uses criterion='gini'")
        for value, minimum, name in (
            (max_depth, 0, "max_depth"),
            (min_samples_split, 2, "min_samples_split"),
            (min_samples_leaf, 1, "min_samples_leaf"),
        ):
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.categorical_features = tuple(categorical_features)

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y, dtype=object)
        if X.ndim != 2 or X.shape[1] == 0 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError("Expected nonempty 2D X and matching 1D y")
        if any(_is_missing(label) for label in y):
            raise ValueError("Training labels cannot be missing")
        if any(
            not isinstance(i, Integral) or not 0 <= i < X.shape[1]
            for i in self.categorical_features
        ):
            raise ValueError("Invalid categorical feature index")

        X = self._convert_numeric_columns(X)
        classes, encoded = np.unique(np.asarray(y.tolist()), return_inverse=True)
        indicators = np.zeros((len(y), len(classes)), dtype=np.int64)
        indicators[np.arange(len(y)), encoded] = 1
        root = self._grow(X, indicators, depth=0)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.root_ = root
        return self

    def _convert_numeric_columns(self, X):
        # Use the same conversion at fit and predict time.
        X = X.copy()
        for feature in range(X.shape[1]):
            if feature not in self.categorical_features:
                column = X[:, feature].astype(float)
                if np.isinf(column).any():
                    raise ValueError("Numeric features cannot contain infinity")
                X[:, feature] = column

        return X

    def _grow(self, X, indicators, depth):
        counts = indicators.sum(axis=0)
        n_samples = len(X)
        node = Node(n_samples=n_samples, proba=counts / n_samples)
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
            or np.count_nonzero(counts) == 1
        ):
            return node

        best_gain = 1e-12
        best_mask = None
        parent_impurity = _gini(counts)
        for feature, column in enumerate(X.T):
            categorical = feature in self.categorical_features
            missing = np.fromiter(map(_is_missing, column), dtype=bool, count=n_samples)
            known = column[~missing]
            known_labels = indicators[~missing]
            missing_counts = counts - known_labels.sum(axis=0)

            if categorical:
                options, left_counts = self._categorical_candidates(known, known_labels)
            else:
                options, left_counts = self._numeric_candidates(known, known_labels)

            # Candidate zero tests whether missingness alone is informative.
            left_counts = np.vstack((np.zeros_like(counts), left_counts))
            left_if_missing_right = left_counts
            left_if_missing_left = left_counts + missing_counts
            costs = np.column_stack((
                _split_cost(left_if_missing_right, counts - left_if_missing_right, self.min_samples_leaf),
                _split_cost(left_if_missing_left, counts - left_if_missing_left, self.min_samples_leaf),
            ))
            candidate, direction = np.unravel_index(costs.argmin(), costs.shape)
            gain = parent_impurity - costs[candidate, direction] / n_samples
            if gain <= best_gain:
                continue

            best_gain = gain
            node.feature_idx = feature
            node.threshold = None
            node.categories_left = None
            node.missing_go_left = bool(direction)
            best_mask = missing.copy() if direction else np.zeros(n_samples, dtype=bool)

            if candidate == 0:
                node.split_kind = "missing"
                continue

            node.split_kind = "categorical" if categorical else "numeric"
            option = options[candidate - 1]
            if categorical:
                categories, size = option
                node.categories_left = frozenset(categories[:size])
                best_mask[~missing] = [value in node.categories_left for value in known]
            else:
                node.threshold = option
                best_mask[~missing] = known.astype(float) <= option

            if not missing.any():
                node.missing_go_left = 2 * best_mask.sum() >= n_samples

        if best_mask is not None:
            node.left = self._grow(X[best_mask], indicators[best_mask], depth + 1)
            node.right = self._grow(X[~best_mask], indicators[~best_mask], depth + 1)
        return node

    @staticmethod
    def _numeric_candidates(values, indicators):
        values = values.astype(float)
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        boundaries = np.flatnonzero(sorted_values[:-1] < sorted_values[1:])
        lower = sorted_values[boundaries]
        upper = sorted_values[boundaries + 1]
        midpoint = lower / 2 + upper / 2
        # Adjacent floats can round a midpoint up to the right endpoint.
        thresholds = np.where((midpoint >= lower) & (midpoint < upper), midpoint, lower)
        counts = np.cumsum(indicators[order], axis=0)[boundaries]
        return thresholds, counts

    @staticmethod
    def _categorical_candidates(values, indicators):
        category_indices = {}
        codes = [category_indices.setdefault(value, len(category_indices)) for value in values]
        categories = tuple(category_indices)
        counts = np.zeros((len(categories), indicators.shape[1]), dtype=np.int64)
        np.add.at(counts, np.asarray(codes, dtype=int), indicators)

        if len(categories) <= 8:
            # Include category zero on the left to avoid mirrored partitions.
            subsets = [
                (0, *rest)
                for size in range(len(categories) - 1)
                for rest in combinations(range(1, len(categories)), size)
            ]
            options = [
                (tuple(categories[i] for i in subset), len(subset)) for subset in subsets
            ]
            left_counts = np.array([counts[list(subset)].sum(axis=0) for subset in subsets])
            return options, left_counts.reshape((-1, indicators.shape[1]))

        # Share each ordering across its prefixes and only build the winning set.
        rates = counts / counts.sum(axis=1, keepdims=True)
        options = []
        prefix_counts = []
        for order in np.argsort(rates, axis=0, kind="stable").T:
            ordered_categories = tuple(categories[i] for i in order)
            options.extend((ordered_categories, size) for size in range(1, len(categories)))
            prefix_counts.append(np.cumsum(counts[order], axis=0)[:-1])
        return options, np.concatenate(prefix_counts, axis=0)

    def predict_proba(self, X):
        """Return one column of leaf probabilities per entry in classes_."""
        if not hasattr(self, "root_"):
            raise RuntimeError("Call fit before predict_proba")
        X = np.asarray(X, dtype=object)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same feature columns as the training data")

        X = self._convert_numeric_columns(X)
        result = np.empty((len(X), len(self.classes_)), dtype=float)
        for i, row in enumerate(X):
            node = self.root_
            while node.feature_idx is not None:
                value = row[node.feature_idx]
                if node.split_kind == "missing":
                    go_left = _is_missing(value)
                elif _is_missing(value):
                    go_left = node.missing_go_left
                elif node.split_kind == "categorical":
                    go_left = value in node.categories_left
                else:
                    go_left = float(value) <= node.threshold
                node = node.left if go_left else node.right
            result[i] = node.proba
        return result

    def predict(self, X):
        """Return the most frequent training class in each predicted leaf."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
