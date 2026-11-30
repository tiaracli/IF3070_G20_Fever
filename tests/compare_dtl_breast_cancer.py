"""Run from the repo root with python -m tests.compare_dtl_breast_cancer."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.dtl import DecisionTreeScratch


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    params = dict(max_depth=5, min_samples_split=8, min_samples_leaf=4)
    models = {
        "CART scratch": DecisionTreeScratch(**params),
        "CART sklearn": DecisionTreeClassifier(criterion="gini", random_state=42, **params),
    }
    positive = 0  # malignant
    print(f"Train: {len(y_train)} | Validation: {len(y_val)} | Positive: malignant")
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)
        assert pred.shape == (len(y_val),)
        assert proba.shape == (len(y_val), 2)
        assert np.all((proba >= 0) & (proba <= 1))
        np.testing.assert_allclose(proba.sum(axis=1), 1)
        np.testing.assert_array_equal(pred, model.classes_[proba.argmax(axis=1)])
        positive_col = np.flatnonzero(model.classes_ == positive).item()
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, pred, average="binary", pos_label=positive, zero_division=0
        )
        print(
            f"{name}: accuracy={accuracy_score(y_val, pred):.4f}, "
            f"precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}, "
            f"roc_auc={roc_auc_score(y_val == positive, proba[:, positive_col]):.4f}"
        )
        print(confusion_matrix(y_val, pred, labels=[1, 0]))


if __name__ == "__main__":
    main()
