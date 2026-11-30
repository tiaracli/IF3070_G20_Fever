"""Compare the scratch CART and sklearn on the team's phishing holdout."""

from argparse import ArgumentParser
from os import environ
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

from .dtl import DecisionTreeScratch
from .preprocessing.prep_klasifikasi import (
    ID_COL,
    TARGET_COL,
    make_preprocessor,
    split_xy,
    stratified_split,
)

SEED = 42
VAL_SIZE = 0.2
PHISHING_LABEL = 1
TREE_PARAMS = {
    "criterion": "gini",
    "max_depth": 5,
    "min_samples_split": 8,
    "min_samples_leaf": 4,
}


def main():
    parser = ArgumentParser(description=__doc__)
    default_csv = Path(environ.get("PHISHING_DATA_DIR", "data")) / "train.csv"
    parser.add_argument("--train-csv", type=Path, default=default_csv)
    args = parser.parse_args()

    if not args.train_csv.is_file():
        parser.error(f"Phishing training CSV not found: {args.train_csv}")

    data = pd.read_csv(args.train_csv, dtype={ID_COL: str})
    if (
        TARGET_COL not in data
        or data[TARGET_COL].isna().any()
        or set(data[TARGET_COL]) != {0, 1}
    ):
        parser.error(f"Expected binary phishing labels 0 and 1 in {TARGET_COL!r}")

    train, validation = stratified_split(data, val_size=VAL_SIZE, seed=SEED)
    X_train_raw, y_train = split_xy(train)
    X_val_raw, y_val = split_xy(validation)
    if np.unique(y_train).size != 2 or np.unique(y_val).size != 2:
        parser.error("Both split partitions must contain both classes")

    preprocessing = make_preprocessor("dtl")
    X_train = preprocessing.fit_transform(X_train_raw, as_numpy=True)
    X_val = preprocessing.transform(X_val_raw, as_numpy=True)

    models = {
        "CART scratch": DecisionTreeScratch(**TREE_PARAMS),
        "CART sklearn": DecisionTreeClassifier(**TREE_PARAMS, random_state=SEED),
    }
    print(f"Train: {len(train)} | Validation: {len(validation)} | Features: {X_train.shape[1]}")
    print(f"Split: stratified {1 - VAL_SIZE:.0%}/{VAL_SIZE:.0%} | Seed: {SEED}")
    print(f"NaN values: train={np.isnan(X_train).sum()}, validation={np.isnan(X_val).sum()}")
    print(f"Parameters: {TREE_PARAMS} | Positive: phishing ({PHISHING_LABEL})")
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        positive_col = np.flatnonzero(model.classes_ == PHISHING_LABEL).item()
        scores = model.predict_proba(X_val)[:, positive_col]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, predictions, average="binary", pos_label=PHISHING_LABEL, zero_division=0
        )
        print(
            f"{name}: accuracy={accuracy_score(y_val, predictions):.4f}, "
            f"precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}, "
            f"roc_auc={roc_auc_score(y_val == PHISHING_LABEL, scores):.4f}"
        )
        print(confusion_matrix(y_val, predictions, labels=[0, PHISHING_LABEL]))


if __name__ == "__main__":
    main()
