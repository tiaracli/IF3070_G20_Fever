"""Compare phishing classifiers on the canonical team validation split."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .preprocessing.prep_klasifikasi import ID_COL, TARGET_COL, stratified_split
from .validate_dtl_phishing import PHISHING_LABEL, SEED, VAL_SIZE, write_roc


def read_csv(path):
    return pd.read_csv(path, dtype={ID_COL: str}, keep_default_na=False)


def index_by_id(frame):
    ids = frame[ID_COL]
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError("blank id")
    if ids.duplicated().any():
        raise ValueError("duplicate id")
    return frame.set_index(ID_COL)


def binary_values(series):
    values = pd.to_numeric(series, errors="coerce")
    if not values.isin([0, 1]).all():
        raise ValueError(f"{series.name} must contain only 0 or 1")
    return values.to_numpy(dtype=int)


def align_predictions(frame, holdout, prediction_col, score_col):
    """Check holdout membership and targets before returning ordered arrays."""
    required = {ID_COL, TARGET_COL, prediction_col, score_col}
    if missing := required.difference(frame.columns):
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    indexed = index_by_id(frame)
    missing_ids = holdout.index.difference(indexed.index)
    extra_ids = indexed.index.difference(holdout.index)
    if len(missing_ids) or len(extra_ids):
        raise ValueError(
            f"ID set does not match holdout: {len(missing_ids)} missing, {len(extra_ids)} extra"
        )

    aligned = indexed.reindex(holdout.index)
    if not np.array_equal(binary_values(aligned[TARGET_COL]), holdout.to_numpy()):
        raise ValueError("target does not match holdout labels by id")

    predictions = binary_values(aligned[prediction_col])
    scores = pd.to_numeric(aligned[score_col], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError(f"{score_col} must contain finite probabilities in [0, 1]")
    return predictions, scores


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("train-csv", "cart-csv", "knn-csv", "output-dir"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--naive-bayes-csv", type=Path)
    args = parser.parse_args()

    try:
        training = read_csv(args.train_csv)
        if missing := {ID_COL, TARGET_COL}.difference(training.columns):
            raise ValueError(f"training CSV missing columns: {', '.join(sorted(missing))}")
        index_by_id(training)
        training[TARGET_COL] = binary_values(training[TARGET_COL])
        _, validation = stratified_split(training, val_size=VAL_SIZE, seed=SEED)
        holdout = validation.set_index(ID_COL)[TARGET_COL]
        if set(holdout) != {0, 1}:
            raise ValueError("validation split must contain both classes")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    labels = holdout.to_numpy()
    rows = []
    results = {}
    for name, path, prediction_col, score_col in (
        ("CART scratch", args.cart_csv, "scratch_prediction", "scratch_phishing_score"),
        ("KNN", args.knn_csv, "prediction", "phishing_score"),
        ("Naive Bayes", args.naive_bayes_csv, "prediction", "phishing_score"),
    ):
        if path is None:
            continue
        try:
            predictions, scores = align_predictions(
                read_csv(path), holdout, prediction_col, score_col
            )
        except (OSError, ValueError) as error:
            parser.error(f"{name}: {error}")

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", pos_label=PHISHING_LABEL, zero_division=0
        )
        rows.append({
            "model": name,
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc_score(labels == PHISHING_LABEL, scores),
        })
        results[name] = scores

    metrics = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False, float_format="%.6f")
    write_roc(args.output_dir, results, labels == PHISHING_LABEL)
    print(f"Validated {len(labels)} holdout rows (seed={SEED}, holdout={VAL_SIZE:.0%})")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
