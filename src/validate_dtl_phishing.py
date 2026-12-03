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
    roc_curve,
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


def phishing_scores(model, features):
    positive_col = np.flatnonzero(model.classes_ == PHISHING_LABEL).item()
    return model.predict_proba(features)[:, positive_col]


def report_metrics(name, labels, predictions, scores):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=PHISHING_LABEL, zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, PHISHING_LABEL])
    _, false_positives, false_negatives, _ = matrix.ravel()
    print(
        f"{name}: accuracy={accuracy_score(labels, predictions):.4f}, "
        f"precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}, "
        f"roc_auc={roc_auc_score(labels, scores):.4f}, "
        f"cost={2 * false_negatives + false_positives}"
    )
    print(matrix)


def choose_threshold(train):
    inner_train, calibration = stratified_split(train, val_size=VAL_SIZE, seed=SEED)
    X_train, y_train = split_xy(inner_train)
    X_cal, y_cal = split_xy(calibration)
    if np.unique(y_train).size != 2 or np.unique(y_cal).size != 2:
        raise ValueError("Both inner partitions must contain both classes")

    preprocessing = make_preprocessor("dtl")
    model = DecisionTreeScratch(**TREE_PARAMS).fit(
        preprocessing.fit_transform(X_train, as_numpy=True), y_train
    )
    scores = phishing_scores(model, preprocessing.transform(X_cal, as_numpy=True))
    fpr, tpr, thresholds = roc_curve(y_cal, scores, drop_intermediate=False)
    n_positive = np.count_nonzero(y_cal == PHISHING_LABEL)
    n_negative = len(y_cal) - n_positive
    costs = 2 * np.rint((1 - tpr) * n_positive) + np.rint(fpr * n_negative)
    # roc_curve orders thresholds descending, so ties prefer the higher cutoff.
    return thresholds[costs.argmin()]


def report_error_groups(features, labels, predictions, feature_names):
    print("Scratch error counts by group (FN/actual phishing, FP/actual benign)")
    actual_positive = labels == PHISHING_LABEL
    predicted_positive = predictions == PHISHING_LABEL
    groups = {
        "usia_domain": {"missing": np.isnan, "present": np.isfinite},
        "indeks_google": {"0": lambda values: values == 0, "1": lambda values: values == 1},
    }
    for feature, masks in groups.items():
        if feature not in feature_names:
            continue
        column = features[:, feature_names.index(feature)]
        for name, make_mask in masks.items():
            mask = make_mask(column)
            positive = mask & actual_positive
            negative = mask & ~actual_positive
            print(
                f"{feature}={name}: FN {np.count_nonzero(positive & ~predicted_positive)}"
                f"/{positive.sum()}, FP {np.count_nonzero(negative & predicted_positive)}"
                f"/{negative.sum()}"
            )


def write_roc(output_dir, results, labels):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6, 5), layout="constrained")
    for name, scores in results.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        axes.plot(fpr, tpr, label=f"{name} (AUC {auc:.4f})")
    axes.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Phishing validation ROC")
    axes.legend(loc="lower right")
    figure.savefig(output_dir / "roc.png", dpi=150)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    default_csv = Path(environ.get("PHISHING_DATA_DIR", "data")) / "train.csv"
    parser.add_argument("--train-csv", type=Path, default=default_csv)
    parser.add_argument("--output-dir", type=Path, help="Write local predictions and a ROC plot")
    parser.add_argument("--cost-sensitive", action="store_true", help="Calibrate a cost-sensitive cutoff")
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
    scores_by_model = {}
    predictions_by_model = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        scores = phishing_scores(model, X_val)
        scores_by_model[name] = scores
        predictions_by_model[name] = predictions
        report_metrics(name, y_val, predictions, scores)

    scratch_predictions = predictions_by_model["CART scratch"]
    scratch_scores = scores_by_model["CART scratch"]
    report_error_groups(X_val, y_val, scratch_predictions, preprocessing.get_feature_names())
    if args.cost_sensitive:
        theoretical = 1.0 / 3.0
        theoretical_preds = np.where(scratch_scores >= theoretical, PHISHING_LABEL, 0)
        report_metrics("CART scratch (threshold=1/3)", y_val, theoretical_preds, scratch_scores)

        threshold = choose_threshold(train)
        adjusted = np.where(scratch_scores >= threshold, PHISHING_LABEL, 0)
        print(f"Cutoff selected on an inner split of training: {threshold:.8g}")
        report_metrics("CART scratch (cost-sensitive)", y_val, adjusted, scratch_scores)

        weighted_cart = DecisionTreeScratch(
            **TREE_PARAMS, class_weight={0: 1.0, PHISHING_LABEL: 2.0}
        ).fit(X_train, y_train)
        weighted_preds = weighted_cart.predict(X_val)
        weighted_scores = phishing_scores(weighted_cart, X_val)
        report_metrics("CART scratch (class_weight=1:2)", y_val, weighted_preds, weighted_scores)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            ID_COL: validation[ID_COL],
            TARGET_COL: y_val,
            "scratch_prediction": scratch_predictions,
            "scratch_phishing_score": scratch_scores,
            "sklearn_prediction": predictions_by_model["CART sklearn"],
            "sklearn_phishing_score": scores_by_model["CART sklearn"],
        }).to_csv(args.output_dir / "validation_predictions.csv", index=False)
        write_roc(args.output_dir, scores_by_model, y_val)


if __name__ == "__main__":
    main()
