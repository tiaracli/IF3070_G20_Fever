"""Cost-sensitive classification analysis for phishing detection (Bonus 6).

Assumes False Negative (missed phishing) costs 2x False Positive (false alarm):
    total_cost = 2 * FN + 1 * FP
Theoretical Bayes-optimal threshold for calibrated probabilities:
    t* = C_FP / (C_FP + C_FN) = 1 / 3
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .compare_phishing_models import binary_values, index_by_id, read_csv
from .dtl import DecisionTreeScratch
from .preprocessing.prep_klasifikasi import (
    ID_COL,
    TARGET_COL,
    make_preprocessor,
    split_xy,
    stratified_split,
)
from .validate_dtl_phishing import (
    PHISHING_LABEL,
    SEED,
    TREE_PARAMS,
    VAL_SIZE,
    choose_threshold,
    phishing_scores,
)

COST_FN = 2
COST_FP = 1
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)  # 1/3
THEORETICAL_T = THEORETICAL_THRESHOLD
SWEEP_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def evaluate_at_threshold(
    model_name: str,
    scenario: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    predictions: np.ndarray | None = None,
) -> dict:
    """Compute cost-sensitive and standard binary classification metrics."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if predictions is None:
        predictions = np.where(scores >= threshold, PHISHING_LABEL, 0)
    else:
        predictions = np.asarray(predictions, dtype=int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=PHISHING_LABEL, zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, PHISHING_LABEL])
    _, fp, fn, _ = matrix.ravel()
    total_cost = int(COST_FN * fn + COST_FP * fp)
    return {
        "model": model_name,
        "scenario": scenario,
        "threshold": float(threshold),
        "fn": int(fn),
        "fp": int(fp),
        "total_cost": total_cost,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels == PHISHING_LABEL, scores)),
    }


def sweep_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    grid: np.ndarray = SWEEP_GRID,
) -> pd.DataFrame:
    """Evaluate total cost, FN, FP, precision, recall, and F1 across a threshold grid."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    rows = []
    for threshold in grid:
        preds = np.where(scores >= threshold, PHISHING_LABEL, 0)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", pos_label=PHISHING_LABEL, zero_division=0
        )
        matrix = confusion_matrix(labels, preds, labels=[0, PHISHING_LABEL])
        _, fp, fn, _ = matrix.ravel()
        rows.append({
            "threshold": float(threshold),
            "fn": int(fn),
            "fp": int(fp),
            "total_cost": int(COST_FN * fn + COST_FP * fp),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })
    return pd.DataFrame(rows)


def best_empirical_threshold(sweep_df: pd.DataFrame) -> float:
    """Return the threshold minimizing total_cost (ties break toward higher threshold)."""
    min_cost = sweep_df["total_cost"].min()
    tied = sweep_df.loc[sweep_df["total_cost"] == min_cost]
    return float(tied["threshold"].iloc[-1])


def plot_cost_vs_threshold(
    sweeps_by_model: dict[str, pd.DataFrame],
    output_path: Path,
    weighted_cart_point: dict | None = None,
) -> Path:
    """Plot total cost (2*FN + FP) against decision threshold (0.05-0.95)."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    colors = {
        "CART scratch": "#1f77b4",
        "KNN": "#ff7f0e",
        "Naive Bayes": "#2ca02c",
    }

    label_offsets = {
        "CART scratch": (8, 10),
        "Naive Bayes": (8, 10),
        "KNN": (8, -14),
    }
    min_y = min(df["total_cost"].min() for df in sweeps_by_model.values())

    for name, sweep_df in sweeps_by_model.items():
        color = colors.get(name)
        ax.plot(
            sweep_df["threshold"],
            sweep_df["total_cost"],
            label=name,
            linewidth=2,
            color=color,
        )
        best_t = best_empirical_threshold(sweep_df)
        best_row = sweep_df.loc[sweep_df["threshold"] == best_t].iloc[0]
        ax.scatter(
            [best_t],
            [best_row["total_cost"]],
            color=color,
            s=45,
            zorder=5,
        )
        ax.annotate(
            f"{name}: t={best_t:.2f} (biaya {int(best_row['total_cost'])})",
            xy=(best_t, best_row["total_cost"]),
            xytext=label_offsets.get(name, (8, 8)),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
        )

    if weighted_cart_point is not None:
        ax.scatter(
            [weighted_cart_point["threshold"]],
            [weighted_cart_point["total_cost"]],
            marker="D",
            s=65,
            color="#d62728",
            zorder=6,
            label=(
                f"CART class_weight 1:2 (biaya {int(weighted_cart_point['total_cost'])})"
            ),
        )

    ax.axvline(
        0.50,
        linestyle="--",
        color="#555555",
        linewidth=1.2,
        label="Baseline (t = 0.50)",
    )
    ax.axvline(
        THEORETICAL_THRESHOLD,
        linestyle=":",
        color="#9467bd",
        linewidth=1.5,
        label="Teoritis (t = 1/3 ≈ 0.33)",
    )
    ax.set(
        xlabel="Ambang keputusan (threshold)",
        ylabel="Total biaya (2 × FN + 1 × FP)",
        title="Kurva Biaya Cost-Sensitive terhadap Ambang Keputusan (Holdout Phishing)",
        xlim=(0.05, 0.95),
    )
    ax.set_ylim(bottom=max(0, min_y - 50))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def load_aligned_scores(
    cart_csv: Path,
    knn_csv: Path | None = None,
    nb_csv: Path | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load and align holdout labels and phishing scores by ID across available CSVs."""
    cart_df = index_by_id(read_csv(cart_csv))
    labels = binary_values(cart_df[TARGET_COL])
    scores_by_model: dict[str, np.ndarray] = {
        "CART scratch": pd.to_numeric(
            cart_df["scratch_phishing_score"], errors="raise"
        ).to_numpy(dtype=float)
    }

    for name, path in (("KNN", knn_csv), ("Naive Bayes", nb_csv)):
        if path is None or not Path(path).is_file():
            continue
        frame = index_by_id(read_csv(path)).reindex(cart_df.index)
        if not np.array_equal(binary_values(frame[TARGET_COL]), labels):
            raise ValueError(f"{name}: target labels do not match CART holdout by id")
        scores_by_model[name] = pd.to_numeric(
            frame["phishing_score"], errors="raise"
        ).to_numpy(dtype=float)

    return labels, scores_by_model


def evaluate_class_weighted_cart(train_csv: Path) -> tuple[dict, dict]:
    """Train CART with class_weight={0: 1, 1: 2} and calibrated inner-split cutoff."""
    data = pd.read_csv(train_csv, dtype={ID_COL: str})
    train, validation = stratified_split(data, val_size=VAL_SIZE, seed=SEED)
    X_train_raw, y_train = split_xy(train)
    X_val_raw, y_val = split_xy(validation)

    preprocessing = make_preprocessor("dtl")
    X_train = preprocessing.fit_transform(X_train_raw, as_numpy=True)
    X_val = preprocessing.transform(X_val_raw, as_numpy=True)

    # 1. Calibrated threshold on inner split of training data (no validation leakage)
    unweighted = DecisionTreeScratch(**TREE_PARAMS).fit(X_train, y_train)
    unweighted_scores = phishing_scores(unweighted, X_val)
    inner_threshold = choose_threshold(train)
    calibrated_row = evaluate_at_threshold(
        "CART scratch",
        "Threshold kalibrasi (inner split)",
        y_val,
        unweighted_scores,
        inner_threshold,
    )

    # 2. Class weighting directly inside CART Gini impurity and leaf probabilities
    weighted = DecisionTreeScratch(
        **TREE_PARAMS, class_weight={0: float(COST_FP), 1: float(COST_FN)}
    ).fit(X_train, y_train)
    weighted_scores = phishing_scores(weighted, X_val)
    weighted_preds = weighted.predict(X_val)
    weighted_row = evaluate_at_threshold(
        "CART scratch",
        "Class weighting (0:1, 1:2)",
        y_val,
        weighted_scores,
        threshold=0.50,
        predictions=weighted_preds,
    )
    return calibrated_row, weighted_row


def run_cost_sensitive_analysis(
    cart_csv: Path,
    knn_csv: Path | None = None,
    nb_csv: Path | None = None,
    train_csv: Path | None = None,
    output_dir: Path | None = None,
    plot_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run all Bonus 6 cost-sensitive scenarios and optionally save table and plot."""
    labels, scores_by_model = load_aligned_scores(cart_csv, knn_csv, nb_csv)

    summary_rows: list[dict] = []
    sweeps_by_model: dict[str, pd.DataFrame] = {}

    for name, scores in scores_by_model.items():
        sweep_df = sweep_thresholds(labels, scores)
        sweeps_by_model[name] = sweep_df
        emp_threshold = best_empirical_threshold(sweep_df)

        summary_rows.append(
            evaluate_at_threshold(name, "Baseline (t=0.50)", labels, scores, 0.50)
        )
        summary_rows.append(
            evaluate_at_threshold(
                name, "Threshold teoritis (t=1/3)", labels, scores, THEORETICAL_THRESHOLD
            )
        )
        summary_rows.append(
            evaluate_at_threshold(
                name, f"Threshold empiris (t={emp_threshold:.2f})", labels, scores, emp_threshold
            )
        )

    weighted_cart_row = None
    if train_csv is not None and Path(train_csv).is_file():
        calibrated_row, weighted_cart_row = evaluate_class_weighted_cart(Path(train_csv))
        summary_rows.append(calibrated_row)
        summary_rows.append(weighted_cart_row)

    summary_df = pd.DataFrame(summary_rows)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_dir / "cost_sensitive_summary.csv", index=False)
        for name, sweep_df in sweeps_by_model.items():
            slug = name.lower().replace(" ", "_")
            sweep_df.to_csv(output_dir / f"threshold_sweep_{slug}.csv", index=False)
        plot_cost_vs_threshold(
            sweeps_by_model,
            output_dir / "cost_vs_threshold.png",
            weighted_cart_point=weighted_cart_row,
        )

    if plot_path is not None:
        plot_cost_vs_threshold(
            sweeps_by_model,
            Path(plot_path),
            weighted_cart_point=weighted_cart_row,
        )

    return summary_df, sweeps_by_model


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cart-csv",
        type=Path,
        default=Path("output/evaluation/cart/validation_predictions.csv"),
    )
    parser.add_argument(
        "--knn-csv",
        type=Path,
        default=Path("output/evaluation/knn_validation.csv"),
    )
    parser.add_argument(
        "--naive-bayes-csv",
        type=Path,
        default=Path("output/evaluation/naive_bayes_validation.csv"),
    )
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/evaluation/cost_sensitive"),
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("output/figures/cost_sensitive_threshold_sweep.png"),
    )
    args = parser.parse_args()

    summary_df, _ = run_cost_sensitive_analysis(
        cart_csv=args.cart_csv,
        knn_csv=args.knn_csv if args.knn_csv.is_file() else None,
        nb_csv=args.naive_bayes_csv if args.naive_bayes_csv.is_file() else None,
        train_csv=args.train_csv,
        output_dir=args.output_dir,
        plot_path=args.plot_path,
    )
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
