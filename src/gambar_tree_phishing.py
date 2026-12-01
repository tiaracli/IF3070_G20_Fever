"""Latih CART phishing, simpan ke JSON, dan gambar tree top-N (Bonus DTL).

Dari root repo:

    python -m src.gambar_tree_phishing --train-csv /path/to/train.csv

Pengaturan sama dengan src/validate_dtl_phishing.py: split berstrata 80/20
(seed 42), preprocessor mode tree di-fit pada bagian latih (NaN dibiarkan),
Gini, max_depth 5, min_samples_split 8, min_samples_leaf 4.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .dtl import DecisionTreeScratch  # noqa: E402
from .dtl_tools import (count_leaves, count_nodes, export_graph, load_model,  # noqa: E402
                        missing_report, models_equal, save_model, tree_depth)
from .preprocessing.prep_klasifikasi import (ID_COL, make_preprocessor,  # noqa: E402
                                             split_xy, stratified_split)

SEED = 42
VAL_SIZE = 0.2
TREE_PARAMS = {"criterion": "gini", "max_depth": 5, "min_samples_split": 8,
               "min_samples_leaf": 4}
CLASS_NAMES = ["aman", "phishing"]          # target 0 / 1
FIGURES = [(7, "bfs"), (31, "bfs"), (15, "gain")]


def auc_rank(labels, scores):
    """ROC-AUC lewat statistik Mann-Whitney (rank rata-rata untuk nilai seri).

    AUC = peluang skor phishing acak > skor aman acak (Hanley & McNeil 1982,
    referensi [R3] di README_Orang5_update.md). Dipakai agar skrip ini tidak
    bergantung pada sklearn.
    """
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    parser = ArgumentParser()
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--out-dir", default="output")
    args = parser.parse_args()
    out = Path(args.out_dir)

    data = pd.read_csv(args.train_csv, dtype={ID_COL: str})
    train, val = stratified_split(data, val_size=VAL_SIZE, seed=SEED)
    X_tr, y_tr = split_xy(train)
    X_val, y_val = split_xy(val)
    prep = make_preprocessor("dtl")
    F_tr = prep.fit_transform(X_tr, as_numpy=True)
    F_val = prep.transform(X_val, as_numpy=True)
    names = prep.get_feature_names()

    model = DecisionTreeScratch(**TREE_PARAMS).fit(F_tr, np.asarray(y_tr))
    scores = model.predict_proba(F_val)[:, list(model.classes_).index(1)]
    print(f"Train {len(F_tr)} | Val {len(F_val)} | Fitur {len(names)} | "
          f"NaN di fitur latih {np.isnan(F_tr.astype(float)).mean():.2%}")
    print(f"Tree: {count_nodes(model.root_)} node, {count_leaves(model.root_)} daun, "
          f"kedalaman {tree_depth(model.root_)} | ROC-AUC val {auc_rank(np.asarray(y_val), scores):.4f}")

    path = save_model(model, out / "models" / "cart_phishing_d5.json", feature_names=names,
                      class_names=CLASS_NAMES, seed=SEED, val_size=VAL_SIZE, prep_mode="dtl")
    loaded, meta = load_model(path)
    same = models_equal(loaded, model) and np.array_equal(
        loaded.predict_proba(F_val), model.predict_proba(F_val))
    print(f"JSON {path} ({path.stat().st_size / 1024:.1f} KB), load identik: {same}")

    report = pd.DataFrame(missing_report(model, F_tr, np.asarray(y_tr), feature_names=names))
    report.to_csv(out / "dtl_missing_report.csv", index=False)
    print(f"Node split dengan null di data latih: {(report.n_null > 0).sum()} dari {len(report)}, "
          f"semua arah sesuai aturan: {report.cocok.all()}")

    for top_n, strategy in FIGURES:
        fig_path = out / "figures" / f"dtl_tree_top{top_n}_{strategy}.png"
        plt.close(export_graph(loaded, top_n=top_n, strategy=strategy, path=fig_path,
                               feature_names=meta["feature_names"],
                               class_names=meta["class_names"],
                               title=f"CART phishing, top-{top_n} node ({strategy})"))
        print(f"Gambar {fig_path}")


if __name__ == "__main__":
    main()
