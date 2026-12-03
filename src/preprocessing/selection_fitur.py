import numpy as np
from sklearn.metrics import roc_auc_score


def selection_fitur(model, x, y, jumlah_fold=5, seed=42, batas=0.0001):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    random_generatorseed = np.random.default_rng(seed)
    fold = np.zeros(len(y), dtype=int)
    for class_value in np.unique(y):
        index_class = random_generatorseed.permutation(np.flatnonzero(y == class_value))
        fold[index_class] = np.arange(len(index_class)) % jumlah_fold

    def skor_cv(column):
        return np.mean(
            [
                roc_auc_score(
                    y[fold == k],
                    model.fit(x[fold != k][:, column], y[fold != k]).predict_proba(
                        x[fold == k][:, column]
                    )[:, 1],
                )
                for k in range(jumlah_fold)
            ]
        )

    chosen, max_skor, sisa = [], 0.0, list(range(x.shape[1]))
    while sisa:
        score_baru, column_baru = max((skor_cv(chosen + [j]), j) for j in sisa)
        if score_baru <= max_skor + batas:
            break
        chosen.append(column_baru)
        sisa.remove(column_baru)
        max_skor = score_baru
    return chosen, max_skor
