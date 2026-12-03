from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def mutual_info(model):
    result = {}
    probability_tabel = [
        (
            j,
            np.array(
                [
                    [1 - model.biner_probability[c][k], model.biner_probability[c][k]]
                    for c in range(2)
                ]
            ),
        )
        for k, j in enumerate(model.biner_column)
    ]
    probability_tabel += [
        (j, np.array([model.bin_probability[c][k] for c in range(2)]))
        for k, j in enumerate(model.numerik_column)
    ]
    for j, probability_kelas in probability_tabel:
        probability_total = (model.prior_probability[:, None] * probability_kelas).sum(axis=0)
        result[j] = float(
            (
                model.prior_probability[:, None]
                * probability_kelas
                * np.log(probability_kelas / probability_total)
            ).sum()
        )
    return result


def naivebayes_graf(
    model, x, nama_feature, top_n=12, batas_korelasi=0.5, title="Graf Naive Bayes", lokasi_file=None
):
    value_info = mutual_info(model)
    best_column = sorted(value_info, key=value_info.get, reverse=True)[:top_n]
    korelasi = np.corrcoef(np.asarray(x, dtype=float)[:, best_column].T)
    sudut = np.linspace(0, 2 * np.pi, len(best_column), endpoint=False)
    posisi = {j: (np.cos(a), np.sin(a)) for j, a in zip(best_column, sudut)}
    maximum_value = max(value_info[j] for j in best_column)
    figure, ax = plt.subplots()
    for a, j in enumerate(best_column):
        for b in range(a + 1, len(best_column)):
            if abs(korelasi[a, b]) >= batas_korelasi:
                ax.plot(
                    [posisi[j][0], posisi[best_column[b]][0]],
                    [posisi[j][1], posisi[best_column[b]][1]],
                    linestyle="--",
                    color="gray",
                    linewidth=1,
                )
    for j in best_column:
        ax.annotate(
            "",
            xy=posisi[j],
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "linewidth": 0.5 + 4 * value_info[j] / maximum_value},
        )
        ax.text(
            posisi[j][0] * 1.25,
            posisi[j][1] * 1.2,
            nama_feature[j],
            ha="center",
            va="center",
            fontsize=7,
        )
    ax.text(0, 0, "target", ha="center", va="center", bbox={"boxstyle": "circle", "fc": "white"})
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.4, 1.4)
    ax.axis("off")
    ax.set_title(title)
    if lokasi_file:
        Path(lokasi_file).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(lokasi_file, dpi=200, bbox_inches="tight")
    return figure
