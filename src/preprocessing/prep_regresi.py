import json
from pathlib import Path

import numpy as np
import pandas as pd

id_column = "id"
target_column = "target"
uang_column = ["nilai_pasar", "gaji", "klausul_pelepasan"]
kategori_column = ["posisi_utama", "kaki_dominan", "tipe_badan"]
kiper_column = [
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]

def load_data(lokasi_folder="data/prediksi-bola"):
    lokasi_folder = Path(lokasi_folder)
    data_raw = pd.read_csv(lokasi_folder / "train.csv", dtype={id_column: str})
    data_test = pd.read_csv(lokasi_folder / "test.csv", dtype={id_column: str})
    return data_raw, data_test



def split_data(data, proporsi_validate=0.2, seed=42):
    random_urutan = np.random.default_rng(seed).permutation(len(data))
    n_validate = int(len(data) * proporsi_validate)
    data_validate = data.iloc[random_urutan[:n_validate]].reset_index(drop=True)
    data_train = data.iloc[random_urutan[n_validate:]].reset_index(drop=True)
    return data_train, data_validate

def split_xy(data):
    data_fitur = data.drop(columns=[id_column, target_column], errors="ignore")
    if target_column not in data.columns:
        return data_fitur, None
    return data_fitur, data[target_column].to_numpy(dtype=float)


def _clean(data_fitur):
    data_fitur = data_fitur.copy()
    data_fitur["level_liga"] = data_fitur["level_liga"].round()
    for column in uang_column:
        data_fitur[column] = np.log1p(data_fitur[column])
    ratarata_kiper = data_fitur[kiper_column].mean(axis=1)
    posisi_nullvalue = data_fitur["posisi_utama"].isna()
    data_fitur.loc[posisi_nullvalue & (ratarata_kiper > 40), "posisi_utama"] = "Kiper"
    data_fitur[kategori_column] = data_fitur[kategori_column].fillna("Unknown")
    return data_fitur


class PrepRegresi:
    def __init__(self):
        self.median = {}
        self.category = {}
        self.mean = {}
        self.std = {}
        self.fitur = []

    def _encode(self, data_fitur):
        data_fitur = data_fitur.fillna(self.median)
        is_kiper = (data_fitur["posisi_utama"] == "Kiper").astype(float)
        for column in kiper_column:
            data_fitur[column + "_khusus_kiper"] = data_fitur[column] * is_kiper
        for column, kategori_list in self.category.items():
            for kategori in kategori_list[1:]:
                data_fitur[column + "_" + kategori] = (data_fitur[column] == kategori).astype(float)
        return data_fitur.drop(columns=kategori_column)


    def fit(self, data_fitur):
        data_fitur = _clean(data_fitur)
        angka_column = [column for column in data_fitur.columns if column not in kategori_column]
        self.median = data_fitur[angka_column].median().to_dict()
        self.category = {column: sorted(data_fitur[column].unique().tolist()) for column in kategori_column}
        Z = self._encode(data_fitur)
        skala_column = angka_column + [column + "_khusus_kiper" for column in kiper_column]
        self.mean = Z[skala_column].mean().to_dict()
        self.std = Z[skala_column].std(ddof=0).replace(0, 1).to_dict()
        self.fitur = list(Z.columns)
        return self

    def transform(self, data_fitur):
        Z = self._encode(_clean(data_fitur))
        for column in self.mean:
            Z[column] = (Z[column] - self.mean[column]) / self.std[column]
        return Z[self.fitur].to_numpy(dtype=float)

    def fit_transform(self, data_fitur):
        return self.fit(data_fitur).transform(data_fitur)


    def save(self, lokasi_file):
        isi_file = {
            "median": self.median,
            "category": self.category,
            "mean": self.mean,
            "std": self.std,
            "fitur": self.fitur,
        }
        Path(lokasi_file).parent.mkdir(parents=True, exist_ok=True)
        Path(lokasi_file).write_text(json.dumps(isi_file, indent=2), encoding="utf-8")


    @classmethod
    def load(cls, lokasi_file):
        isi_file = json.loads(Path(lokasi_file).read_text(encoding="utf-8"))
        prep = cls()
        prep.median = isi_file["median"]
        prep.category = isi_file["category"]
        prep.mean = isi_file["mean"]
        prep.std = isi_file["std"]
        prep.fitur = isi_file["fitur"]
        return prep
    