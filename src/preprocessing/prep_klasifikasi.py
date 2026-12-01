"""
Pipeline preprocessing untuk dataset Klasifikasi Phishing (Tubes 2 IF3070).

Prinsip utama: setiap statistik (median, batas outlier, mean/std, kolom yang
di-log, komponen PCA) dihitung HANYA dari data yang diberikan ke ``fit`` (data
latih). Data validasi dan test hanya di-``transform``. Train dan test tidak pernah
digabung.

Dua mode:
- ``mode="scaled"`` (default) untuk KNN, Logistic Regression, Naive Bayes:
  cleaning -> missing indicator -> buang fitur hampir konstan -> log1p fitur
  skewed -> imputasi median -> clipping outlier (kuantil) -> standardisasi
  -> PCA (opsional).
- ``mode="tree"`` untuk DTL: hanya cleaning. Nilai hilang tetap NaN agar
  ditangani tree sendiri (atribut ``missing_left`` di Node). Tidak ada scaling
  karena split threshold tidak terpengaruh skala.

Contoh pemakaian::

    from preprocessing.prep_klasifikasi import (
        load_data, stratified_split, split_xy, PhishingPreprocessor)

    train_df, test_df = load_data("data")
    train_set, val_set = stratified_split(train_df, val_size=0.2, seed=42)
    X_tr, y_tr = split_xy(train_set)
    X_val, y_val = split_xy(val_set)

    prep = PhishingPreprocessor(mode="scaled")
    X_tr_p = prep.fit_transform(X_tr)      # fit di train saja
    X_val_p = prep.transform(X_val)        # validasi hanya ditransformasi
    prep.save("output/preprocessing/prep_scaled.json")

    prep2 = PhishingPreprocessor.load("output/preprocessing/prep_scaled.json")

Hanya memakai NumPy dan pandas.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_engineering import PhishingFeatureBuilder, univariate_auc_scores

ID_COL = "id"
TARGET_COL = "target"

# Nilai -1 pada kolom ini berarti "tidak diketahui" (WHOIS tidak tersedia),
# bukan durasi negatif. Diubah menjadi NaN.
SENTINEL_MISSING = {
    "usia_domain": -1,
    "durasi_registrasi_domain": -1,
}

# Rentang valid menurut arti kolom. Nilai di luar rentang dianggap data error
# dan di-clip ke batas rentang (bukan statistik data, jadi tidak ada leakage).
_RATIO_01 = [
    "rasio_digit_url", "rasio_digit_host",
    "rasio_hyperlink_internal", "rasio_hyperlink_eksternal",
    "rasio_redirect_eksternal", "rasio_error_eksternal",
]
_PERCENT_0_100 = [
    "tautan_dalam_tag", "rasio_media_internal", "rasio_media_eksternal",
    "anchor_aman",
]
VALID_RANGES = {
    **{c: (0.0, 1.0) for c in _RATIO_01},
    **{c: (0.0, 100.0) for c in _PERCENT_0_100},
    "peringkat_halaman": (0.0, 10.0),  # PageRank berskala 0-10
}


# --------------------------------------------------------------------------
# Utilitas data
# --------------------------------------------------------------------------
def load_data(data_dir="data"):
    """Membaca train.csv dan test.csv. Kolom id dibaca sebagai teks."""
    data_dir = Path(data_dir)
    train_df = pd.read_csv(data_dir / "train.csv", dtype={ID_COL: str})
    test_df = pd.read_csv(data_dir / "test.csv", dtype={ID_COL: str})
    return train_df, test_df


def stratified_split(df, val_size=0.2, seed=42, target=TARGET_COL):
    """Split train/validasi berstrata (proporsi kelas sama), deterministik.

    Dilakukan SEBELUM preprocessing supaya data validasi benar-benar unseen.
    """
    rng = np.random.default_rng(seed)
    y = df[target].to_numpy()
    val_idx = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_size))
        val_idx.append(idx[:n_val])
    val_idx = np.sort(np.concatenate(val_idx))
    mask = np.zeros(len(df), dtype=bool)
    mask[val_idx] = True
    train_set = df.iloc[~mask].reset_index(drop=True)
    val_set = df.iloc[mask].reset_index(drop=True)
    return train_set, val_set


def split_xy(df, target=TARGET_COL):
    """Memisahkan fitur dan target. Kolom id ikut dibuang dari X."""
    y = df[target].to_numpy().astype(int) if target in df.columns else None
    X = df.drop(columns=[c for c in (ID_COL, target) if c in df.columns])
    return X, y


def clean(X):
    """Cleaning stateless (tidak memakai statistik data apa pun).

    1. Buang kolom id/target bila masih ada, ubah semua fitur ke float.
    2. Nilai sentinel (-1) pada kolom WHOIS menjadi NaN.
    3. Nilai di luar rentang valid di-clip ke batas rentangnya.
    """
    X = X.drop(columns=[c for c in (ID_COL, TARGET_COL) if c in X.columns])
    X = X.astype(float).copy()
    for col, val in SENTINEL_MISSING.items():
        if col in X.columns:
            X.loc[X[col] == val, col] = np.nan
    for col, (lo, hi) in VALID_RANGES.items():
        if col in X.columns:
            X[col] = X[col].clip(lower=lo, upper=hi)
    return X


# --------------------------------------------------------------------------
# Preprocessor
# --------------------------------------------------------------------------
class PhishingPreprocessor:
    """Preprocessor dengan pola fit/transform dan save/load (JSON).

    Parameter
    ---------
    mode : "scaled" | "tree"
    missing_indicator_min_rate : float atau None
        Tambah kolom ``<fitur>__missing`` (0/1) untuk fitur yang proporsi
        missing-nya di data latih >= nilai ini. None = tidak ada indikator.
    quasi_constant_threshold : float atau None
        Buang fitur yang satu nilainya mendominasi > threshold baris latih.
    log_transform : bool
        Terapkan log1p pada fitur non-biner, non-negatif, |skew| > skew_threshold.
    skew_threshold : float
    clip_quantiles : (low, high) atau None
        Winsorizing: clip ke kuantil data latih (setelah log).
    scale : bool
        Standardisasi z-score memakai mean/std data latih.
    pca_components : int, float, atau None
        int = jumlah komponen; float (0,1) = proporsi variansi yang dipertahankan.
    feature_groups : list of str atau None
        Fitur turunan dari ``feature_engineering.PhishingFeatureBuilder``
        (``"ratio"``, ``"flag_count"``, ``"missing"``, ``"binning"``,
        ``"interaction"``). None (default) = tidak ada fitur baru, hasil sama
        persis dengan versi sebelumnya. ``"flag_count"`` butuh ``y`` saat fit.
    fe_params : dict atau None
        Argumen tambahan untuk ``PhishingFeatureBuilder`` (n_bins, bin_cols, ...).
    select_top_k : int atau None
        Seleksi fitur univariat: simpan k kolom dengan |AUC - 0,5| terbesar di
        data latih (dihitung setelah scaling, sebelum PCA). Butuh ``y``.
        None (default) = semua kolom dipakai.
    """

    def __init__(self, mode="scaled", missing_indicator_min_rate=0.10,
                 quasi_constant_threshold=0.999, log_transform=True,
                 skew_threshold=1.0, clip_quantiles=(0.005, 0.995),
                 scale=True, pca_components=None, feature_groups=None,
                 fe_params=None, select_top_k=None):
        if mode not in ("scaled", "tree"):
            raise ValueError("mode harus 'scaled' atau 'tree'")
        self.mode = mode
        self.missing_indicator_min_rate = missing_indicator_min_rate
        self.quasi_constant_threshold = quasi_constant_threshold
        self.log_transform = log_transform
        self.skew_threshold = skew_threshold
        self.clip_quantiles = tuple(clip_quantiles) if clip_quantiles else None
        self.scale = scale
        self.pca_components = pca_components
        self.feature_groups = list(feature_groups) if feature_groups else None
        self.fe_params = dict(fe_params) if fe_params else None
        self.select_top_k = select_top_k
        self.fitted_ = False

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        """Menghitung semua statistik dari X (data latih) saja."""
        Xc = clean(X)
        self.input_columns_ = list(Xc.columns)
        self.medians_, self.clip_bounds_, self.means_, self.stds_ = {}, {}, {}, {}
        self.pca_ = None
        self.selected_cols_ = None
        self.fe_ = None
        if self.feature_groups:
            self.fe_ = PhishingFeatureBuilder(self.feature_groups, **(self.fe_params or {}))
            Xc = self.fe_.fit_transform(Xc, y)
        self.work_columns_ = list(Xc.columns)

        if self.mode == "tree":
            # Hanya cleaning; NaN dipertahankan untuk ditangani DTL.
            self.indicator_cols_ = []
            self.dropped_cols_ = []
            self.log_cols_ = []
            self.feature_names_ = list(Xc.columns)
            self.fitted_ = True
            return self

        # 1) Missing indicator
        miss_rate = Xc.isna().mean()
        if self.missing_indicator_min_rate is not None:
            self.indicator_cols_ = [c for c in Xc.columns
                                    if miss_rate[c] > 0
                                    and miss_rate[c] >= self.missing_indicator_min_rate]
        else:
            self.indicator_cols_ = []

        # 2) Fitur hampir konstan
        self.dropped_cols_ = []
        if self.quasi_constant_threshold is not None:
            for c in Xc.columns:
                top = Xc[c].value_counts(normalize=True, dropna=True)
                if len(top) == 0 or top.iloc[0] > self.quasi_constant_threshold:
                    self.dropped_cols_.append(c)
        base_cols = [c for c in Xc.columns if c not in self.dropped_cols_]

        # 3) Kolom yang di-log1p
        self.log_cols_ = []
        if self.log_transform:
            for c in base_cols:
                s = Xc[c].dropna()
                if s.nunique() > 2 and s.min() >= 0 and abs(s.skew()) > self.skew_threshold:
                    self.log_cols_.append(c)

        Z = self._apply_log(Xc[base_cols])

        # 4) Median untuk imputasi
        self.medians_ = {c: float(Z[c].median()) for c in base_cols}
        Z = Z.fillna(self.medians_)

        # 5) Batas clipping outlier
        if self.clip_quantiles is not None:
            lo_q, hi_q = self.clip_quantiles
            self.clip_bounds_ = {c: (float(Z[c].quantile(lo_q)), float(Z[c].quantile(hi_q)))
                                 for c in base_cols}
            Z = self._apply_clip(Z)
        else:
            self.clip_bounds_ = {}

        Z = self._add_indicators(Z, Xc)
        self.feature_names_ = list(Z.columns)

        # 6) Mean/std untuk standardisasi
        if self.scale:
            self.means_ = {c: float(Z[c].mean()) for c in Z.columns}
            stds = {c: float(Z[c].std(ddof=0)) for c in Z.columns}
            self.stds_ = {c: (s if s > 1e-12 else 1.0) for c, s in stds.items()}
            Z = self._apply_scale(Z)
        else:
            self.means_, self.stds_ = {}, {}

        # 6b) Seleksi fitur univariat (opsional, skor dari data latih)
        if self.select_top_k is not None:
            if y is None:
                raise ValueError("select_top_k butuh y saat fit.")
            scores = univariate_auc_scores(Z, y)
            keep = sorted(scores, key=lambda c: -scores[c])[:int(self.select_top_k)]
            self.selected_cols_ = [c for c in Z.columns if c in keep]
            Z = Z[self.selected_cols_]

        # 7) PCA (opsional, via SVD NumPy)
        self.pca_ = None
        if self.pca_components is not None:
            A = Z.to_numpy()
            mean = A.mean(axis=0)
            _, S, Vt = np.linalg.svd(A - mean, full_matrices=False)
            var = S ** 2 / (len(A) - 1)
            ratio = var / var.sum()
            if isinstance(self.pca_components, float) and 0 < self.pca_components < 1:
                k = int(np.searchsorted(np.cumsum(ratio), self.pca_components) + 1)
            else:
                k = int(self.pca_components)
            self.pca_ = {"mean": mean.tolist(), "components": Vt[:k].tolist(),
                         "explained_variance_ratio": ratio[:k].tolist()}

        self.fitted_ = True
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X, as_numpy=False):
        """Mentransformasi data memakai statistik hasil fit (tanpa belajar ulang)."""
        if not self.fitted_:
            raise RuntimeError("Panggil fit() terlebih dahulu.")
        Xc = clean(X)
        missing = [c for c in self.input_columns_ if c not in Xc.columns]
        if missing:
            raise ValueError(f"Kolom tidak ditemukan: {missing}")
        Xc = Xc[self.input_columns_]
        if self.fe_ is not None:
            Xc = self.fe_.transform(Xc)

        if self.mode == "tree":
            out = Xc
        else:
            work_cols = getattr(self, "work_columns_", None) or self.input_columns_
            base_cols = [c for c in work_cols if c not in self.dropped_cols_]
            Z = self._apply_log(Xc[base_cols])
            Z = Z.fillna(self.medians_)
            Z = self._apply_clip(Z)
            Z = self._add_indicators(Z, Xc)
            Z = Z[self.feature_names_]
            if self.scale:
                Z = self._apply_scale(Z)
            if self.selected_cols_ is not None:
                Z = Z[self.selected_cols_]
            if self.pca_ is not None:
                comps = np.asarray(self.pca_["components"])
                P = (Z.to_numpy() - np.asarray(self.pca_["mean"])) @ comps.T
                Z = pd.DataFrame(P, columns=[f"PC{i + 1}" for i in range(P.shape[1])],
                                 index=Z.index)
            out = Z
        return out.to_numpy() if as_numpy else out

    def fit_transform(self, X, y=None, as_numpy=False):
        return self.fit(X, y).transform(X, as_numpy=as_numpy)

    def get_feature_names(self):
        if self.pca_ is not None:
            return [f"PC{i + 1}" for i in range(len(self.pca_["components"]))]
        if self.selected_cols_ is not None:
            return list(self.selected_cols_)
        return list(self.feature_names_)

    # ------------------------------------------------------------- helpers
    def _apply_log(self, Z):
        Z = Z.copy()
        for c in self.log_cols_:
            if c in Z.columns:
                Z[c] = np.log1p(Z[c].clip(lower=0))
        return Z

    def _apply_clip(self, Z):
        for c, (lo, hi) in self.clip_bounds_.items():
            if c in Z.columns:
                Z[c] = Z[c].clip(lower=lo, upper=hi)
        return Z

    def _add_indicators(self, Z, Xc):
        if not self.indicator_cols_:
            return Z
        ind = pd.DataFrame({f"{c}__missing": Xc[c].isna().astype(float).to_numpy()
                            for c in self.indicator_cols_}, index=Z.index)
        return pd.concat([Z, ind], axis=1)

    def _apply_scale(self, Z):
        Z = Z.copy()
        for c in Z.columns:
            Z[c] = (Z[c] - self.means_[c]) / self.stds_[c]
        return Z

    # ------------------------------------------------------------ save/load
    _CONFIG_KEYS = ("mode", "missing_indicator_min_rate", "quasi_constant_threshold",
                    "log_transform", "skew_threshold", "clip_quantiles", "scale",
                    "pca_components", "feature_groups", "fe_params", "select_top_k")
    _FITTED_KEYS = ("input_columns_", "indicator_cols_", "dropped_cols_", "log_cols_",
                    "feature_names_", "medians_", "clip_bounds_", "means_", "stds_",
                    "pca_", "work_columns_")

    def to_dict(self):
        d = {"config": {k: getattr(self, k) for k in self._CONFIG_KEYS},
             "fitted": self.fitted_}
        if self.fitted_:
            d["params"] = {k: getattr(self, k, None) for k in self._FITTED_KEYS}
            fe = getattr(self, "fe_", None)
            d["params"]["fe_"] = fe.to_dict() if fe is not None else None
            d["params"]["selected_cols_"] = getattr(self, "selected_cols_", None)
        return d

    @classmethod
    def from_dict(cls, d):
        obj = cls(**d["config"])
        obj.fe_, obj.selected_cols_ = None, None
        if d.get("fitted"):
            for k, v in d["params"].items():
                if k == "fe_":
                    v = PhishingFeatureBuilder.from_dict(v) if v else None
                elif k == "clip_bounds_" and v:
                    v = {c: tuple(b) for c, b in v.items()}
                setattr(obj, k, v)
            obj.fitted_ = True
        return obj

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def summary(self):
        """Ringkasan keputusan hasil fit, berguna untuk laporan."""
        if not self.fitted_:
            return "PhishingPreprocessor (belum di-fit)"
        lines = [f"mode                : {self.mode}",
                 f"fitur input         : {len(self.input_columns_)}",
                 f"fitur output        : {len(self.get_feature_names())}"]
        if self.fe_ is not None:
            lines.append(f"fitur turunan       : {self.feature_groups}")
        if self.selected_cols_ is not None:
            lines.append(f"seleksi top-k       : {len(self.selected_cols_)} kolom")
        if self.mode == "scaled":
            lines += [f"missing indicator   : {self.indicator_cols_}",
                      f"dibuang (konstan)   : {self.dropped_cols_}",
                      f"log1p ({len(self.log_cols_):2d} kolom)   : {self.log_cols_}",
                      f"clip kuantil        : {self.clip_quantiles}",
                      f"standardisasi       : {self.scale}"]
            if self.pca_ is not None:
                lines.append(f"PCA                 : {len(self.pca_['components'])} komponen, "
                             f"variansi {sum(self.pca_['explained_variance_ratio']):.3f}")
        return "\n".join(lines)

    def __repr__(self):
        return f"PhishingPreprocessor(mode={self.mode!r}, fitted={self.fitted_})"


def make_preprocessor(model):
    """Preset per model: 'dtl' -> mode tree; 'knn'/'logreg'/'nb' -> mode scaled."""
    model = model.lower()
    if model in ("dtl", "tree", "id3", "c45", "cart"):
        return PhishingPreprocessor(mode="tree")
    if model in ("knn", "logreg", "lr", "nb", "naive_bayes"):
        return PhishingPreprocessor(mode="scaled")
    raise ValueError(f"Model tidak dikenal: {model}")
