"""
Fitur turunan untuk dataset Klasifikasi Phishing (Tubes 2 IF3070).

Dipakai lewat ``PhishingPreprocessor(feature_groups=[...])`` atau langsung lewat
``PhishingFeatureBuilder``. Semua statistik (batas bin, arah flag biner, skor
seleksi) dihitung HANYA dari data yang diberikan ke ``fit`` (fold latih).

Kelompok fitur (``groups``):

- ``"ratio"``       rasio antar kelompok fitur URL / halaman / domain
                    (stateless, tidak memakai statistik data).
- ``"flag_count"``  jumlah flag biner yang searah phishing dan yang searah
                    legitimate. Arah tiap flag ditentukan dari fold latih
                    (rata-rata target saat flag=1 dibanding base rate).
- ``"missing"``     jumlah nilai hilang per baris dan indikator "ada missing".
- ``"binning"``     one-hot bin kuantil (batas dari fold latih) untuk beberapa
                    fitur kontinu kuat. NaN tidak masuk bin mana pun.
- ``"interaction"`` perkalian pasangan fitur yang dipilih secara domain
                    (indeks Google, PageRank, trafik, umur domain, hyperlink).

Input ``X`` adalah hasil ``clean()`` (float, sentinel WHOIS sudah NaN).
Hanya memakai NumPy dan pandas.

Dasar dari salindia kuliah (Data Preparation):
- "Attribute Construction": atribut baru dari atribut yang ada
  (ratio, flag_count, missing, interaction).
- "Data Smoothing (Binning)" dan "Data Discretization", lalu "Encoding"
  one-hot untuk hasil bin (binning).
- "Feature Selection berbasis Filter": skor hubungan tiap fitur dengan target
  (univariate_auc_scores, dipakai select_top_k).

Sumber eksternal (dicantumkan juga di daftar referensi laporan):
- Batas bin kuantil / equal-frequency binning: Han, Kamber, Pei (2012),
  Data Mining: Concepts and Techniques, 3rd ed., Bab 3.4.6 (Discretization by
  Binning).
- AUC lewat statistik Mann-Whitney dengan rank rata-rata untuk nilai seri:
  Hanley & McNeil (1982); Fawcett (2006), An introduction to ROC analysis.
- Fitur interaksi (perkalian dua fitur) dan log1p sebelum perkalian untuk
  fitur yang sangat miring: Kuhn & Johnson (2019), Feature Engineering and
  Selection, Bab 7 (Detecting Interaction Effects) dan Bab 6.1 (transformasi).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_GROUPS = ("ratio", "flag_count", "missing", "binning", "interaction")

# Karakter khusus pada URL (kolom jumlah_*).
SPECIAL_CHAR_COLS = [
    "jumlah_tanda_hubung", "jumlah_at", "jumlah_tanda_tanya", "jumlah_dan",
    "jumlah_sama_dengan", "jumlah_garis_bawah", "jumlah_tilde", "jumlah_persen",
    "jumlah_bintang", "jumlah_titik_dua", "jumlah_koma", "jumlah_titik_koma",
    "jumlah_dolar", "jumlah_spasi",
]

# Fitur kontinu yang di-binning (kuantil fold latih).
DEFAULT_BIN_COLS = [
    "usia_domain", "lalu_lintas_web", "jumlah_hyperlink", "peringkat_halaman",
    "panjang_url", "rasio_digit_url", "durasi_registrasi_domain",
    "kata_terpanjang_mentah",
]

# Pasangan interaksi (dipilih dari arti fitur, bukan dari hasil CV).
DEFAULT_INTERACTIONS = [
    ("indeks_google", "peringkat_halaman"),
    ("indeks_google", "lalu_lintas_web"),
    ("indeks_google", "usia_domain"),
    ("indeks_google", "jumlah_hyperlink"),
    ("indeks_google", "domain_di_judul"),
    ("peringkat_halaman", "usia_domain"),
    ("jumlah_hyperlink", "rasio_hyperlink_internal"),
    ("panjang_url", "rasio_digit_url"),
]


def _safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full_like(a, np.nan)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    out[ok] = a[ok] / b[ok]
    # Penyebut 0 dan pembilang 0 -> 0 (misalnya halaman tanpa hyperlink).
    zero = np.isfinite(a) & np.isfinite(b) & (b == 0) & (a == 0)
    out[zero] = 0.0
    return out


def binary_auc(y, score):
    """AUC (Mann-Whitney) dengan rank rata-rata untuk nilai seri. NumPy saja.

    Sumber: Hanley & McNeil (1982); Fawcett (2006). AUC = (R_pos - n_pos(n_pos+1)/2)
    / (n_pos * n_neg), R_pos = jumlah rank skor kelas positif.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class PhishingFeatureBuilder:
    """Membuat fitur turunan dengan pola fit/transform dan to_dict/from_dict.

    Parameter
    ---------
    groups : list of str
        Subset dari ``FEATURE_GROUPS``.
    n_bins : int
        Jumlah bin kuantil untuk kelompok ``binning``.
    bin_cols : list of str atau None
        Kolom yang di-binning (default ``DEFAULT_BIN_COLS``).
    interactions : list of (str, str) atau None
        Pasangan untuk kelompok ``interaction`` (default ``DEFAULT_INTERACTIONS``).
    """

    def __init__(self, groups=(), n_bins=5, bin_cols=None, interactions=None):
        bad = [g for g in groups if g not in FEATURE_GROUPS]
        if bad:
            raise ValueError(f"Kelompok fitur tidak dikenal: {bad}")
        self.groups = list(groups)
        self.n_bins = int(n_bins)
        self.bin_cols = list(bin_cols) if bin_cols is not None else list(DEFAULT_BIN_COLS)
        self.interactions = [tuple(p) for p in (interactions if interactions is not None
                                                else DEFAULT_INTERACTIONS)]
        self.fitted_ = False

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.input_columns_ = list(X.columns)
        self.binary_cols_ = [c for c in X.columns
                             if set(np.unique(X[c].dropna())) <= {0.0, 1.0}
                             and X[c].nunique(dropna=True) == 2]
        self.risk_flags_, self.safe_flags_ = [], []
        # flag_count: Attribute Construction (salindia). Arah tiap flag dari
        # rata-rata target di fold latih saja, supaya tidak bocor ke validasi.
        if "flag_count" in self.groups:
            if y is None:
                raise ValueError("Kelompok 'flag_count' butuh y saat fit.")
            y = np.asarray(y).astype(float)
            base = y.mean()
            for c in self.binary_cols_:
                on = (X[c] == 1).to_numpy()
                if on.sum() < 20:          # flag terlalu jarang, arahnya tidak stabil
                    continue
                (self.risk_flags_ if y[on].mean() > base else self.safe_flags_).append(c)

        self.bin_edges_ = {}
        # Binning kuantil (equal-frequency): batas bin = kuantil fold latih.
        # Salindia: Data Smoothing (Binning) / Discretization.
        # Sumber eksternal: Han, Kamber, Pei (2012), Bab 3.4.6.
        if "binning" in self.groups:
            qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            for c in self.bin_cols:
                if c not in X.columns:
                    continue
                edges = np.unique(np.nanquantile(X[c].to_numpy(dtype=float), qs))
                self.bin_edges_[c] = edges.tolist()
        self.fitted_ = True
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X):
        if not self.fitted_:
            raise RuntimeError("Panggil fit() terlebih dahulu.")
        X = pd.DataFrame(X)
        new = {}
        g = X.get
        if "ratio" in self.groups:
            url = g("panjang_url")
            special = X[[c for c in SPECIAL_CHAR_COLS if c in X.columns]].sum(axis=1, min_count=1)
            new["fe_host_url_ratio"] = _safe_div(g("panjang_hostname"), url)
            new["fe_dot_per_len"] = _safe_div(g("jumlah_titik"), url)
            new["fe_slash_per_len"] = _safe_div(g("jumlah_garis_miring"), url)
            new["fe_special_count"] = special.to_numpy()
            new["fe_special_per_len"] = _safe_div(special, url)
            new["fe_digit_count_url"] = (g("rasio_digit_url") * url).to_numpy()
            new["fe_longest_word_ratio"] = _safe_div(g("kata_terpanjang_mentah"), url)
            new["fe_path_host_word_ratio"] = _safe_div(g("rata_kata_path"), g("rata_kata_host"))
            links = g("jumlah_hyperlink")
            new["fe_n_link_internal"] = (links * g("rasio_hyperlink_internal")).to_numpy()
            new["fe_n_link_external"] = (links * g("rasio_hyperlink_eksternal")).to_numpy()
            new["fe_no_hyperlink"] = np.where(links.isna(), np.nan, (links == 0).astype(float))
            new["fe_css_per_link"] = _safe_div(g("jumlah_css_eksternal"), links)
            new["fe_reg_age_ratio"] = _safe_div(g("durasi_registrasi_domain"), g("usia_domain"))
            new["fe_log_traffic_per_age"] = _safe_div(np.log1p(g("lalu_lintas_web").clip(lower=0)),
                                                      np.log1p(g("usia_domain").clip(lower=0)) + 1.0)
        if "flag_count" in self.groups:
            risk = X[self.risk_flags_].sum(axis=1).to_numpy() if self.risk_flags_ else np.zeros(len(X))
            safe = X[self.safe_flags_].sum(axis=1).to_numpy() if self.safe_flags_ else np.zeros(len(X))
            new["fe_risk_flag_count"] = risk
            new["fe_safe_flag_count"] = safe
            new["fe_net_flag_score"] = risk - safe
        if "missing" in self.groups:
            n_miss = X[self.input_columns_].isna().sum(axis=1).to_numpy(dtype=float)
            new["fe_missing_count"] = n_miss
            new["fe_any_missing"] = (n_miss > 0).astype(float)
        if "binning" in self.groups:
            # Hasil bin di-encode one-hot (salindia: Encoding, one-hot encoding).
            for c, edges in self.bin_edges_.items():
                v = X[c].to_numpy(dtype=float)
                idx = np.searchsorted(np.asarray(edges), v, side="right")
                for b in range(len(edges) + 1):
                    col = np.where(np.isnan(v), 0.0, (idx == b).astype(float))
                    new[f"fe_bin_{c}_{b}"] = col
        if "interaction" in self.groups:
            for a, b in self.interactions:
                if a in X.columns and b in X.columns:
                    va = X[a].to_numpy(dtype=float)
                    vb = X[b].to_numpy(dtype=float)
                    # Fitur trafik/umur sangat miring: dikali dalam skala log.
                    # Sumber eksternal: Kuhn & Johnson (2019), Bab 6.1 dan Bab 7.
                    if a in ("lalu_lintas_web", "usia_domain", "jumlah_hyperlink"):
                        va = np.log1p(np.clip(va, 0, None))
                    if b in ("lalu_lintas_web", "usia_domain", "jumlah_hyperlink"):
                        vb = np.log1p(np.clip(vb, 0, None))
                    new[f"fe_x_{a}__{b}"] = va * vb
        extra = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in new.items()},
                             index=X.index)
        out = pd.concat([X, extra], axis=1) if new else X.copy()
        return out.replace([np.inf, -np.inf], np.nan)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------ save/load
    def to_dict(self):
        d = {"groups": self.groups, "n_bins": self.n_bins, "bin_cols": self.bin_cols,
             "interactions": [list(p) for p in self.interactions], "fitted": self.fitted_}
        if self.fitted_:
            d["params"] = {k: getattr(self, k) for k in
                           ("input_columns_", "binary_cols_", "risk_flags_",
                            "safe_flags_", "bin_edges_")}
        return d

    @classmethod
    def from_dict(cls, d):
        obj = cls(groups=d["groups"], n_bins=d["n_bins"], bin_cols=d["bin_cols"],
                  interactions=d["interactions"])
        if d.get("fitted"):
            for k, v in d["params"].items():
                setattr(obj, k, v)
            obj.fitted_ = True
        return obj


def univariate_auc_scores(Z, y):
    """Skor seleksi per kolom: |AUC - 0,5| (dihitung di fold latih).

    Salindia: Feature Selection berbasis Filter (statistik hubungan fitur-target).
    """
    return {c: abs(binary_auc(y, Z[c].to_numpy()) - 0.5) for c in Z.columns}
