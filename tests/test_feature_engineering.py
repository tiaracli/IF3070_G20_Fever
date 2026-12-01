"""Uji fitur turunan klasifikasi phishing (python -m unittest tests/test_feature_engineering.py).

Hanya memakai data sintetis kecil, jadi tidak butuh data/train.csv.
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing.feature_engineering import (FEATURE_GROUPS, PhishingFeatureBuilder,
                                               binary_auc)
from preprocessing.prep_klasifikasi import PhishingPreprocessor

REC = ["ratio", "flag_count", "binning", "interaction"]


# Nama kolom sama dengan train.csv (tanpa id/target), dikelompokkan menurut jenis nilai.
BIN_COLS = [
    "alamat_ip", "jumlah_tilde", "jumlah_bintang", "jumlah_garis_miring_ganda", "token_https",
    "domain_punycode", "port_nonstandar", "tld_di_path", "tld_di_subdomain", "subdomain_abnormal",
    "awalan_akhiran", "domain_acak", "layanan_pemendek", "ekstensi_path", "jumlah_redirect_eksternal",
    "domain_di_merek", "merek_di_subdomain", "merek_di_path", "tld_mencurigakan", "favicon_eksternal",
    "penggunaan_iframe", "jendela_popup", "event_onmouseover", "klik_kanan", "judul_kosong",
    "domain_di_judul", "domain_dengan_copyright", "domain_terdaftar_whois", "catatan_dns",
    "indeks_google"]
RATIO_COLS = ["formulir_login", "rasio_digit_url", "rasio_digit_host", "rasio_hyperlink_internal",
              "rasio_hyperlink_eksternal", "rasio_error_eksternal"]
COUNT_COLS = {  # kolom: nilai maksimum sintetis
    "panjang_url": 300, "panjang_hostname": 60, "jumlah_titik": 8, "jumlah_tanda_hubung": 6,
    "jumlah_at": 2, "jumlah_tanda_tanya": 2, "jumlah_dan": 4, "jumlah_sama_dengan": 4,
    "jumlah_garis_bawah": 4, "jumlah_persen": 3, "jumlah_garis_miring": 10, "jumlah_titik_dua": 3,
    "jumlah_koma": 1, "jumlah_titik_koma": 2, "jumlah_dolar": 1, "jumlah_spasi": 2, "jumlah_www": 2,
    "jumlah_com": 2, "http_di_path": 2, "jumlah_subdomain": 3, "jumlah_redirect": 3,
    "panjang_kata_mentah": 40, "pengulangan_karakter": 20, "kata_terpendek_mentah": 5,
    "kata_terpendek_host": 8, "kata_terpendek_path": 6, "kata_terpanjang_mentah": 60,
    "kata_terpanjang_host": 30, "kata_terpanjang_path": 50, "petunjuk_phishing": 3,
    "laporan_statistik": 2, "jumlah_hyperlink": 400, "jumlah_css_eksternal": 10,
    "durasi_registrasi_domain": 5000, "usia_domain": 9000, "lalu_lintas_web": 10**6,
    "peringkat_halaman": 10, "rata_kata_mentah": 20, "rata_kata_host": 15, "rata_kata_path": 30,
    "rasio_redirect_eksternal": 1, "tautan_dalam_tag": 100, "rasio_media_internal": 100,
    "rasio_media_eksternal": 100, "anchor_aman": 100}


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    cols = {}
    for c in BIN_COLS:                       # flag biner yang sebagian berkorelasi dengan y
        p = 0.15 + 0.5 * y * rng.random()
        cols[c] = (rng.random(n) < p).astype(float)
    for c in RATIO_COLS:
        cols[c] = rng.random(n)
    for c, hi in COUNT_COLS.items():
        cols[c] = rng.integers(0, hi + 1, n).astype(float)
    for c in ("usia_domain", "durasi_registrasi_domain"):   # sentinel -1 = WHOIS tidak diketahui
        cols[c][rng.random(n) < 0.15] = -1.0
    return pd.DataFrame(cols), y


class TestFeatureBuilder(unittest.TestCase):
    def setUp(self):
        self.X, self.y = make_data()

    def test_default_off_is_unchanged(self):
        a = PhishingPreprocessor(mode="scaled").fit(self.X).transform(self.X)
        b = PhishingPreprocessor(mode="scaled", feature_groups=None).fit(self.X, self.y).transform(self.X)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(any(c.startswith("fe_") for c in a.columns))

    def test_groups_add_columns_without_nan_in_scaled(self):
        for g in FEATURE_GROUPS:
            prep = PhishingPreprocessor(mode="scaled", feature_groups=[g]).fit(self.X, self.y)
            Z = prep.transform(self.X, as_numpy=True)
            self.assertTrue(np.isfinite(Z).all(), g)
            self.assertTrue(any(c.startswith("fe_") for c in prep.get_feature_names()), g)

    def test_flag_count_needs_y(self):
        with self.assertRaises(ValueError):
            PhishingPreprocessor(mode="scaled", feature_groups=["flag_count"]).fit(self.X)

    def test_bins_use_train_only(self):
        tr, va = self.X.iloc[:300], self.X.iloc[300:].copy()
        fe = PhishingFeatureBuilder(["binning"]).fit(tr, self.y[:300])
        edges = {c: list(e) for c, e in fe.bin_edges_.items()}
        va["panjang_url"] = 10**6                      # nilai ekstrem di validasi
        fe.transform(va)
        self.assertEqual(edges, {c: list(e) for c, e in fe.bin_edges_.items()})

    def test_transform_row_independent(self):
        prep = PhishingPreprocessor(mode="scaled", feature_groups=REC).fit(self.X, self.y)
        full = prep.transform(self.X, as_numpy=True)
        part = prep.transform(self.X.iloc[:37], as_numpy=True)
        np.testing.assert_array_equal(full[:37], part)

    def test_save_load_identical(self):
        prep = PhishingPreprocessor(mode="scaled", feature_groups=REC, select_top_k=20).fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "prep.json")
            prep.save(path)
            again = PhishingPreprocessor.load(path)
        np.testing.assert_array_equal(prep.transform(self.X, as_numpy=True),
                                      again.transform(self.X, as_numpy=True))
        self.assertEqual(len(again.get_feature_names()), 20)

    def test_binary_auc_with_ties(self):
        # Hitung manual: pasangan (pos, neg) dengan skor pos > neg = 1, seri = 0,5.
        y = np.array([0, 0, 1, 1, 1])
        s = np.array([0.1, 0.5, 0.5, 0.8, 0.9])
        self.assertAlmostEqual(binary_auc(y, s), (2 + 1.5 + 2) / 6)


if __name__ == "__main__":
    unittest.main()
