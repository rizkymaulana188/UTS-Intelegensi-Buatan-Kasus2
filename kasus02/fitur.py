"""Feature engineering untuk Kasus 2: Diagnosis Kanker Payudara."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "diagnosis"
POSITIF = "Ganas"          # kelas positif (yang tidak boleh terlewat)
KELAS = ["Jinak", "Ganas"]  # 0 = Jinak, 1 = Ganas
BASE = ["radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry",
        "fractal_dimension"]
FITUR_MENTAH = ([f"mean_{b}" for b in BASE] + [f"{b}_error" for b in BASE]
                + [f"worst_{b}" for b in BASE])


def audit_data(df: pd.DataFrame) -> dict:
    """Audit: duplikat, missing, nilai tidak wajar, tipe data."""
    num = df[FITUR_MENTAH]
    return {
        "bentuk": df.shape,
        "duplikat": int(df.duplicated().sum()),
        "missing_total": int(df.isna().sum().sum()),
        "tipe_data": df.dtypes.astype(str).value_counts().to_dict(),
        "nilai_<=0_pada_fitur_ukuran": int((num[[c for c in FITUR_MENTAH
                                   if "smoothness" not in c and "concav" not in c
                                   and "compact" not in c and "concave" not in c
                                   and "symmetry" not in c and "fractal" not in c]] <= 0).sum().sum()),
        "distribusi_target": df[TARGET].value_counts().to_dict(),
    }


def tambah_fitur(X: pd.DataFrame) -> pd.DataFrame:
    """Buat fitur baru (stateless, aman dipakai sebelum/sesudah split).

    - Rasio worst/mean: seberapa buruk sel terburuk dibanding rata-rata
      (heterogenitas sel; sel ganas cenderung lebih bervariasi).
    - Rasio error/mean (koefisien variasi): variabilitas relatif ukuran.
    - area/perimeter^2: ukuran kebulatan sel (kompak vs tidak beraturan).
    - concavity x concave_points: interaksi tingkat & jumlah cekungan.
    """
    X = X.copy()
    eps = 1e-9
    for b in ["radius", "texture", "area", "concavity", "concave_points"]:
        X[f"rasio_worst_mean_{b}"] = X[f"worst_{b}"] / (X[f"mean_{b}"] + eps)
    for b in ["radius", "area", "concavity"]:
        X[f"cv_{b}"] = X[f"{b}_error"] / (X[f"mean_{b}"] + eps)
    X["kebulatan_mean"] = X["mean_area"] / (X["mean_perimeter"] ** 2 + eps)
    X["kebulatan_worst"] = X["worst_area"] / (X["worst_perimeter"] ** 2 + eps)
    X["interaksi_concavity_points"] = X["mean_concavity"] * X["mean_concave_points"]
    return X.replace([np.inf, -np.inf], np.nan)


class PembuangKorelasi(BaseEstimator, TransformerMixin):
    """Buang fitur yang berkorelasi |r| > ambang. Dihitung dari data TRAIN saja
    (di dalam Pipeline -> hanya fit pada fold train)."""

    def __init__(self, ambang=0.95):
        self.ambang = ambang

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.kolom_ = list(X.columns)
        corr = X.corr().abs()
        atas = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.dibuang_ = [c for c in atas.columns if (atas[c] > self.ambang).any()]
        self.dipakai_ = [c for c in self.kolom_ if c not in self.dibuang_]
        return self

    def transform(self, X):
        return pd.DataFrame(X, columns=self.kolom_)[self.dipakai_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.dipakai_)
