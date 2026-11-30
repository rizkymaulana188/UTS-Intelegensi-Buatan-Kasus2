"""Pelatihan, evaluasi, dan penyimpanan model (Kasus 2)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fitur import (FITUR_MENTAH, KELAS, TARGET, PembuangKorelasi, audit_data,
                   tambah_fitur)

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "dataset" / "kasus02_breast_cancer.csv"
MODEL_DIR = BASE_DIR / "models"
TARGET_RECALL = 0.98  # recall Ganas minimum saat memilih threshold


def bangun_pipeline(clf, reduksi="korelasi"):
    langkah = [
        ("fitur", FunctionTransformer(tambah_fitur)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    # SimpleImputer mengembalikan array -> kembalikan jadi DataFrame utk seleksi
    if reduksi == "korelasi":
        langkah = [
            ("fitur", FunctionTransformer(tambah_fitur)),
            ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
            ("korelasi", PembuangKorelasi(0.95)),
            ("scaler", StandardScaler()),
        ]
    elif reduksi == "pca":
        langkah.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    langkah.append(("clf", clf))
    return Pipeline(langkah)


def main():
    df = pd.read_csv(DATA)
    audit = audit_data(df)
    print("AUDIT:", audit)
    df = df.drop_duplicates().reset_index(drop=True)

    X = df[FITUR_MENTAH]
    y = (df[TARGET] == "Ganas").astype(int)

    # 1) SPLIT DULU, sebelum imputasi/scaling/seleksi apa pun
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    kandidat = {
        "LogReg + buang korelasi": bangun_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), "korelasi"),
        "LogReg + PCA": bangun_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), "pca"),
        "RandomForest + buang korelasi": bangun_pipeline(
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1), "korelasi"),
        "RandomForest (semua fitur)": bangun_pipeline(
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1), "none"),
    }

    # 2) Pemilihan model: cross-validation di data TRAIN saja
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    hasil_cv = {}
    for nama, pipe in kandidat.items():
        r = cross_validate(pipe, X_tr, y_tr, cv=cv,
                           scoring=["recall", "precision", "f1", "roc_auc"])
        hasil_cv[nama] = {k.replace("test_", ""): float(v.mean())
                          for k, v in r.items() if k.startswith("test_")}
        print(f"{nama:32s}", {k: round(v, 4) for k, v in hasil_cv[nama].items()})

    # Pilih: recall tertinggi, imbang dengan ROC-AUC (utama: recall Ganas)
    terbaik = max(hasil_cv, key=lambda n: (round(hasil_cv[n]["recall"] + hasil_cv[n]["roc_auc"], 4)))
    print("MODEL TERPILIH:", terbaik)
    pipe = kandidat[terbaik]

    # 3) Threshold dipilih dari prediksi out-of-fold di TRAIN (bukan test)
    proba_oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    kandidat_thr = np.round(np.arange(0.05, 0.96, 0.01), 2)
    layak = [t for t in kandidat_thr
             if recall_score(y_tr, proba_oof >= t) >= TARGET_RECALL]
    # di antara yang memenuhi recall target, ambil threshold tertinggi (presisi terbaik)
    threshold = float(max(layak)) if layak else 0.5
    print("THRESHOLD:", threshold)

    # 4) Fit akhir pada seluruh train, evaluasi test SATU kali
    pipe.fit(X_tr, y_tr)
    proba_te = pipe.predict_proba(X_te)[:, 1]
    pred_te = (proba_te >= threshold).astype(int)
    cm = confusion_matrix(y_te, pred_te)
    metrik = {
        "recall_ganas": float(recall_score(y_te, pred_te)),
        "precision_ganas": float(precision_score(y_te, pred_te)),
        "f1_ganas": float(f1_score(y_te, pred_te)),
        "roc_auc": float(roc_auc_score(y_te, proba_te)),
        "pr_auc": float(average_precision_score(y_te, proba_te)),
        "confusion_matrix": cm.tolist(),
        "urutan_kelas": KELAS,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    print(classification_report(y_te, pred_te, target_names=KELAS))
    print("Confusion matrix [baris=aktual, kolom=prediksi] (Jinak, Ganas):\n", cm)
    print({k: round(v, 4) for k, v in metrik.items() if isinstance(v, float)})

    dibuang = list(pipe.named_steps["korelasi"].dibuang_) if "korelasi" in pipe.named_steps else []
    MODEL_DIR.mkdir(exist_ok=True)
    artefak = {
        "pipeline": pipe,
        "threshold": threshold,
        "nama_model": terbaik,
        "fitur_input": FITUR_MENTAH,
        "kelas": KELAS,
        "metrik_test": metrik,
        "hasil_cv": hasil_cv,
        "fitur_dibuang_korelasi": dibuang,
        "rentang_fitur": {c: [float(X_tr[c].min()), float(X_tr[c].median()), float(X_tr[c].max())]
                          for c in FITUR_MENTAH},
    }
    joblib.dump(artefak, MODEL_DIR / "model_kanker_payudara.joblib")
    (MODEL_DIR / "metrik.json").write_text(json.dumps(
        {"model": terbaik, "threshold": threshold, "cv": hasil_cv, "test": metrik, "audit": {k: str(v) for k, v in audit.items()}},
        indent=2, ensure_ascii=False))
    print("Tersimpan di models/")


if __name__ == "__main__":
    main()
