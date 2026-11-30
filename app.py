"""Aplikasi Streamlit: Diagnosis Kanker Payudara (Kasus 2)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import fitur  # noqa: F401  (diperlukan agar joblib dapat memuat PembuangKorelasi/tambah_fitur)
from fitur import BASE, FITUR_MENTAH

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_kanker_payudara.joblib"
DATA_PATH = BASE_DIR / "dataset" / "kasus02_breast_cancer.csv"

st.set_page_config(page_title="Diagnosis Kanker Payudara", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def muat_contoh():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


if not MODEL_PATH.exists():
    st.error("Model belum ada. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

art = muat_model()
pipe, thr = art["pipeline"], art["threshold"]
rentang = art["rentang_fitur"]
contoh = muat_contoh()

st.title("Prediksi Diagnosis Kanker Payudara")
st.caption(f"Model: **{art['nama_model']}** | threshold Ganas = **{thr:.2f}** "
           "(dipilih agar recall Ganas tinggi). Alat bantu belajar, bukan alat diagnosis klinis.")

tab_pred, tab_metrik = st.tabs(["Prediksi", "Metrik evaluasi"])

with tab_pred:
    # nilai awal: median data train, atau contoh baris dari dataset
    if "nilai" not in st.session_state:
        st.session_state.nilai = {c: rentang[c][1] for c in FITUR_MENTAH}

    if contoh is not None:
        c1, c2, c3 = st.columns(3)
        if c1.button("Isi contoh sampel Ganas"):
            st.session_state.nilai = contoh[contoh["diagnosis"] == "Ganas"][FITUR_MENTAH].iloc[0].to_dict()
        if c2.button("Isi contoh sampel Jinak"):
            st.session_state.nilai = contoh[contoh["diagnosis"] == "Jinak"][FITUR_MENTAH].iloc[0].to_dict()
        if c3.button("Reset (median)"):
            st.session_state.nilai = {c: rentang[c][1] for c in FITUR_MENTAH}

    input_user = {}
    for grup, prefix, sufiks in [("Rata-rata sel (mean)", "mean_", ""),
                                 ("Galat standar (error)", "", "_error"),
                                 ("Nilai terburuk (worst)", "worst_", "")]:
        with st.expander(grup, expanded=(prefix == "mean_")):
            kolom = st.columns(5)
            for i, b in enumerate(BASE):
                nama = f"{prefix}{b}{sufiks}"
                lo, _, hi = rentang[nama]
                input_user[nama] = kolom[i % 5].number_input(
                    nama, min_value=0.0, max_value=float(hi * 3 + 1e-6),
                    value=float(min(max(st.session_state.nilai[nama], 0.0), hi * 3)),
                    format="%.5f", key=f"in_{nama}")

    if st.button("Prediksi", type="primary"):
        X = pd.DataFrame([input_user])[art["fitur_input"]]
        p_ganas = float(pipe.predict_proba(X)[0, 1])
        label = "Ganas" if p_ganas >= thr else "Jinak"
        (st.error if label == "Ganas" else st.success)(f"Prediksi: **{label}**")
        a, b = st.columns(2)
        a.metric("Probabilitas Ganas", f"{p_ganas:.1%}")
        b.metric("Probabilitas Jinak", f"{1 - p_ganas:.1%}")
        st.progress(min(max(p_ganas, 0.0), 1.0))
        st.dataframe(pd.DataFrame({"Kelas": ["Jinak", "Ganas"],
                                   "Probabilitas": [1 - p_ganas, p_ganas]}), hide_index=True)
        st.caption(f"Keputusan Ganas jika probabilitas >= {thr:.2f}, bukan 0,50.")

with tab_metrik:
    m = art["metrik_test"]
    st.subheader("Hasil pada data test (dievaluasi satu kali)")
    k = st.columns(5)
    k[0].metric("Recall Ganas (utama)", f"{m['recall_ganas']:.3f}")
    k[1].metric("Precision Ganas", f"{m['precision_ganas']:.3f}")
    k[2].metric("F1 Ganas", f"{m['f1_ganas']:.3f}")
    k[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    k[4].metric("PR-AUC", f"{m['pr_auc']:.3f}")
    cm = pd.DataFrame(m["confusion_matrix"],
                      index=[f"Aktual {c}" for c in m["urutan_kelas"]],
                      columns=[f"Prediksi {c}" for c in m["urutan_kelas"]])
    st.write("Confusion matrix")
    st.dataframe(cm)
    st.subheader("Perbandingan model (cross-validation 5-fold pada data train)")
    st.dataframe(pd.DataFrame(art["hasil_cv"]).T.round(4))
    st.write(f"Fitur dibuang karena korelasi tinggi: {len(art['fitur_dibuang_korelasi'])} "
             "(hanya relevan jika model memakai seleksi korelasi).")
