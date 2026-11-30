# Diagnosis Kanker Payudara 

Proyek UTS **Intelegensi Buatan** (Universitas Teknologi Bandung, TIF RM 23A) - Kasus 2: klasifikasi sampel jaringan payudara menjadi **Ganas** atau **Jinak** dari 30 fitur hasil pengukuran sel.

> Proyek ini untuk keperluan belajar, bukan alat diagnosis klinis.

**Nama:*Rizky Maulana* _isi TIF RM 23A_ | **NIM:** _isi 24552011345_**

## Fitur utama
- Feature engineering dengan audit data dan fitur baru (rasio worst/mean, koefisien variasi, kebulatan, interaksi concavity)
- Perbandingan 4 pipeline scikit-learn (Logistic Regression dan Random Forest) dengan 5-fold cross-validation
- Penanganan fitur berkorelasi tinggi: seleksi fitur (|r| > 0,95) vs PCA
- Metrik utama **recall kelas Ganas** dengan threshold keputusan yang dipilih dari prediksi out-of-fold
- Aplikasi **Streamlit** (prediksi, probabilitas, metrik evaluasi) dan notebook **Google Colab**

## Struktur proyek
```
.
├── dataset/
│   └── kasus02_breast_cancer.csv
├── models/
│   ├── model_kanker_payudara.joblib   # dibuat ulang oleh latih.py
│   └── metrik.json
├── notebook/
│   └── kasus02_colab.ipynb
├── fitur.py            # fungsi feature engineering
├── latih.py            # pelatihan, evaluasi, penyimpanan model
├── app.py              # aplikasi Streamlit
├── laporan.md          # laporan singkat
└── requirements.txt
```

## Cara menjalankan

### Lokal
```bash
git clone <url-repo-anda>
cd <nama-repo>
pip install -r requirements.txt
python latih.py          # melatih dan menyimpan model ke models/
streamlit run app.py     # membuka aplikasi di http://localhost:8501
```

### Google Colab
Buka `notebook/kasus02_colab.ipynb` di Colab, upload `kasus02_breast_cancer.csv` saat diminta, lalu jalankan semua sel. Sel terakhir menjalankan Streamlit lewat localtunnel (gunakan IP publik yang tercetak sebagai password jika diminta).

## Metodologi
1. **Split dahulu:** data dibagi 80/20 (stratified, `random_state=42`) sebelum imputasi, scaling, seleksi fitur, atau PCA. Semua langkah ada di dalam `Pipeline`, sehingga statistiknya hanya dari data train.
2. **Pemilihan model:** cross-validation 5-fold pada data train saja.
3. **Evaluasi:** data test dipakai satu kali pada model akhir.
4. **Threshold:** nilai tertinggi yang menjaga recall Ganas >= 0,98 pada prediksi out-of-fold di train (hasil: **0,29**). False Negative (ganas terprediksi jinak) dianggap lebih mahal daripada False Positive.

## Hasil

Cross-validation 5-fold (data train):

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg + buang korelasi | 0,959 | 0,977 | 0,967 | 0,996 |
| **LogReg + PCA (terpilih)** | **0,971** | 0,965 | 0,968 | 0,996 |
| RandomForest + buang korelasi | 0,935 | 0,970 | 0,952 | 0,991 |
| RandomForest (semua fitur) | 0,959 | 0,948 | 0,953 | 0,991 |

Data test (114 sampel):

| Recall Ganas | Precision Ganas | F1 Ganas | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0,976 | 0,953 | 0,965 | 0,997 | 0,995 |

Confusion matrix (baris = aktual, kolom = prediksi):

| | Prediksi Jinak | Prediksi Ganas |
|---|---|---|
| **Aktual Jinak** | 70 | 2 |
| **Aktual Ganas** | 1 | 41 |

Detail analisis ada di [laporan.md](laporan.md).

## Teknologi
Python, pandas, NumPy, scikit-learn, joblib, Streamlit.

## Catatan
- Test set hanya 114 sampel, sehingga metrik test memiliki ketidakpastian; hasil CV lebih stabil sebagai acuan.
- File `.joblib` dibuat ulang setiap `latih.py` dijalankan. Gunakan versi scikit-learn yang sama saat memuat model.
