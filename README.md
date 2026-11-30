# Diagnosis Kanker Payudara - Klasifikasi dengan scikit-learn, joblib, dan Streamlit

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

Proyek **Ujian Tengah Semester Intelegensi Buatan** (Universitas Teknologi Bandung, Departemen Teknik Informatika, kelas TIF RM 23A) - **Kasus 2**. Tujuan: menentukan apakah sampel jaringan payudara **Ganas** atau **Jinak** dari 30 fitur numerik hasil pengukuran inti sel.

> **Disclaimer:** proyek ini untuk keperluan pembelajaran. Model bukan alat diagnosis klinis dan tidak boleh menggantikan pemeriksaan tenaga medis.

| | |
|---|---|
| Nama | _Rizky Maulana_ |
| NIM | _24552011345_ |
| Mata kuliah | Intelegensi Buatan (3 SKS) |
| Dosen | Muhammad Ikhwan Fathulloh, S.Kom. |
| Kasus | Kasus 2 (jumlah digit NIM = 32, 32 mod 10 = 2) |

## Daftar Isi
1. [Ringkasan hasil](#ringkasan-hasil)
2. [Struktur proyek](#struktur-proyek)
3. [Instalasi dan cara menjalankan](#instalasi-dan-cara-menjalankan)
4. [Dataset](#dataset)
5. [Metodologi](#metodologi)
6. [Hasil lengkap](#hasil-lengkap)
7. [Aplikasi Streamlit](#aplikasi-streamlit)
8. [Deploy dengan joblib](#deploy-dengan-joblib)
9. [Notebook Google Colab](#notebook-google-colab)
10. [Kepatuhan terhadap aturan UTS](#kepatuhan-terhadap-aturan-uts)
11. [Keterbatasan](#keterbatasan)
12. [Pemecahan masalah](#pemecahan-masalah)

---

## Ringkasan hasil

| Item | Nilai |
|---|---|
| Model terpilih | Logistic Regression + PCA (13 komponen, 95% varians) |
| Metrik utama | **Recall kelas Ganas** |
| Threshold keputusan | **0,29** (bukan 0,50) |
| Recall Ganas (test) | 0,976 |
| Precision Ganas (test) | 0,953 |
| ROC-AUC (test) | 0,997 |
| Kesalahan pada test | 1 False Negative, 2 False Positive dari 114 sampel |

---

## Struktur proyek

```
.
├── dataset/
│   └── kasus02_breast_cancer.csv        # 569 baris, 30 fitur + diagnosis
├── models/
│   ├── model_kanker_payudara.joblib     # pipeline + metadata (dibuat ulang oleh latih.py)
│   └── metrik.json                      # ringkasan CV, test, audit data
├── notebook/
│   └── kasus02_colab.ipynb              # training + menjalankan Streamlit di Colab
├── fitur.py                             # audit data, fitur baru, transformer seleksi korelasi
├── latih.py                             # split, CV, threshold, evaluasi test, simpan model
├── app.py                               # aplikasi Streamlit
├── laporan.md                           # laporan singkat (1-2 halaman)
├── requirements.txt
└── README.md
```

| File | Peran |
|---|---|
| `fitur.py` | `audit_data()` untuk audit; `tambah_fitur()` membuat 11 fitur baru; `PembuangKorelasi` membuang fitur berkorelasi tinggi (dihitung dari train saja) |
| `latih.py` | Membangun 4 pipeline, membandingkannya dengan CV, memilih threshold, mengevaluasi test satu kali, menyimpan artefak |
| `app.py` | UI Streamlit: input mentah, prediksi, probabilitas, metrik |

---

## Instalasi dan cara menjalankan

Prasyarat: Python 3.10 atau lebih baru.

### Lokal
```bash
git clone <url-repo-anda>
cd <nama-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

python latih.py                  # melatih, mengevaluasi, menyimpan ke models/
streamlit run app.py             # buka http://localhost:8501
```

`latih.py` akan mencetak audit data, hasil CV tiap model, model terpilih, threshold, laporan klasifikasi, dan confusion matrix. Jalankan `latih.py` lebih dulu; `app.py` menampilkan pesan error jika file model belum ada.

### Google Colab
Lihat [Notebook Google Colab](#notebook-google-colab).

---

## Dataset

- **File:** `dataset/kasus02_breast_cancer.csv`
- **Ukuran:** 569 baris x 31 kolom (30 fitur numerik + target `diagnosis`)
- **Target:** `Ganas` (212 sampel, ~37%) dan `Jinak` (357 sampel, ~63%)
- **Kelas positif** dalam kode: `Ganas` (dikodekan 1), `Jinak` = 0

Sepuluh ukuran dasar sel: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension`. Masing-masing tersedia dalam tiga bentuk:

| Bentuk | Penamaan | Arti |
|---|---|---|
| Rata-rata | `mean_<ukuran>` | Rata-rata ukuran pada seluruh sel |
| Galat standar | `<ukuran>_error` | Variasi (standard error) ukuran |
| Terburuk | `worst_<ukuran>` | Nilai terburuk/terbesar |

### Audit data

| Pemeriksaan | Hasil | Keputusan |
|---|---|---|
| Duplikat | 0 | Tetap dijaga di kode (`drop_duplicates`) |
| Missing value | 0 | Tetap memakai `SimpleImputer(median)` di pipeline agar aman untuk input baru dan fitur turunan |
| Nilai tidak wajar | Tidak ada nilai <= 0 pada fitur ukuran (radius, texture, perimeter, area) | Tidak ada yang dibuang |
| Tipe data | 30 kolom `float64`, 1 kolom teks (target) | Target dikodekan biner |
| Kolom ID / bocoran | Tidak ada | Semua 30 kolom dipakai sebagai kandidat fitur |
| Korelasi antarfitur | 21 pasangan dengan \|r\| > 0,90 dan 15 pasangan > 0,95 (mis. `mean_radius`-`mean_perimeter` r = 0,998) | Ditangani dengan seleksi fitur dan/atau PCA (lihat bawah) |

---

## Metodologi

### Alur pipeline

```
Data mentah (30 fitur)
   -> split train/test 80/20 (stratified, random_state=42)     <- dilakukan PERTAMA
   -> [Pipeline, di-fit hanya pada train / fold train]
        tambah_fitur  (30 -> 41 fitur)
        SimpleImputer (median)
        Jalur seleksi : PembuangKorelasi (|r|>0.95) -> StandardScaler
        Jalur PCA     : StandardScaler -> PCA (95% varians)
        Jalur tanpa reduksi (RF): tidak ada langkah tambahan
        Classifier (Logistic Regression / Random Forest)
   -> pemilihan model: 5-fold CV pada train
   -> pemilihan threshold: prediksi out-of-fold pada train
   -> fit akhir pada seluruh train -> evaluasi test (satu kali)
   -> joblib.dump
```

### 1. Feature engineering

Fitur baru (stateless, jadi aman dibuat di dalam pipeline):

| Fitur | Rumus | Alasan |
|---|---|---|
| `rasio_worst_mean_{radius, texture, area, concavity, concave_points}` (5) | `worst_x / mean_x` | Mengukur heterogenitas sel: sel ganas cenderung memiliki sel terburuk yang jauh lebih ekstrem dari rata-rata |
| `cv_{radius, area, concavity}` (3) | `x_error / mean_x` | Koefisien variasi: variabilitas relatif, bebas dari skala |
| `kebulatan_mean`, `kebulatan_worst` (2) | `area / perimeter^2` | Ukuran kebulatan; bentuk tidak beraturan menurunkan nilainya |
| `interaksi_concavity_points` (1) | `mean_concavity x mean_concave_points` | Tingkat dan jumlah cekungan yang menguat bersamaan |

Total: 30 fitur asli + 11 fitur baru = **41 fitur**. Pembagian dengan nol dicegah dengan `eps`; nilai tak hingga diubah menjadi `NaN` lalu diimputasi.

### 2. Strategi untuk fitur berkorelasi tinggi

Ukuran radius, perimeter, dan area secara geometris saling terkait, begitu pula varian `mean_` dan `worst_`. Tiga strategi dibandingkan:

| Strategi | Cara kerja | Catatan |
|---|---|---|
| Seleksi fitur | `PembuangKorelasi`: dari tiap pasangan \|r\| > 0,95 satu fitur dibuang; korelasi dihitung dari train di dalam pipeline | Mudah diinterpretasi, fitur yang tersisa tetap bermakna |
| Reduksi dimensi | `PCA(n_components=0.95)` setelah scaling, menghasilkan 13 komponen (PC1 menjelaskan ~42% varians) | Menghilangkan multikolinearitas sepenuhnya, tetapi komponen sulit diinterpretasi |
| Tanpa reduksi | Random Forest memakai semua fitur | Pohon relatif tahan korelasi; dipakai sebagai pembanding |

### 3. Model yang dibandingkan

| Nama | Reduksi | Classifier |
|---|---|---|
| LogReg + buang korelasi | Seleksi fitur | `LogisticRegression(max_iter=2000, class_weight="balanced")` |
| LogReg + PCA | PCA 95% | `LogisticRegression(max_iter=2000, class_weight="balanced")` |
| RandomForest + buang korelasi | Seleksi fitur | `RandomForestClassifier(n_estimators=300, class_weight="balanced")` |
| RandomForest (semua fitur) | Tidak ada | `RandomForestClassifier(n_estimators=300, class_weight="balanced")` |

Model dipilih berdasarkan jumlah **recall + ROC-AUC** rata-rata CV (5-fold stratified), dengan recall Ganas sebagai prioritas.

### 4. Metrik evaluasi dan alasan pemilihan

Pada konteks medis, **False Negative** (ganas diprediksi jinak) **lebih mahal** daripada False Positive: pasien ganas tidak segera ditangani, sedangkan False Positive umumnya hanya berujung pemeriksaan lanjutan.

| Metrik | Makna | Peran |
|---|---|---|
| **Recall Ganas** (sensitivitas) | Dari semua kasus ganas, berapa yang terdeteksi | **Utama** |
| Precision Ganas | Dari semua prediksi ganas, berapa yang benar | Menjaga agar alarm palsu tidak berlebihan |
| F1 Ganas | Rata-rata harmonik precision dan recall | Ringkasan keseimbangan |
| ROC-AUC | Kemampuan memisahkan kelas di semua threshold | Kualitas peringkat probabilitas |
| PR-AUC | Seperti ROC-AUC, lebih peka pada kelas positif | Pelengkap karena kelas tidak seimbang |
| Confusion matrix | Rincian TP, TN, FP, FN | Menunjukkan jenis kesalahan |

Accuracy tidak dijadikan acuan utama karena kelas tidak seimbang (63:37) dan karena kedua jenis kesalahan tidak setara biayanya.

### 5. Pemilihan threshold

Threshold bawaan 0,50 tidak memperhitungkan biaya kesalahan. Prosedurnya:
1. Hitung probabilitas out-of-fold pada data **train** (`cross_val_predict`).
2. Telusuri threshold 0,05 sampai 0,95.
3. Ambil threshold **tertinggi** yang masih memberi recall Ganas >= 0,98 (precision terbaik di antara yang memenuhi target).

Hasil: **0,29**. Test set tidak dipakai untuk menentukan threshold.

---

## Hasil lengkap

### Perbandingan model (5-fold CV pada data train)

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| LogReg + buang korelasi | 0,959 | 0,977 | 0,967 | 0,996 |
| **LogReg + PCA (terpilih)** | **0,971** | 0,965 | 0,968 | 0,996 |
| RandomForest + buang korelasi | 0,935 | 0,970 | 0,952 | 0,991 |
| RandomForest (semua fitur) | 0,959 | 0,948 | 0,953 | 0,991 |

Model linear unggul tipis di data ini; setelah standardisasi, batas kelas hampir linear. Perbedaan antar model kecil, jadi pemilihan sebaiknya tidak dibaca terlalu tegas.

### Evaluasi akhir pada data test (114 sampel, dievaluasi satu kali)

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Jinak | 0,99 | 0,97 | 0,98 | 72 |
| Ganas | 0,95 | 0,98 | 0,96 | 42 |

| Recall Ganas | Precision Ganas | F1 Ganas | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0,976 | 0,953 | 0,965 | 0,997 | 0,995 |

Confusion matrix (baris = aktual, kolom = prediksi):

| | Prediksi Jinak | Prediksi Ganas |
|---|---|---|
| **Aktual Jinak** | 70 (TN) | 2 (FP) |
| **Aktual Ganas** | 1 (FN) | 41 (TP) |

### Interpretasi
- 41 dari 42 kasus ganas terdeteksi; 1 terlewat (FN).
- 2 sampel jinak salah ditandai ganas (FP). Ini konsekuensi disengaja dari threshold rendah.
- ROC-AUC ~0,997 menunjukkan kedua kelas sangat terpisah berdasarkan fitur ukuran sel.
- Angka test berasal dari 114 sampel, sehingga satu kesalahan saja mengubah recall sekitar 2,4 poin persentase. Hasil CV lebih stabil sebagai acuan.

---

## Aplikasi Streamlit

Jalankan: `streamlit run app.py`

**Tab Prediksi**
- 30 input angka mentah, dikelompokkan menjadi *mean*, *error*, dan *worst*.
- Tombol **Isi contoh sampel Ganas / Jinak** dan **Reset (median)** untuk mencoba cepat.
- Tombol **Prediksi** menampilkan label, probabilitas Ganas dan Jinak, serta bar probabilitas.
- Label ditentukan dengan threshold 0,29: Ganas jika P(Ganas) >= 0,29.
- Fitur turunan dihitung otomatis oleh pipeline; pengguna hanya mengisi 30 nilai mentah.

**Tab Metrik evaluasi**
- Recall, precision, F1, ROC-AUC, dan PR-AUC pada data test.
- Confusion matrix.
- Tabel perbandingan model dari cross-validation.

---

## Deploy dengan joblib

`latih.py` menyimpan satu file `models/model_kanker_payudara.joblib` berisi dictionary:

| Kunci | Isi |
|---|---|
| `pipeline` | Pipeline lengkap (fitur, imputer, scaler, PCA/seleksi, classifier) |
| `threshold` | Threshold keputusan (0,29) |
| `nama_model` | Nama model terpilih |
| `fitur_input` | Urutan 30 kolom input mentah |
| `kelas` | `["Jinak", "Ganas"]` |
| `metrik_test` | Metrik test dan confusion matrix |
| `hasil_cv` | Hasil CV semua model |
| `fitur_dibuang_korelasi` | Fitur yang dibuang jika memakai seleksi korelasi |
| `rentang_fitur` | Min, median, max tiap fitur pada train (untuk nilai awal UI) |

Contoh pemakaian tanpa Streamlit:

```python
import joblib
import pandas as pd
import fitur  # wajib di-import agar joblib bisa memuat tambah_fitur / PembuangKorelasi

art = joblib.load("models/model_kanker_payudara.joblib")
df = pd.read_csv("dataset/kasus02_breast_cancer.csv")
X = df[art["fitur_input"]].head(5)

proba_ganas = art["pipeline"].predict_proba(X)[:, 1]
label = ["Ganas" if p >= art["threshold"] else "Jinak" for p in proba_ganas]
print(list(zip(proba_ganas.round(3), label)))
```

---

## Notebook Google Colab

File: `notebook/kasus02_colab.ipynb`

1. Buka notebook di Colab (Upload notebook, atau *Open in Colab* dari GitHub).
2. Jalankan sel dari atas ke bawah.
3. Upload `kasus02_breast_cancer.csv` saat diminta.
4. Notebook menulis `fitur.py`, `latih.py`, dan `app.py`, menjalankan pelatihan, lalu membuka Streamlit lewat **localtunnel**.
5. Buka URL yang tercetak. Jika diminta password, isi dengan IP publik yang ditampilkan di output sel.

---

## Kepatuhan terhadap aturan UTS

| Aturan | Pemenuhan |
|---|---|
| Split sebelum imputasi, scaling, encoding | `train_test_split` dilakukan pertama; semua preprocessing di dalam `Pipeline` |
| Statistik preprocessing dari train saja | Imputer, scaler, PCA, dan `PembuangKorelasi` di-fit hanya pada train/fold train |
| Kolom fitur ditentukan dan dijelaskan | Seluruh 30 kolom dipakai; tidak ada ID, kolom pasca-kejadian, atau kolom redundan yang dibuang secara manual (redundansi ditangani oleh seleksi korelasi/PCA) |
| Evaluasi test satu kali | Test hanya dipakai pada fit akhir |
| Pemilihan model dengan CV di train | 5-fold stratified CV; threshold juga dari out-of-fold train |
| Model di `models/`, tanpa kredensial atau path absolut | Path dihitung relatif dengan `Path(__file__)` |
| Minimal dua algoritma, pipeline scikit-learn | Logistic Regression dan Random Forest |
| Deliverables | `fitur.py`, `latih.py`, `models/*.joblib`, `app.py`, notebook Colab, laporan |

---

## Keterbatasan

- Dataset kecil (569 sampel) dan hanya satu pembagian train/test; untuk estimasi lebih stabil dapat dipakai repeated/nested cross-validation.
- Tidak ada validasi eksternal pada data dari rumah sakit atau populasi lain.
- Threshold 0,29 dioptimalkan untuk recall >= 0,98 pada train; nilainya bisa bergeser bila data atau proporsi kelas berubah.
- Komponen PCA sulit diinterpretasi dibandingkan fitur asli.
- Model tidak dikalibrasi secara eksplisit, sehingga probabilitas sebaiknya dibaca sebagai skor relatif.
- Bukan alat medis.

## Pemecahan masalah

| Masalah | Solusi |
|---|---|
| `Model belum ada` di Streamlit | Jalankan `python latih.py` dulu |
| `AttributeError` saat `joblib.load` | Pastikan `import fitur` dan jalankan dari folder proyek |
| Peringatan versi scikit-learn saat memuat model | Gunakan versi scikit-learn yang sama dengan saat training, atau latih ulang |
| Colab meminta password tunnel | Gunakan IP publik yang dicetak oleh `curl ipv4.icanhazip.com` |
| Port 8501 terpakai | `streamlit run app.py --server.port 8502` |

## Teknologi
Python, pandas, NumPy, scikit-learn, joblib, Streamlit.

## Referensi
- Materi kuliah: [Artificial-Intelegent-Course-Bank](https://github.com/Muhammad-Ikhwan-Fathulloh/Artificial-Intelegent-Course-Bank)
- Dataset: [folder UTS/dataset](https://github.com/Muhammad-Ikhwan-Fathulloh/ArtificialIntelegent-Course-Bank/tree/main/UTS/dataset)
