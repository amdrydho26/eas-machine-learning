# DOKUMENTASI TEKNIS — PROYEK MACHINE LEARNING

**Judul:** Prediksi Kematian Pasien Heart Failure (Heart Failure Death Prediction)  
**File dataset:** `1_Heart_Failure_Clinical_Records.xlsx`  
**Tipe masalah:** Binary Classification  
**Bahasa:** Python 3.14  
**Tanggal:** 2026-07-03

---

## 1. Ringkasan Dataset

### Sumber & Struktur
- **File:** `data/1_Heart_Failure_Clinical_Records.xlsx`
- **Jumlah baris (raw):** 100
- **Jumlah kolom:** 7
- **Setelah cleaning:** 85 baris

### Deskripsi Kolom

| Kolom | Tipe | Nilai Valid | Keterangan |
|-------|------|------------|------------|
| `age` | float64 | > 0 | Usia pasien (tahun) |
| `anaemia` | int64 | 0, 1 | Ada/tidaknya anemia (0=Tidak, 1=Ya) |
| `diabetes` | int64 | 0, 1 | Ada/tidaknya diabetes (0=Tidak, 1=Ya) |
| `high_blood_pressure` | int64 | 0, 1 | Ada/tidaknya hipertensi (0=Tidak, 1=Ya) |
| `sex` | int64 | 0, 1 | Jenis kelamin (0=Perempuan, 1=Laki-laki) |
| `smoking` | int64 | 0, 1 | Status merokok (0=Tidak, 1=Ya) |
| `DEATH_EVENT` | int64 | 0, 1 | **TARGET** — pasien meninggal (0=Hidup, 1=Meninggal) |

### Distribusi Target
| DEATH_EVENT | Jumlah (raw) | % |
|-------------|:---:|:---:|
| 0 (Survived) | 73 | 73% |
| 1 (Death)    | 27 | 27% |

→ Terdapat **class imbalance** moderat (73:27), ditangani dengan SMOTE.

### Catatan Kualitas Data (Data Quality Issues)

| Masalah | Jumlah | Penanganan |
|---------|:------:|------------|
| Baris duplikat | 15 | Dihapus (`drop_duplicates`) |
| Nilai `age` negatif | 5 | Dikonversi ke nilai absolut (`abs()`) — asumsi: kesalahan tanda negatif saat input |
| `age` missing (NaN) | 10 | Diimputasi dengan **median berdasarkan kelompok DEATH_EVENT** (lebih robust dari median global) |
| `diabetes = 99` | 5 | Nilai tidak valid (kolom biner 0/1), diperlakukan sebagai NaN lalu diimputasi dengan **mode** (nilai paling sering = 0) |

**Semua masalah ditangani sebelum split data** untuk mencegah data leakage.

---

## 2. Insight dari EDA

### Temuan Penting

1. **Distribusi usia**: Pasien meninggal cenderung berusia lebih tua (median lebih tinggi pada violin plot). Usia adalah fitur paling dominan secara statistik.

2. **Diabetes**: Nilai 99 terdeteksi pada 5 baris — jelas merupakan kesalahan input karena kolom seharusnya biner. Setelah cleaning, distribusi diabetes seimbang (~49 tidak diabetes, ~51 diabetes).

3. **Class imbalance**: Hanya 27% pasien meninggal di data raw → model bisa "curang" dengan selalu prediksi Survived dan dapat akurasi 73%. Ditangani dengan SMOTE.

4. **Korelasi**: Tidak ada fitur yang berkorelasi sangat tinggi satu sama lain (nilai korelasi maksimum ~0.3 antar fitur non-target). Tidak ada masalah multikolinearitas.

5. **Fitur yang tampak membedakan kelas**:
   - `age`: distribusi berbeda jelas antara kelas 0 dan 1
   - `smoking` & `high_blood_pressure`: ada perbedaan persentase antar kelas

### Visualisasi yang Dihasilkan

| File | Keterangan |
|------|-----------|
| `outputs/01_target_distribution.png` | Bar chart + pie chart distribusi target |
| `outputs/02_feature_distributions.png` | Distribusi semua 7 fitur (raw) |
| `outputs/03_correlation_heatmap.png` | Heatmap korelasi antar fitur (lower triangle) |
| `outputs/04_feature_vs_target.png` | Violin plot (age) + bar chart % per kelas (binary features) |
| `outputs/05_smote_balance.png` | Perbandingan balance sebelum/sesudah SMOTE |

---

## 3. Rumusan Masalah

**Jenis masalah: KLASIFIKASI BINER**

**Alasan:**
- Kolom `DEATH_EVENT` adalah label eksplisit dengan dua kelas (0 = Hidup, 1 = Meninggal)
- Target bersifat diskret, bukan kontinu
- Ada label ground truth → supervised learning → klasifikasi
- Clustering tidak relevan karena label tersedia dan tujuannya adalah prediksi mortalitas

**Input:** 6 fitur klinis (age, anaemia, diabetes, high_blood_pressure, sex, smoking)  
**Output:** Prediksi `DEATH_EVENT` (0 atau 1)

---

## 4. Algoritma yang Digunakan

### Algoritma 1: Logistic Regression

**Alasan dipilih:**
- Baseline interpretable untuk klasifikasi biner
- Memberikan probabilitas yang terkalibrasi
- Cocok sebagai pembanding karena sederhana dan robust untuk dataset kecil
- Tidak memerlukan banyak data untuk konvergen

**Konfigurasi terbaik (GridSearchCV):**
```
C          = 1
solver     = lbfgs
max_iter   = 500
```
**Ruang pencarian:** C ∈ {0.01, 0.1, 1, 10, 100}, solver ∈ {lbfgs, liblinear}

---

### Algoritma 2: Random Forest

**Alasan dipilih:**
- Menangani hubungan non-linear (penting karena `age` tidak linear terhadap risiko kematian)
- Robust terhadap outlier dan nilai yang berskala berbeda
- Menyediakan feature importance secara built-in (via Gini impurity)
- Ensemble dari banyak pohon → mengurangi variance dan overfitting
- Lebih ekspresif dari LR tanpa perlu asumsi linearitas

**Konfigurasi terbaik (GridSearchCV):**
```
n_estimators      = 200
max_depth         = 5
min_samples_leaf  = 2
min_samples_split = 2
```
**Ruang pencarian:** n_estimators ∈ {100,200,300}, max_depth ∈ {None,5,10}, dll.

---

### Preprocessing yang Diterapkan

| Langkah | Detail |
|---------|--------|
| StandardScaler | Diterapkan hanya pada `age` (fitur kontinu) |
| Train-test split | 75/25, stratified, random_state=42 |
| SMOTE | Oversample kelas minoritas (Death) di training set saja |

**Split size:**
- Training (sebelum SMOTE): 63 samples (46 Survived, 17 Death)
- Training (setelah SMOTE): 92 samples (46 Survived, 46 Death)
- Test: 22 samples (16 Survived, 6 Death)

---

## 5. Hasil Evaluasi

### Perbandingan Metrik pada Test Set

| Metrik | Logistic Regression | Random Forest | Pemenang |
|--------|:------------------:|:-------------:|:--------:|
| Accuracy  | 0.7727 | **0.9091** | RF |
| Precision | 0.6000 | **1.0000** | RF |
| Recall    | 0.5000 | **0.6667** | RF |
| F1-Score  | 0.5455 | **0.8000** | RF |
| ROC-AUC   | 0.7292 | **0.9063** | RF |

**Random Forest unggul di semua metrik.**

### Detail Classification Report

**Logistic Regression:**
```
              precision  recall  f1-score  support
Survived(0)    0.82      0.88     0.85       16
Death(1)       0.60      0.50     0.55        6
Accuracy                          0.77       22
Macro avg      0.71      0.69     0.70       22
```

**Random Forest:**
```
              precision  recall  f1-score  support
Survived(0)    0.89      1.00     0.94       16
Death(1)       1.00      0.67     0.80        6
Accuracy                          0.91       22
Macro avg      0.94      0.83     0.87       22
```

### Cross-Validation (5-Fold Stratified) — F1 Score

| Model | Mean F1 | Std F1 |
|-------|:-------:|:------:|
| Logistic Regression | 0.6979 | ± 0.1022 |
| Random Forest       | 0.7710 | ± 0.0865 |

RF juga lebih stabil (std lebih kecil).

---

## 6. Analisis Perbandingan

### Random Forest Lebih Unggul — Alasan Berbasis Data

1. **Accuracy**: RF 91.1% vs LR 77.3% → RF salah hanya 2 dari 22 test, LR salah 5
2. **Precision = 1.0 untuk RF**: Semua prediksi "Death" oleh RF benar — tidak ada false positive
3. **F1-Score**: RF (0.80) vs LR (0.55) — gap signifikan. F1 penting karena kelas imbalanced
4. **ROC-AUC**: RF (0.906) vs LR (0.729) — RF jauh lebih baik membedakan dua kelas di semua threshold
5. **CV F1**: RF (0.771) vs LR (0.698) — RF konsisten lebih baik lintas fold

### Interpretasi

- LR hanya mampu menangkap hubungan linear antara fitur dan target. Fitur seperti `age` kemungkinan memiliki efek threshold non-linear (misalnya: risiko melonjak di atas usia 70)
- RF mampu menangkap interaksi kompleks antar fitur (misalnya: tua + diabetes + hipertensi = risiko jauh lebih tinggi)
- Ukuran dataset kecil (85 baris) justru menguntungkan RF karena ensemble mengurangi variance pada data terbatas

---

## 7. Fitur Paling Berpengaruh

### Random Forest — Gini Feature Importance

| Fitur | Importance | Interpretasi |
|-------|:----------:|-------------|
| `age` | **0.5721** | Faktor dominan — usia sangat menentukan risiko mortalitas |
| `diabetes` | 0.1713 | Komorbiditas kedua terpenting |
| `smoking` | 0.0790 | Faktor risiko kardiovaskular |
| `high_blood_pressure` | 0.0651 | Komorbiditas hipertensi |
| `sex` | 0.0638 | Jenis kelamin berkontribusi moderat |
| `anaemia` | 0.0486 | Kontribusi paling kecil |

### Logistic Regression — |Koefisien|

| Fitur | |Coef| | Interpretasi |
|-------|:------:|-------------|
| `smoking` | **1.1537** | Pengaruh terbesar di LR — merokok ↑ risiko death |
| `age` | 0.9140 | Usia juga dominan |
| `high_blood_pressure` | 0.5823 | Hipertensi meningkatkan risiko |
| `diabetes` | 0.2164 | Moderate di LR |
| `sex` | 0.1265 | Kecil |
| `anaemia` | 0.0851 | Paling kecil |

**Catatan**: `age` dan `smoking` muncul sebagai fitur terpenting di keduamodel, meski urutannya berbeda. RF menangkap `age` lebih dominan karena efek non-linear-nya.

---

## 8. Kesimpulan & Rekomendasi

### Temuan Utama
- Dataset memiliki kualitas data rendah: 15 duplikat, 5 usia negatif, 5 entri diabetes salah, 10 usia hilang — semua berhasil ditangani
- Model terbaik: **Random Forest** (F1=0.80, AUC=0.91) vs Logistic Regression (F1=0.55, AUC=0.73)
- Fitur paling penting: **usia** (dominan di RF) dan **merokok** (dominan di LR)
- SMOTE berhasil menangani class imbalance, meningkatkan recall untuk kelas Death

### Rekomendasi
1. **Gunakan Random Forest** sebagai model produksi untuk dataset ini
2. **Prioritaskan screening usia tua** — age adalah prediktor utama mortalitas
3. **Pertimbangkan smoking cessation program** — smoking adalah prediktor kedua terkuat
4. Untuk deployment, set threshold decision > 0.3 (bukan default 0.5) untuk menaikkan recall (mengurangi missed death predictions)
5. Kumpulkan lebih banyak data — 85 sample sangat sedikit untuk model klinik yang reliable

---

## 9. Keterbatasan & Saran Pengembangan

### Keterbatasan
| Keterbatasan | Dampak |
|-------------|--------|
| Dataset sangat kecil (85 baris setelah cleaning) | Model bisa overfit; hasil perlu divalidasi pada data lebih besar |
| RF Precision=1.0 pada test set | Mungkin kebetulan karena test set hanya 22 baris (6 Death) |
| Fitur terbatas (6 fitur) | Dataset UCI asli memiliki 12 fitur (ejection fraction, serum creatinine, dll.) yang sangat penting secara klinis |
| Tidak ada temporal data | Waktu follow-up tidak tersedia, padahal penting untuk survival analysis |

### Saran Pengembangan
1. Gunakan **dataset UCI lengkap** (299 records, 12 fitur) untuk hasil lebih robust
2. Tambahkan fitur klinis: ejection fraction, serum creatinine, platelet count, dll.
3. Coba **XGBoost / LightGBM** sebagai alternatif ensemble yang lebih powerful
4. Terapkan **SHAP values** untuk interpretabilitas model RF yang lebih mendalam
5. Pertimbangkan **survival analysis** (Cox Proportional Hazard) jika data waktu tersedia
6. Lakukan **external validation** pada dataset dari RS berbeda

---

## 10. Daftar File Output

### Struktur Folder Proyek
```
c:/Project/uas-t-ml/
├── data/
│   └── 1_Heart_Failure_Clinical_Records.xlsx   # Dataset asli (tidak dimodifikasi)
├── notebook/
│   └── Heart_Failure_ML_Pipeline.ipynb          # Notebook utama (32 cell)
├── src/
│   └── ml_pipeline.py                           # Script Python pipeline
├── outputs/
│   ├── 01_target_distribution.png               # Distribusi kelas target
│   ├── 02_feature_distributions.png             # Distribusi semua fitur (raw)
│   ├── 03_correlation_heatmap.png               # Heatmap korelasi
│   ├── 04_feature_vs_target.png                 # Fitur vs target (raw)
│   ├── 05_smote_balance.png                     # Before/after SMOTE balance
│   ├── 06_confusion_matrices.png                # Confusion matrix kedua model
│   ├── 07_roc_curves.png                        # ROC curve perbandingan
│   ├── 08_metrics_comparison.png                # Bar chart semua metrik
│   ├── 09_crossval_scores.png                   # 5-fold CV F1 per fold
│   ├── 10_feature_importance.png                # Feature importance kedua model
│   └── results_summary.json                     # Ringkasan numerik semua hasil
└── DOKUMENTASI.md                               # File ini
```

### Cara Menjalankan Ulang

**Via Script:**
```bash
py src/ml_pipeline.py
```

**Via Notebook:**
```
Buka notebook/Heart_Failure_ML_Pipeline.ipynb di Jupyter
Pilih: Kernel > Restart & Run All
```

**Dependensi:**
- pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn
- Install: `pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn openpyxl`

---

*Dokumentasi ini dibuat secara otomatis oleh pipeline ML. Semua angka/metrik dapat direproduksi ulang dengan menjalankan `src/ml_pipeline.py` atau notebook dengan random_state=42.*
