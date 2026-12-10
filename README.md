# 🍅 Sistem Klasifikasi Kematangan Tomat (SVM + HSI)

Sistem identifikasi tingkat kematangan buah tomat berdasarkan citra. Menerapkan
metode **HSI** (Hue, Saturation, Intensity) sesuai Jurnal Intechno Vol. 5 No. 1,
2023, yang dikembangkan menjadi ekstraksi **43 fitur HSI** + klasifikasi **SVM**.

- **Algoritma ML** : Support Vector Machine (SVM), kernel RBF/Linear
- **Ekstraksi fitur** : 43 fitur HSI (6 statistik + 34 histogram + 3 rasio warna)
- **Kelas** : Matang / Setengah Matang / Mentah
- **Preprocessing** : center-crop + resize 500×500
- **Evaluasi** : split per foto sumber + cross-validation + holdout test
- **Akurasi uji aktual** : ±79% (3 kelas, data uji 946 citra)

> Catatan: Versi awal memakai HSV + KNN. Implementasi saat ini memakai HSI dengan
> 43 fitur (dikembangkan dari perhitungan HSI pada artikel) + SVM. Lihat bagian
> **Hasil Evaluasi** di bawah.

---

## 📁 Struktur Proyek

```
Sistem_Kematangan_Tomat/
├── preprocessing.py              # Langkah 1: crop + resize 500x500
├── ekstraksi_hsi.py              # Langkah 2: 43 fitur HSI
├── build_dataset.py              # Langkah 3: susun dataset fitur (X, y, nama, grup)
├── svm_model.py                  # Langkah 4: pipeline SVM
├── evaluasi.py                   # Langkah 5: CV + holdout test + grafik
├── main.py                       # Jalankan seluruh pipeline
├── deteksi_multi.py              # Deteksi banyak buah + klasifikasi
├── app_streamlit.py              # Aplikasi web interaktif
├── crop_yolo.py                  # Utilitas potong dataset YOLO
├── generate_sample_dataset.py    # Dataset contoh sintetis
├── ekstraksi_hsv.py              # Legacy: HSV (implementasi alternatif)
├── knn.py                        # Legacy: KNN (implementasi awal)
├── requirements.txt
├── dataset/                      # citra per kelas
│   ├── matang/
│   ├── setengah_matang/
│   └── mentah/
└── hasil/                        # grafik & laporan evaluasi
```

---

## 🚀 Cara Menjalankan

### 0. Instal library

```bash
pip install -r requirements.txt
```

### 1. Siapkan dataset

Letakkan foto tomat di:

```
dataset/matang/
dataset/setengah_matang/
dataset/mentah/
```

### 2. Jalankan seluruh pipeline

```bash
python main.py
```

Pipeline otomatis: bangun dataset fitur → cross-validation → evaluasi holdout
→ simpan model `model_svm.joblib` → simpan grafik & laporan.

Paksa ekstraksi ulang fitur (mis. setelah mengganti dataset):

```bash
python main.py --rebuild
```

### 3. Langkah terpisah

| Perintah | Fungsi |
|---|---|
| `python preprocessing.py <citra>` | Uji preprocessing 1 citra |
| `python ekstraksi_hsi.py <citra>` | Uji ekstraksi 43 fitur |
| `python build_dataset.py` | Bangun `dataset_fitur.npz` |
| `python evaluasi.py` | Evaluasi + simpan model & grafik |
| `python main.py` | Semua langkah di atas |

### 4. Aplikasi web

```bash
streamlit run app_streamlit.py
```

Buka `http://localhost:8501`. Tersedia:

- **Mode Banyak Buah** — deteksi semua kandidat buah, lingkaran berwarna
  (🔴 Matang, 🟡 Setengah Matang, 🟢 Mentah), tabel keyakinan.
- **Mode 1 Buah** — klasifikasi satu buah + visualisasi tiap langkah
  (preprocessing, HSI, histogram, probabilitas SVM).

---

## 🧠 Cara Kerja Singkat

1. **Preprocessing** (`preprocessing.py`)
   - Ambil crop persegi di tengah citra, resize ke 500×500.

2. **Ekstraksi fitur** (`ekstraksi_hsi.py`) — total **43 fitur**:
   - **Statistik (6)**: mean/std H, S, I (H memakai *circular mean*).
   - **Histogram (34)**: histogram ternormalisasi H 18 bin, S 8 bin, I 8 bin.
   - **Rasio warna (3)**: Merah, Kuning/Oranye, Hijau.

3. **Klasifikasi** (`svm_model.py`)
   - `StandardScaler + SVC(kernel='rbf', C=1, gamma='scale')`.

4. **Evaluasi** (`evaluasi.py`)
   - Split **per foto sumber** (`grup`) agar potongan dari foto yang sama
     tidak bocor antara latih dan uji.
   - Pemilihan model memakai **cross-validation** pada data latih.
   - Akurasi akhir dilaporkan pada **holdout test** yang tidak dipakai
     memilih model.
   - Model final dilatih ulang pada seluruh data untuk aplikasi.
   - Output: `hasil/confusion_matrix.png`, `hasil/akurasi_per_model.png`,
     `hasil/laporan_evaluasi.txt`.

---

## 📊 Hasil Evaluasi

Dataset aktual: **3.819 citra** dari **840 foto sumber** (fitur HSI).

| Konfigurasi | Akurasi Cross-Validation |
|---|---|
| Linear (C=1) | 75,43% |
| **RBF (C=1)** | **76,65%** |
| RBF (C=10) | 76,51% |
| RBF (C=50) | 75,29% |

Akurasi holdout test model terbaik: **78,86%** (946 citra uji).

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Matang | 0,82 | 0,79 | 0,80 |
| Setengah Matang | 0,69 | 0,70 | 0,69 |
| Mentah | 0,84 | 0,86 | 0,85 |

---

## ⚠️ Batasan

- Segmentasi multi-buah memakai ambang HSV; tomat hijau yang sangat pucat/gelap
  atau buah yang saling menutup penuh masih bisa terlewat.
- Objek selain tomat (daun, tangan, meja) tidak dikenali sebagai kelas khusus;
  sistem tetap memilih salah satu dari 3 kelas kematangan.
- Model berbasis fitur warna HSI, bukan deep learning. Untuk target akurasi
  lebih tinggi, pertimbangkan fitur tambahan atau transfer learning CNN.

---

## 🔁 Reproduksibilitas

- `random_state=42` pada split dan SVM.
- Dataset fitur, model, dan laporan evaluasi disertakan dalam repo.
- Untuk membangun ulang semuanya:

```bash
python main.py --rebuild
```