# 🍅 Sistem Klasifikasi Kematangan Tomat (KNN + HSI)

Sistem identifikasi tingkat kematangan buah tomat berdasarkan warna kulit, dibangun mengikuti
**Jurnal 1: Intechno Vol. 5 No. 1 (2023)** — *Identifikasi Tingkat Kematangan Buah Tomat dengan
Citra Warna Berdasarkan Warna Kulit Buah* (KNN + ekstraksi HSI).

- **Algoritma ML** : K-Nearest Neighbor (KNN), nilai K = 3, 5, 7, jarak Euclidean
- **Ekstraksi fitur** : transformasi ruang warna HSI → fitur Mean H, Mean S, Mean I
- **Preprocessing** : crop objek + resize 500×500
- **Kelas** : Matang / Setengah Matang / Mentah
- **Target akurasi** : ≈ 93% (sesuai artikel)

---

## 📁 Struktur Proyek

```
Sistem_Kematangan_Tomat/
├── preprocessing.py            # Langkah 1: crop + resize 500x500
├── ekstraksi_hsi.py            # Langkah 2: RGB -> HSI (mean H, S, I)
├── build_dataset.py            # Langkah 3: susun dataset fitur
├── knn.py                      # Langkah 4: KNN + Euclidean Distance
├── evaluasi.py                 # Langkah 5-6: uji K=3,5,7, akurasi, confusion matrix
├── main.py                     # Jalankan seluruh pipeline (1 perintah)
├── generate_sample_dataset.py  # (opsional) buat dataset contoh untuk uji coba
├── app_streamlit.py            # (opsional) aplikasi web interaktif
├── requirements.txt            # daftar library
├── dataset/                    # tempat citra tomat per kelas
│   ├── matang/
│   ├── setengah_matang/
│   └── mentah/
└── hasil/                      # folder hasil (otomatis dibuat)
```

---

## 🚀 Cara Menjalankan

### 0. Instal library

```bash
pip install -r requirements.txt
```

---

### 1. (Opsional) Buat dataset contoh untuk uji coba cepat

Belum punya foto tomat? Buat citra contoh sederhana (lingkaran merah/kuning/hijau):

```bash
python generate_sample_dataset.py
```

Atau dengan jumlah tertentu:

```bash
python generate_sample_dataset.py 40
```

> **Untuk data asli:** letakkan foto tomat di folder:
> `dataset/matang/`, `dataset/setengah_matang/`, `dataset/mentah/`
> (disarankan minimal 40 citra per kelas, total ≥ 120, foto dengan pencahayaan seragam).

---

### 2. Jalankan seluruh pipeline sekaligus (recommended)

```bash
python main.py
```

Script ini otomatis: membangun dataset fitur (jika belum ada) → membuat data latih/uji 75:25
→ mengevaluasi KNN untuk K = 3, 5, 7 → menampilkan akurasi + confusion matrix → menyimpan grafik.

---

### 3. Atau jalankan setiap langkah secara terpisah

| Perintah | Fungsi |
|---|---|
| `python preprocessing.py dataset/matang/matang_001.jpg` | Uji preprocessing 1 citra |
| `python ekstraksi_hsi.py dataset/matang/matang_001.jpg` | Uji ekstraksi fitur HSI 1 citra |
| `python build_dataset.py` | Bangun dataset fitur → `dataset_fitur.npz` |
| `python knn.py` | Uji cepat implementasi KNN (tanpa dataset) |
| `python evaluasi.py` | Evaluasi K=3,5,7 → hasil grafik di folder `hasil/` |
| `python main.py` | **Semua-langkah di atas** dalam satu perintah |

---

### 4. (Opsional) Aplikasi web interaktif

Upload foto tomat lalu lihat hasil klasifikasinya langsung di browser:

```bash
streamlit run app_streamlit.py
```

Buka `http://localhost:8501` di browser, upload citra tomat, atur nilai K, lihat hasilnya.

---

## 📊 Hasil yang Dihasilkan

Setelah `python main.py`, folder `hasil/` berisi:
- `akurasi_per_K.png` — grafik akurasi untuk K = 3, 5, 7
- `confusion_matrix.png` — matriks kebingungan model terbaik

Dan di terminal muncul ringkasan akurasi per nilai K.

---

## 🧠 Keterangan Teknis

- **Konversi RGB → HSI** mengikuti Persamaan 1–4 di artikel (theta → Hue, Saturation, Intensity).
- **Euclidean Distance** (Persamaan 5): `d(x,y) = sqrt(Σ (xi − yi)²)`
- **Akurasi** (Persamaan 6): `(prediksi benar / total data uji) × 100%`
- Pembagian data **75% latih : 25% uji** sesuai artikel (ditambah `stratify` agar seimbang).
- `random_state=42` agar hasil bisa direproduksi.