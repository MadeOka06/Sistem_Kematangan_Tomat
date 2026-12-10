# Dokumentasi & Penjelasan Kode — Sistem Klasifikasi Kematangan Tomat

Dokumen ini menjelaskan fungsi setiap file, alur kerja sistem, serta peran
masing-masing fungsi di dalam folder `Sistem_Kematangan_Tomat/`.

---

## 1. Alur Kerja Sistem

```
dataset/ (matang, setengah_matang, mentah)
   │
   ▼
preprocessing.py        → center-crop persegi + resize 500×500
   │
   ▼
ekstraksi_hsi.py        → 43 fitur HSI (statistik + histogram + rasio warna)
   │
   ▼
build_dataset.py        → dataset_fitur.npz (X, y, nama, grup)
   │
   ▼
svm_model.py            → StandardScaler + SVC
   │
   ▼
evaluasi.py             → CV pada data latih + holdout test, simpan model & grafik
   │
   ▼
app_streamlit.py        → Mode Banyak Buah & Mode 1 Buah
```

Kelas yang dikenali: `0 = Matang`, `1 = Setengah Matang`, `2 = Mentah`.

---

## 2. Penjelasan File Pipeline Utama

### `main.py` — Orkestrator Pipeline

Menjalankan seluruh proses dalam satu perintah (`python main.py`).

- **`main()`**:
  1. Jika `dataset_fitur.npz` belum ada **atau** argumen `--rebuild` diberikan,
     memanggil `build_dataset()`.
  2. Memanggil `evaluasi()` untuk CV, holdout test, dan penyimpanan model.
- Mendukung `python main.py --rebuild` untuk ekstraksi ulang seluruh fitur.

### `preprocessing.py` — Langkah 1: Preprocessing Citra

Menyeragamkan ukuran dan fokus area citra (`SIZE = 500`).

- **`preprocessing(path, size=500)`**:
  1. Membaca gambar dengan `cv2.imread` (BGR).
  2. Mengambil bagian tengah berbentuk persegi (`s = min(h, w)`).
  3. Resize ke `500 × 500` dan mengembalikan array BGR.

### `ekstraksi_hsi.py` — Langkah 2: Ekstraksi 43 Fitur

Mengubah citra BGR → RGB lalu menghitung HSI (Persamaan 1–4 artikel) dan
mengekstrak **43 fitur**:

1. **Statistik HSI (6 fitur, skala 0–1)**
   - `Mean H` memakai *circular mean* agar merah di `0°` dan `360°` tidak
     rata-rata ke tengah.
   - `Std H`, `Mean S`, `Std S`, `Mean I`, `Std I`.
2. **Histogram HSI (34 fitur, ternormalisasi)**
   - H 18 bin (0–360), S 8 bin (0–1), I 8 bin (0–1).
3. **Rasio warna (3 fitur)**
   - Proporsi piksel Merah (`H <= 40` atau `H >= 330`), Kuning/Oranye
     (`40 < H <= 75`), Hijau (`75 < H <= 150`).

Fungsi:
- **`rgb_to_hsi(r, g, b)`** → konversi vektor RGB ke H, S, I (H derajat 0–360,
  S dan I 0–1) sesuai Persamaan 1–4 artikel.
- **`ekstraksi_hsi_detail(img_bgr)`** → `(fitur, detail)`; `detail` berisi HSI,
  mask, statistik, histogram, dan rasio warna untuk visualisasi aplikasi.
- **`ekstraksi_hsi(img_bgr)`** → hanya vektor 43 fitur.

### `build_dataset.py` — Langkah 3: Penyusunan Dataset Fitur

- **`LABEL_MAP`**: `matang: 0`, `setengah_matang: 1`, `mentah: 2`.
- **`grup_dari_nama()`**: menurunkan identitas foto sumber dari nama file agar
  beberapa potongan buah dari foto yang sama tidak bocor antar split.
  - `train_20260622_130510_03.jpg` → `train_20260622_130510`
  - Nama generik seperti `matang_001.jpg` dibiarkan utuh.
- **`build_dataset()`**:
  1. Membaca seluruh citra tiap kelas (`.jpg`, `.jpeg`, `.png`, `.bmp`).
  2. Menjalankan `preprocessing()` + `ekstraksi_hsi()`.
  3. Menyimpan `X`, `y`, `nama`, dan `grup` ke `dataset_fitur.npz`.

### `svm_model.py` — Langkah 4: SVM

- **`LABEL_NAMES`**: nama kelas `0..2`.
- **`buat_model_svm(kernel="rbf", C=10)`**:
  `Pipeline(StandardScaler, SVC(gamma="scale", probability=True))`.
- **`latih_svm(...)`**: melatih pipeline SVM.
- **`prediksi_svm(model, x_fitur)`**: mengembalikan `(label_int, probabilitas)`.
- **`simpan_model()` / `muat_model()`**: simpan/muat model via `joblib`.

### `evaluasi.py` — Langkah 5: Evaluasi & Pemilihan Model

- **`_bagi_data(X, y, grup)`**:
  - Jika info `grup` tersedia, memakai `GroupShuffleSplit` (25% uji) agar
    seluruh potongan dari foto yang sama berada di split yang sama.
  - Jika tidak, fallback ke `train_test_split` stratified.
- **`_cross_validation(...)`**: `GroupKFold` (atau `StratifiedKFold`) pada
  data latih untuk memilih konfigurasi.
- **`evaluasi()`**:
  1. Menguji `Linear (C=1)`, `RBF (C=1)`, `RBF (C=10)`, `RBF (C=50)`.
  2. Memilih konfigurasi dengan rata-rata CV tertinggi.
  3. Melaporkan akurasi pada holdout test yang **tidak dipakai memilih model**.
  4. Menampilkan confusion matrix & classification report.
  5. Melatih ulang model terbaik pada seluruh data dan menyimpan
     `model_svm.joblib`.
  6. Menyimpan `hasil/confusion_matrix.png`, `hasil/akurasi_per_model.png`,
     dan `hasil/laporan_evaluasi.txt`.

---

## 3. Aplikasi Web & Deteksi Multi-Buah

### `deteksi_multi.py` — Deteksi Banyak Tomat

- **`_segmentasi_kandidat_tomat(img_bgr)`**:
  1. Mask merah dan kuning/oranye di ruang HSV.
  2. Mask hijau buah dengan syarat tekstur halus (`Laplacian` rendah) dan
     kecerahan cukup agar daun gelap tidak ikut.
  3. Gabung mask + operasi morfologi (`MORPH_OPEN`, `MORPH_CLOSE`).
- **`_ekstrak_kandidat_lingkaran(mask_bersih, ...)`**:
  1. `cv2.distanceTransform` untuk memisahkan buah yang berdempetan.
  2. Non-Maximum Suppression + cek rasio isi lingkaran (≥ 45%).
- **`deteksi_dan_klasifikasi_multi(...)`**:
  1. Untuk setiap kandidat, crop ROI, resize 500×500, ekstraksi 43 fitur.
  2. Prediksi SVM dan hitung keyakinan (`proba[pred]`).
  3. Gambar lingkaran: 🔴 Matang, 🟡 Setengah Matang, 🟢 Mentah.
  4. Kembalikan citra hasil, detail tiap buah, rekap jumlah per kelas, dan
     mask antar-langkah.

### `app_streamlit.py` — Antarmuka Web

- **`load_or_train_model()`**: memuat `model_svm.joblib`; jika jumlah fiturnya
  tidak cocok dengan `dataset_fitur.npz`, model dilatih ulang otomatis.
- **Mode Banyak Buah**:
  - Ringkasan jumlah per kriteria.
  - Citra asli vs hasil lingkaran.
  - Mask segmentasi (Merah, Kuning, Hijau, Gabungan).
  - Tabel detail tiap buah: kriteria, warna, keyakinan, posisi, radius.
- **Mode 1 Buah**:
  - Preprocessing, ROI & channel H/S/V, histogram.
  - 6 statistik warna, 3 rasio warna.
  - Probabilitas tiap kelas dan hasil akhir.

---

## 4. File Utilitas & Legacy

### `crop_yolo.py`

Memotong setiap kotak tomat dari dataset YOLO menjadi gambar per kelas.

- **`baca_nama_kelas()`**: baca daftar kelas dari `data.yaml`.
- **`potong_kotak()`**: konversi koordinat YOLO ke piksel + padding 15%.
- **`main()`**: proses split `train`/`valid`/`test`, lewati file augmentasi.

### `generate_sample_dataset.py`

Membuat citra contoh sintetis (lingkaran merah/kuning/hijau) untuk uji cepat.

### `knn.py` & `ekstraksi_hsv.py` (Legacy)

`knn.py` adalah implementasi awal klasifikasi KNN (jarak Euclidean) sebelum
sistem ditingkatkan ke SVM; disimpan sebagai referensi/lampiran artikel.
`ekstraksi_hsv.py` adalah implementasi alternatif 43 fitur HSV (versi sebelum
beralih ke HSI), disimpan sebagai pembanding.

---

## 5. File Konfigurasi & Output

| File / Folder | Fungsi |
|---|---|
| `requirements.txt` | Library: `opencv-python`, `numpy`, `matplotlib`, `scikit-learn`, `joblib`, `Pillow`, `streamlit`. |
| `.gitignore` | Mengabaikan `dataset/`, `dataset_yolo/`, cache, dan output sementara. |
| `dataset_fitur.npz` | Berisi `X` (43 fitur), `y` (label), `nama` (file), `grup` (foto sumber). |
| `model_svm.joblib` | Model SVM terbaik (`StandardScaler + SVC`) siap pakai. |
| `hasil/confusion_matrix.png` | Confusion matrix holdout test. |
| `hasil/akurasi_per_model.png` | Grafik akurasi CV antar konfigurasi. |
| `hasil/laporan_evaluasi.txt` | Ringkasan teks: CV, akurasi uji, confusion matrix, report. |
| `README.md` | Panduan instalasi, cara jalan, dan hasil evaluasi. |

---

## 6. Catatan Metodologi

- Split evaluasi berbasis **foto sumber** (`grup`) untuk menghindari kebocoran
  antar potongan buah dari foto yang sama.
- Pemilihan model memakai **cross-validation pada data latih**, bukan test set.
- Akurasi test dilaporkan dari model yang dilatih pada data latih saja; model
  final kemudian dilatih ulang pada seluruh data untuk aplikasi.