"""
LANGKAH 2 - EKSTRAKSI FITUR HSI (DIKEMBANGKAN)
Konversi nilai RGB -> Hue, Saturation, Intensity (sesuai Persamaan 1-4 artikel),
kemudian ekstrak 43 fitur warna HSI pada area tengah citra:

  1. Statistik HSI (Mean & Std H, S, I) -> 6 fitur
  2. Histogram HSI (H: 18 bin, S: 8 bin, I: 8 bin) -> 34 fitur
  3. Rasio piksel warna (Merah, Kuning/Oranye, Hijau) -> 3 fitur

Total: 43 fitur ternormalisasi (sejalan dengan struktur 43 fitur HSV,
sehingga alur build_dataset / evaluasi / aplikasi tetap sama).

Versi VEKTOR (numpy) - jauh lebih cepat dari loop per-piksel,
siap untuk ratusan citra 500x500.

COMMAND:
    python ekstraksi_hsi.py <path_citra.jpg>

Contoh:
    python ekstraksi_hsi.py dataset/matang/matang_001.jpg
"""

import sys
import cv2
import numpy as np

from preprocessing import preprocessing

EPS = 1e-10  # mencegah pembagian dengan nol


def rgb_to_hsi(r, g, b):
    """Konversi array RGB (masing-masing 0..255, jarak bebas) menjadi H, S, I.
    r, g, b adalah array numpy. H dalam derajat 0..360, S dan I dalam 0..1."""
    r = r / 255.0
    g = g / 255.0
    b = b / 255.0

    # Persamaan 1: sudut theta untuk menghitung Hue
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + EPS
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))  # radian

    # Persamaan 2: nilai Hue dalam derajat (0..360)
    h = np.degrees(theta)
    h = np.where(b <= g, h, 360.0 - h)

    # Persamaan 3: Saturation
    s = 1.0 - (3.0 * np.minimum(np.minimum(r, g), b)) / (r + g + b + EPS)
    s = np.clip(s, 0.0, 1.0)

    # Persamaan 4: Intensity
    i = (r + g + b) / 3.0

    return h, s, i


def _buat_mask_tengah(h, w):
    """Mask elips di bagian tengah citra untuk mengurangi noise latar belakang."""
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (int(w * 0.42), int(h * 0.42))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask


def ekstraksi_hsi_detail(img_bgr):
    """Ekstrak 43 fitur HSI beserta data antara (HSI, mask, statistik, histogram, rasio)
    untuk kebutuhan visualisasi per langkah.

    Skala: H derajat 0..360, S 0..1, I 0..1. Semua fitur dinormalisasi ke 0..1
    agar seimbang pada jarak Euclidean."""

    # BGR -> RGB lalu hitung H, S, I secara vektor
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, i = rgb_to_hsi(r.astype(np.float32),
                         g.astype(np.float32),
                         b.astype(np.float32))

    h_img, w_img = img_bgr.shape[:2]
    mask = _buat_mask_tengah(h_img, w_img)
    H = h[mask == 255]
    S = s[mask == 255]
    I = i[mask == 255]

    # 1. Statistik HSI (circular mean untuk H agar 0° & 360° merah tidak rata-rata ke tengah)
    h_rad = np.radians(H)
    mean_h = float((np.arctan2(np.mean(np.sin(h_rad)), np.mean(np.cos(h_rad)))
                    % (2.0 * np.pi)) / (2.0 * np.pi))
    stat_fitur = [
        mean_h,
        float(np.std(H) / 360.0),
        float(np.mean(S)),
        float(np.std(S)),
        float(np.mean(I)),
        float(np.std(I)),
    ]

    # 2. Histogram HSI (ternormalisasi agar jumlah = 1)
    hist_h, _ = np.histogram(H, bins=18, range=(0, 360))
    hist_s, _ = np.histogram(S, bins=8, range=(0, 1))
    hist_i, _ = np.histogram(I, bins=8, range=(0, 1))
    hist_h_norm = hist_h / (hist_h.sum() + EPS)
    hist_s_norm = hist_s / (hist_s.sum() + EPS)
    hist_i_norm = hist_i / (hist_i.sum() + EPS)

    # 3. Rasio piksel warna dominan pada ruang HSI (H dalam derajat).
    # Ambang disesuaikan untuk tomat: Merah ~0-40, Kuning/Oranye ~40-75, Hijau ~75-150.
    total = float(len(H)) + EPS
    merah = float(np.sum(((H <= 40) | (H >= 330)) & (S >= 0.20) & (I >= 0.15))) / total
    kuning = float(np.sum((H > 40) & (H <= 75) & (S >= 0.20) & (I >= 0.15))) / total
    hijau = float(np.sum((H > 75) & (H <= 150) & (S >= 0.15) & (I >= 0.10))) / total

    fitur = (stat_fitur
             + hist_h_norm.tolist()
             + hist_s_norm.tolist()
             + hist_i_norm.tolist()
             + [merah, kuning, hijau])

    # Tumpukan HSI (float32) untuk visualisasi channel H/S/I di aplikasi.
    hsi = np.dstack([h, s, i])

    detail = {
        "hsi": hsi,
        "mask": mask,
        "statistik": {
            "Mean H": stat_fitur[0],
            "Std H": stat_fitur[1],
            "Mean S": stat_fitur[2],
            "Std S": stat_fitur[3],
            "Mean I": stat_fitur[4],
            "Std I": stat_fitur[5],
        },
        "hist_h": hist_h_norm,
        "hist_s": hist_s_norm,
        "hist_i": hist_i_norm,
        "rasio_warna": {
            "Merah": merah,
            "Kuning/Oranye": kuning,
            "Hijau": hijau,
        },
    }
    return fitur, detail


def ekstraksi_hsi(img_bgr):
    """Ekstrak 43 fitur HSI dari citra BGR.
    Mengembalikan list float sepanjang 43."""
    fitur, _ = ekstraksi_hsi_detail(img_bgr)
    return fitur


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python ekstraksi_hsi.py <path_citra.jpg>")

    img = preprocessing(sys.argv[1])
    fitur = ekstraksi_hsi(img)
    print(f"Total fitur HSI: {len(fitur)}")
    print("Statistik [MeanH, StdH, MeanS, StdS, MeanI, StdI]:",
          [round(v, 4) for v in fitur[:6]])
    print("Rasio warna [Merah, Kuning, Hijau]:",
          [round(v, 4) for v in fitur[-3:]])