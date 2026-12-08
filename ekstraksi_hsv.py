"""
LANGKAH 2 - EKSTRAKSI FITUR HSV
Konversi citra BGR -> HSV lalu ekstrak fitur warna:
  1. Statistik HSV (Mean & Std H, S, V pada area tengah buah) -> 6 fitur
  2. Histogram HSV (H: 18 bin, S: 8 bin, V: 8 bin)          -> 34 fitur
  3. Rasio piksel warna (Merah, Kuning/Oranye, Hijau)        -> 3 fitur
Total: 43 fitur ternormalisasi.

COMMAND:
    python ekstraksi_hsv.py <path_citra.jpg>
"""

import sys
import cv2
import numpy as np

from preprocessing import preprocessing


def _buat_mask_tengah(h, w):
    """Mask elips di bagian tengah citra untuk mengurangi noise latar belakang."""
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (int(w * 0.42), int(h * 0.42))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask


def ekstraksi_hsv_detail(img_bgr):
    """Ekstrak 43 fitur HSV beserta data antara (HSV, mask, statistik, histogram, rasio)
    untuk kebutuhan visualisasi per langkah."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_img, w_img = hsv.shape[:2]
    mask = _buat_mask_tengah(h_img, w_img)
    piksel = hsv[mask == 255]

    H = piksel[:, 0].astype(np.float32)  # 0..179
    S = piksel[:, 1].astype(np.float32)  # 0..255
    V = piksel[:, 2].astype(np.float32)  # 0..255

    # 1. Statistik HSV (circular mean untuk H agar merah 0 & 179 tidak rata-rata ke tengah)
    h_rad = H * (2.0 * np.pi / 180.0)
    mean_h = (np.arctan2(np.mean(np.sin(h_rad)), np.mean(np.cos(h_rad))) % (2.0 * np.pi)) / (2.0 * np.pi)
    stat_fitur = [
        float(mean_h),
        float(np.std(H) / 180.0),
        float(np.mean(S) / 255.0),
        float(np.std(S) / 255.0),
        float(np.mean(V) / 255.0),
        float(np.std(V) / 255.0),
    ]

    # 2. Histogram HSV (ternormalisasi agar jumlah = 1)
    hist_h = cv2.calcHist([hsv], [0], mask, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], mask, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).flatten()

    hist_h_norm = hist_h / (hist_h.sum() + 1e-10)
    hist_s_norm = hist_s / (hist_s.sum() + 1e-10)
    hist_v_norm = hist_v / (hist_v.sum() + 1e-10)

    # 3. Rasio piksel warna dominan (Merah, Kuning/Oranye, Hijau)
    total = float(len(H)) + 1e-10
    merah = float(np.sum(((H <= 12) | (H >= 165)) & (S >= 40) & (V >= 40))) / total
    kuning = float(np.sum((H > 12) & (H <= 32) & (S >= 40) & (V >= 40))) / total
    hijau = float(np.sum((H >= 35) & (H <= 85) & (S >= 30) & (V >= 30))) / total

    fitur = stat_fitur + hist_h_norm.tolist() + hist_s_norm.tolist() + hist_v_norm.tolist() + [merah, kuning, hijau]
    detail = {
        "hsv": hsv,
        "mask": mask,
        "statistik": {
            "Mean H": stat_fitur[0],
            "Std H": stat_fitur[1],
            "Mean S": stat_fitur[2],
            "Std S": stat_fitur[3],
            "Mean V": stat_fitur[4],
            "Std V": stat_fitur[5],
        },
        "hist_h": hist_h_norm,
        "hist_s": hist_s_norm,
        "hist_v": hist_v_norm,
        "rasio_warna": {
            "Merah": merah,
            "Kuning/Oranye": kuning,
            "Hijau": hijau,
        },
    }
    return fitur, detail


def ekstraksi_hsv(img_bgr):
    """Ekstrak 43 fitur HSV dari citra BGR.
    Mengembalikan list float sepanjang 43."""
    fitur, _ = ekstraksi_hsv_detail(img_bgr)
    return fitur


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python ekstraksi_hsv.py <path_citra.jpg>")

    img = preprocessing(sys.argv[1])
    fitur = ekstraksi_hsv(img)
    print(f"Total fitur HSV: {len(fitur)}")
    print("Statistik [MeanH, StdH, MeanS, StdS, MeanV, StdV]:", [round(v, 4) for v in fitur[:6]])
    print("Rasio warna [Merah, Kuning, Hijau]:", [round(v, 4) for v in fitur[-3:]])
