"""
LANGKAH 2 - EKSTRAKSI FITUR HSI
Konversi nilai RGB -> Hue, Saturation, Intensity (sesuai Persamaan 1-4 artikel),
kemudian ambil fitur akhir = Mean H, Mean S, Mean I.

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
    r, g, b adalah array numpy. H dalam derajat 0..360."""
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

    # Persamaan 4: Intensity
    i = (r + g + b) / 3.0

    return h, s, i


def ekstraksi_hsi(img_bgr):
    """Hitung fitur HSI rata-rata dari sebuah citra BGR secara vektor.
    Mengembalikan [meanH, meanS, meanI] dengan seluruh fitur dalam rentang 0..1."""
    # BGR -> RGB lalu pisahkan channel R, G, B
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    h, s, i = rgb_to_hsi(r.astype(np.float32),
                         g.astype(np.float32),
                         b.astype(np.float32))

    # Gunakan circular mean untuk Hue agar sudut 0° & 360° (merah) tidak rata-rata ke 180°,
    # lalu normalisasi ke 0..1 agar seimbang dengan skala S dan I pada jarak Euclidean.
    h_rad = np.radians(h)
    mean_h_deg = np.degrees(np.arctan2(np.mean(np.sin(h_rad)), np.mean(np.cos(h_rad)))) % 360.0
    mean_h = float(mean_h_deg / 360.0)

    return [mean_h,
            float(np.mean(s)),
            float(np.mean(i))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python ekstraksi_hsi.py <path_citra.jpg>")

    img = preprocessing(sys.argv[1])
    fitur = ekstraksi_hsi(img)
    print("Fitur HSI [Mean H, Mean S, Mean I]:")
    print([round(v, 6) for v in fitur])