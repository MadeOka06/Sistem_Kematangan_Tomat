"""
LANGKAH 1 - PREPROCESSING
Crop objek (bagian tengah citra) lalu resize ke 500 x 500 piksel.

COMMAND:
    python preprocessing.py <path_citra.jpg>

Contoh:
    python preprocessing.py dataset/matang/matang_001.jpg
"""

import sys
import cv2

SIZE = 500  # ukuran resize sesuai artikel (500x500)


def preprocessing(path, size=SIZE):
    """Membaca citra, crop bagian tengah, resize ke (size x size).
    Mengembalikan array BGR hasil preprocessing."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Tidak dapat membaca citra: {path}")

    h, w = img.shape[:2]

    # --- 2.1 Crop bagian tengah (ROI persegi) ---
    s = min(h, w)
    x0 = (w - s) // 2
    y0 = (h - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]

    # --- 2.2 Resize ke 500x500 ---
    img = cv2.resize(img, (size, size))
    return img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python preprocessing.py <path_citra.jpg>")

    out = preprocessing(sys.argv[1])
    print(f"Hasil preprocessing -> ukuran: {out.shape}")
    cv2.imwrite("hasil_preprocessing.jpg", out)
    print("Citra tersimpan: hasil_preprocessing.jpg")