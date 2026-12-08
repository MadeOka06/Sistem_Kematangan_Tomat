"""
LANGKAH 0 (OPSIONAL) - BUAT DATASET CONTOH
Karena kamu mungkin belum punya foto tomat asli, script ini membuat
citra contoh sederhana (lingkaran berwarna) per tiga kelas:
  merah  -> matang
  kuning -> setengah matang
  hijau  -> mentah

COMMAND:
    python generate_sample_dataset.py            (default 30 citra per kelas)
    python generate_sample_dataset.py 40         (buat 40 citra per kelas)

Setterelah membuat dataset contoh, lanjutkan:
    python build_dataset.py
"""

import os
import sys
import cv2
import numpy as np

SIZE = 300  # ukuran citra contoh


def buat_citra_warna_bgr(warna_bgr, seed):
    """Membuat citra contoh: lingkaran warna pada latar terang."""
    rng = np.random.default_rng(seed)
    img = np.full((SIZE, SIZE, 3), 240, dtype=np.uint8)  # latar terang
    center = (SIZE // 2, SIZE // 2)
    radius = int(SIZE * rng.uniform(0.30, 0.42))
    cv2.circle(img, center, radius, warna_bgr, -1)
    # tambah sedikit noise latar agar tidak identik
    noise = rng.integers(-8, 8, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def main():
    jumlah = int(sys.argv[1]) if len(sys.argv) > 1 else 30

    kelas_warna = {
        "matang": (60, 30, 180),            # BGR merah
        "setengah_matang": (30, 200, 220),  # BGR kuning
        "mentah": (90, 170, 40),            # BGR hijau
    }

    os.makedirs("dataset", exist_ok=True)
    seed = 0
    for kelas, warna in kelas_warna.items():
        folder = os.path.join("dataset", kelas)
        os.makedirs(folder, exist_ok=True)
        for i in range(jumlah):
            img = buat_citra_warna_bgr(warna, seed)
            seed += 1
            cv2.imwrite(os.path.join(folder, f"{kelas}_{i:03d}.jpg"), img)
        print(f"[+] {folder}: {jumlah} citra dibuat")

    print("\nSelesai. Dataset contoh tersimpan di folder dataset/")
    print("Lanjutkan dengan: python build_dataset.py && python evaluasi.py")


if __name__ == "__main__":
    main()