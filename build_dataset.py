"""
LANGKAH 3 - MEMBANGUN DATASET FITUR
Memproses seluruh citra di folder dataset/ (matang, setengah_matang, mentah),
menghitung fitur HSV tiap citra, lalu menyimpan ke file dataset_fitur.npz
dengan format: X (fitur), y (label), nama (nama file).

COMMAND:
    python build_dataset.py

Struktur folder dataset yang diharapkan:
    dataset/
      matang/            -> gambar tomat matang (merah)
      setengah_matang/   -> gambar tomat setengah matang (kuning)
      mentah/            -> gambar tomat mentah (hijau)
"""

import os
import sys
import numpy as np

from preprocessing import preprocessing
from ekstraksi_hsv import ekstraksi_hsv

LABEL_MAP = {"matang": 0, "setengah_matang": 1, "mentah": 2}
PATH_DATASET = "dataset"
OUTPUT = "dataset_fitur.npz"
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp")


def build_dataset():
    X, y, nama = [], [], []

    for kelas, label in LABEL_MAP.items():
        folder = os.path.join(PATH_DATASET, kelas)
        if not os.path.isdir(folder):
            print(f"[!] Folder tidak ditemukan: {folder}")
            continue

        files = [f for f in os.listdir(folder) if f.lower().endswith(EKSTENSI)]
        print(f"[+] {kelas}: {len(files)} citra ditemukan")

        for f in files:
            path = os.path.join(folder, f)
            try:
                img = preprocessing(path)
                fitur = ekstraksi_hsv(img)
                X.append(fitur)
                y.append(label)
                nama.append(f)
            except Exception as e:
                print(f"[x] Gagal memproses {f}: {e}")

    if not X:
        sys.exit("Tidak ada data yang berhasil diproses. Periksa folder dataset/.")

    X = np.array(X)
    y = np.array(y)
    np.savez(OUTPUT, X=X, y=y, nama=np.array(nama))

    print(f"\nSelesai. Total {len(X)} data tersimpan ke {OUTPUT}")
    for kelas, label in LABEL_MAP.items():
        jumlah = int(np.sum(y == label))
        print(f"  - {kelas}: {jumlah} citra")
    return X, y


if __name__ == "__main__":
    build_dataset()