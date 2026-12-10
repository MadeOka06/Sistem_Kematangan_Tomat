"""
LANGKAH 3 - MEMBANGUN DATASET FITUR
Memproses seluruh citra di folder dataset/ (matang, setengah_matang, mentah),
menghitung 43 fitur HSI tiap citra, lalu menyimpan ke file dataset_fitur.npz
dengan format: X (fitur), y (label), nama (nama file), dan grup (identitas
foto sumber untuk split evaluasi).

COMMAND:
    python build_dataset.py

Struktur folder dataset yang diharapkan:
    dataset/
      matang/            -> gambar tomat matang (merah)
      setengah_matang/   -> gambar tomat setengah matang (kuning)
      mentah/            -> gambar tomat mentah (hijau)
"""

import os
import re
import sys
import numpy as np

from preprocessing import preprocessing
from ekstraksi_hsi import ekstraksi_hsi

LABEL_MAP = {"matang": 0, "setengah_matang": 1, "mentah": 2}
PATH_DATASET = "dataset"
OUTPUT = "dataset_fitur.npz"
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp")


def grup_dari_nama(nama_file):
    """Ambil identitas foto sumber dari nama file agar beberapa potongan buah
    dari foto yang sama tidak terpisah antara data latih dan data uji.

    Hanya pola hasil `crop_yolo.py` yang dipotong indeksnya:

        train_20260622_130510_03.jpg  -> train_20260622_130510

    Nama generik seperti `matang_001.jpg` dibiarkan utuh (setiap file menjadi
    grup sendiri) agar tidak menggabungkan seluruh kelas menjadi satu grup.
    """
    stem = os.path.splitext(nama_file)[0]
    pola = re.match(r"^(train|valid|test)_(.+?)_(?:bg)?\d+$", stem)
    if pola:
        return f"{pola.group(1)}_{pola.group(2)}"
    return stem


def build_dataset():
    X, y, nama, grup = [], [], [], []

    for kelas, label in LABEL_MAP.items():
        folder = os.path.join(PATH_DATASET, kelas)
        if not os.path.isdir(folder):
            print(f"[!] Folder tidak ditemukan: {folder}")
            continue

        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(EKSTENSI))
        print(f"[+] {kelas}: {len(files)} citra ditemukan")

        for f in files:
            path = os.path.join(folder, f)
            try:
                img = preprocessing(path)
                fitur = ekstraksi_hsi(img)
                X.append(fitur)
                y.append(label)
                nama.append(f)
                grup.append(grup_dari_nama(f))
            except Exception as e:
                print(f"[x] Gagal memproses {f}: {e}")

    if not X:
        sys.exit("Tidak ada data yang berhasil diproses. Periksa folder dataset/.")

    X = np.array(X)
    y = np.array(y)
    grup = np.array(grup)
    np.savez(OUTPUT, X=X, y=y, nama=np.array(nama), grup=grup)

    print(f"\nSelesai. Total {len(X)} data tersimpan ke {OUTPUT}")
    print(f"Jumlah foto sumber unik: {len(set(grup))}")
    for kelas, label in LABEL_MAP.items():
        jumlah = int(np.sum(y == label))
        print(f"  - {kelas}: {jumlah} citra")
    return X, y


if __name__ == "__main__":
    build_dataset()