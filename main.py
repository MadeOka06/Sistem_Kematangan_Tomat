
"""
main.py - MENJALANKAN SELURUH PROSES DALAM SATU PERINTAH
Pipeline lengkap:
    preprocessing -> ekstraksi HSI -> klasifikasi SVM -> evaluasi akurasi

COMMAND:
    python main.py
    python main.py --rebuild     (paksa ekstraksi ulang seluruh dataset fitur)

Alur:
    1. kalau dataset_fitur.npz belum ada (atau --rebuild) -> jalankan build_dataset()
    2. evaluasi model SVM (Linear & RBF) dan tampilkan confusion matrix
"""

import os
import sys

from build_dataset import build_dataset
from evaluasi import evaluasi

FILE_DATA = "dataset_fitur.npz"


def main():
    print("=" * 60)
    print("    SISTEM KLASIFIKASI KEMATANGAN TOMAT (SVM + HSI)")
    print("=" * 60)

    bangun_ulang = "--rebuild" in sys.argv or "-r" in sys.argv

    # ----- TAHAP 1: siapkan dataset fitur -----
    if bangun_ulang or not os.path.exists(FILE_DATA):
        if bangun_ulang:
            print("\n[1/2] --rebuild: membangun ulang dataset fitur...")
        else:
            print("\n[1/2] dataset fitur belum ada - membangun dataset...")
        build_dataset()
    else:
        print(f"\n[1/2] dataset fitur sudah ada ({FILE_DATA}).")
        print("      Gunakan `python main.py --rebuild` untuk ekstraksi ulang.")

    # ----- TAHAP 2: evaluasi SVM -----
    print("\n[2/2] Menjalankan evaluasi SVM...\n")
    evaluasi()


if __name__ == "__main__":
    main()