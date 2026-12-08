"""
main.py - MENJALANKAN SELURUH PROSES DALAM SATU PERINTAH
Pipeline lengkap:
    preprocessing -> ekstraksi HSV -> klasifikasi SVM -> evaluasi akurasi

COMMAND:
    python main.py

Alur:
    1. kalau dataset_fitur.npz belum ada -> otomatis jalankan build_dataset()
    2. evaluasi model SVM (Linear & RBF) dan tampilkan confusion matrix
"""

import os

from build_dataset import build_dataset
from evaluasi import evaluasi

FILE_DATA = "dataset_fitur.npz"


def main():
    print("=" * 60)
    print("    print("  SISTEM KLASIFIKASI KEMATANGAN TOMAT (SVM + HSV)")")
    print("=" * 60)

    # ----- TAHAP 1: siapkan dataset fitur -----
    if not os.path.exists(FILE_DATA):
        print("\n[1/2] dataset fitur belum ada - membangun dataset...")
        build_dataset()
    else:
        print(f"\n[1/2] dataset fitur sudah ada ({FILE_DATA}).")

    # ----- TAHAP 2: evaluasi SVM -----
    print("\n[2/2] Menjalankan evaluasi SVM...\n")
    evaluasi()


if __name__ == "__main__":
    main()