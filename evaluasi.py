"""
LANGKAH 5-6 - EVALUASI MODEL SVM
Menguji beberapa konfigurasi SVM (linear & RBF dengan variasi C),
menghitung akurasi, confusion matrix, menyimpan model terbaik ke model_svm.joblib,
dan menyimpan grafik hasil.

COMMAND:
    python evaluasi.py

Prasyarat: sudah menjalankan `python build_dataset.py` agar ada dataset_fitur.npz
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # simpan grafik tanpa jendela
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from svm_model import latih_svm, simpan_model

LABEL_NAMES = ["Matang", "Setengah Matang", "Mentah"]
FILE_DATA = "dataset_fitur.npz"
FILE_MODEL = "model_svm.joblib"


def evaluasi():
    if not os.path.exists(FILE_DATA):
        sys.exit(f"{FILE_DATA} tidak ditemukan. Jalankan `python build_dataset.py` dulu.")

    data = np.load(FILE_DATA)
    X, y = data["X"], data["y"]

    # Pembagian 75% latih : 25% uji (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    print(f"Jumlah fitur     : {X.shape[1]}")
    print(f"Jumlah data latih: {len(X_train)}")
    print(f"Jumlah data uji  : {len(X_test)}")
    print("Distribusi kelas uji:")
    for i, nama in enumerate(LABEL_NAMES):
        print(f"  - {nama}: {int(np.sum(y_test == i))} citra")
    print("-" * 55)

    konfigurasi = [
        ("Linear (C=1)", "linear", 1.0),
        ("RBF (C=1)", "rbf", 1.0),
        ("RBF (C=10)", "rbf", 10.0),
        ("RBF (C=50)", "rbf", 50.0),
    ]

    hasil = {}
    model_terlatih = {}

    for nama_cfg, kernel, C in konfigurasi:
        model = latih_svm(X_train, y_train, kernel=kernel, C=C)
        y_pred = model.predict(X_test)
        akurasi = float(np.mean(y_pred == y_test) * 100)
        hasil[nama_cfg] = akurasi
        model_terlatih[nama_cfg] = (model, kernel, C, y_pred)
        print(f"SVM {nama_cfg:<14} -> akurasi = {akurasi:.2f}%")

    cfg_terbaik = max(hasil, key=hasil.get)
    model_best, kernel_best, C_best, y_pred_best = model_terlatih[cfg_terbaik]

    print("\n" + "=" * 55)
    print(f"MODEL TERBAIK: SVM {cfg_terbaik} ({hasil[cfg_terbaik]:.2f}%)")
    print("=" * 55)

    cm = confusion_matrix(y_test, y_pred_best)
    print(f"\nConfusion Matrix (SVM {cfg_terbaik}):")
    print(cm)
    print("\nKlasifikasi Report:")
    print(classification_report(y_test, y_pred_best, target_names=LABEL_NAMES, zero_division=0))

    # Latih ulang konfigurasi terbaik pada seluruh data untuk dipakai di app_streamlit.py
    model_final = latih_svm(X, y, kernel=kernel_best, C=C_best)
    simpan_model(model_final, FILE_MODEL)
    print(f"Model final tersimpan: {FILE_MODEL}")

    # Simpan grafik
    os.makedirs("hasil", exist_ok=True)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
    disp.plot(cmap="Reds")
    plt.title(f"Confusion Matrix SVM {cfg_terbaik}")
    plt.savefig("hasil/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Grafik tersimpan: hasil/confusion_matrix.png")

    plt.figure(figsize=(7, 4))
    warna = ["#3498db", "#e74c3c", "#e67e22", "#2ecc71"]
    plt.bar(hasil.keys(), hasil.values(), color=warna)
    plt.ylim(0, 100)
    plt.ylabel("Akurasi (%)")
    plt.title("Akurasi SVM berdasarkan Konfigurasi Kernel & C")
    for i, v in enumerate(hasil.values()):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.savefig("hasil/akurasi_per_model.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Grafik tersimpan: hasil/akurasi_per_model.png")


if __name__ == "__main__":
    evaluasi()
