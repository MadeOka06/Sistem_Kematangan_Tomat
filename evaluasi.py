"""
LANGKAH 5-6 - EVALUASI MODEL SVM
Menguji beberapa konfigurasi SVM (linear & RBF dengan variasi C), memilih model
terbaik berdasarkan cross-validation pada data latih, lalu melaporkan akurasi
pada data uji yang tidak dipakai saat pemilihan model.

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
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from svm_model import LABEL_NAMES as LABEL_MAP, buat_model_svm, latih_svm, simpan_model

FILE_DATA = "dataset_fitur.npz"
FILE_MODEL = "model_svm.joblib"
JUMLAH_FOLD = 5


def _bagi_data(X, y, grup):
    """Pisahkan 25% data uji. Jika info grup foto sumber tersedia, pastikan
    seluruh potongan dari foto yang sama masuk ke split yang sama."""
    if grup is not None and len(set(grup)) >= JUMLAH_FOLD:
        pemisah = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        idx_latih, idx_uji = next(pemisah.split(X, y, groups=grup))
        y_latih, y_uji = y[idx_latih], y[idx_uji]
        semua_kelas = set(int(k) for k in np.unique(y))
        if (set(int(k) for k in np.unique(y_latih)) == semua_kelas
                and set(int(k) for k in np.unique(y_uji)) == semua_kelas):
            return (X[idx_latih], X[idx_uji], y_latih, y_uji,
                    grup[idx_latih], "group (per foto sumber)")
        print("[!] Split per grup tidak memuat semua kelas; memakai split stratified.")

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    return X_latih, X_uji, y_latih, y_uji, None, "stratified"


def _cross_validation(X_latih, y_latih, grup_latih, kernel, C):
    """Rata-rata akurasi cross-validation pada data latih saja."""
    if grup_latih is not None:
        n_fold = min(JUMLAH_FOLD, len(set(grup_latih)))
        if n_fold >= 2:
            skor = cross_val_score(
                buat_model_svm(kernel=kernel, C=C),
                X_latih, y_latih, groups=grup_latih,
                cv=GroupKFold(n_splits=n_fold), scoring="accuracy")
            return float(np.mean(skor)), float(np.std(skor))

    jumlah_kelas = np.bincount(y_latih)
    jumlah_kelas = jumlah_kelas[jumlah_kelas > 0]
    n_fold = min(JUMLAH_FOLD, int(jumlah_kelas.min())) if len(jumlah_kelas) else 0
    if n_fold >= 2:
        skor = cross_val_score(
            buat_model_svm(kernel=kernel, C=C),
            X_latih, y_latih,
            cv=StratifiedKFold(n_splits=n_fold, shuffle=True, random_state=42),
            scoring="accuracy")
        return float(np.mean(skor)), float(np.std(skor))

    model = latih_svm(X_latih, y_latih, kernel=kernel, C=C)
    return float(model.score(X_latih, y_latih)), 0.0


def evaluasi():
    if not os.path.exists(FILE_DATA):
        sys.exit(f"{FILE_DATA} tidak ditemukan. Jalankan `python build_dataset.py` dulu.")

    data = np.load(FILE_DATA, allow_pickle=True)
    X, y = data["X"], data["y"]
    grup = np.asarray(data["grup"], dtype=str) if "grup" in data.files else None

    kelas_aktif = sorted(int(k) for k in np.unique(y))
    nama_kelas = [LABEL_MAP[k] for k in kelas_aktif]

    X_latih, X_uji, y_latih, y_uji, grup_latih, metode = _bagi_data(X, y, grup)

    print(f"Jumlah fitur          : {X.shape[1]}")
    print(f"Jumlah kelas          : {len(kelas_aktif)} ({', '.join(nama_kelas)})")
    print(f"Metode split          : {metode}")
    print(f"Jumlah data latih     : {len(X_latih)}")
    print(f"Jumlah data uji       : {len(X_uji)}")
    print("Distribusi kelas uji  :")
    for k, nama in zip(kelas_aktif, nama_kelas):
        print(f"  - {nama}: {int(np.sum(y_uji == k))} citra")
    print("-" * 60)

    konfigurasi = [
        ("Linear (C=1)", "linear", 1.0),
        ("RBF (C=1)", "rbf", 1.0),
        ("RBF (C=10)", "rbf", 10.0),
        ("RBF (C=50)", "rbf", 50.0),
    ]

    hasil_cv = {}
    for nama_cfg, kernel, C in konfigurasi:
        rata_rata, simpangan = _cross_validation(X_latih, y_latih, grup_latih, kernel, C)
        hasil_cv[nama_cfg] = rata_rata
        print(f"SVM {nama_cfg:<14} -> CV = {rata_rata * 100:.2f}% "
              f"(+/- {simpangan * 100:.2f}%)")

    cfg_terbaik = max(hasil_cv, key=hasil_cv.get)
    kernel_best, C_best = {n: (k, c) for n, k, c in konfigurasi}[cfg_terbaik]

    # Evaluasi jujur pada data uji yang tidak dipakai memilih model.
    model_uji = latih_svm(X_latih, y_latih, kernel=kernel_best, C=C_best)
    y_pred = model_uji.predict(X_uji)
    akurasi_uji = float(np.mean(y_pred == y_uji) * 100)

    print("\n" + "=" * 60)
    print(f"MODEL TERBAIK (CV): SVM {cfg_terbaik} "
          f"(CV {hasil_cv[cfg_terbaik] * 100:.2f}%)")
    print(f"Akurasi data uji    : {akurasi_uji:.2f}%")
    print("=" * 60)

    cm = confusion_matrix(y_uji, y_pred, labels=kelas_aktif)
    print(f"\nConfusion Matrix (SVM {cfg_terbaik}):")
    print(cm)
    print("\nKlasifikasi Report:")
    print(classification_report(y_uji, y_pred, labels=kelas_aktif,
                                target_names=nama_kelas, zero_division=0))

    # Latih ulang konfigurasi terbaik pada SELURUH data untuk dipakai aplikasi.
    model_final = latih_svm(X, y, kernel=kernel_best, C=C_best)
    simpan_model(model_final, FILE_MODEL)
    print(f"Model final tersimpan: {FILE_MODEL}")

    # Simpan grafik
    os.makedirs("hasil", exist_ok=True)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nama_kelas)
    disp.plot(cmap="Reds", xticks_rotation=15)
    plt.title(f"Confusion Matrix SVM {cfg_terbaik} (uji: {akurasi_uji:.1f}%)")
    plt.savefig("hasil/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Grafik tersimpan: hasil/confusion_matrix.png")

    plt.figure(figsize=(7, 4))
    warna = ["#3498db", "#e74c3c", "#e67e22", "#2ecc71"]
    plt.bar(hasil_cv.keys(), [v * 100 for v in hasil_cv.values()],
            color=warna[:len(hasil_cv)])
    plt.ylim(0, 100)
    plt.ylabel("Akurasi Cross-Validation (%)")
    plt.title("Akurasi SVM berdasarkan Konfigurasi Kernel & C")
    for i, v in enumerate(hasil_cv.values()):
        plt.text(i, v * 100 + 1, f"{v * 100:.1f}%", ha="center")
    plt.savefig("hasil/akurasi_per_model.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Grafik tersimpan: hasil/akurasi_per_model.png")

    # Simpan ringkasan teks agar mudah dilampirkan ke laporan.
    with open("hasil/laporan_evaluasi.txt", "w", encoding="utf-8") as f:
        f.write("LAPORAN EVALUASI SVM\n")
        f.write("=" * 50 + "\n")
        f.write(f"Fitur          : {X.shape[1]}\n")
        f.write(f"Kelas          : {', '.join(nama_kelas)}\n")
        f.write(f"Split          : {metode}\n")
        f.write(f"Data latih/uji : {len(X_latih)} / {len(X_uji)}\n\n")
        for nama_cfg, nilai in hasil_cv.items():
            f.write(f"CV {nama_cfg:<14}: {nilai * 100:.2f}%\n")
        f.write(f"\nModel terbaik  : SVM {cfg_terbaik}\n")
        f.write(f"Akurasi uji    : {akurasi_uji:.2f}%\n\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm) + "\n\n")
        f.write(classification_report(y_uji, y_pred, labels=kelas_aktif,
                                      target_names=nama_kelas, zero_division=0))
    print("Laporan tersimpan: hasil/laporan_evaluasi.txt")


if __name__ == "__main__":
    evaluasi()