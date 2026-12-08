"""
LANGKAH 4 - ALGORITMA K-NEAREST NEIGHBOR (KNN)
Implementasi klasifikasi KNN menggunakan Euclidean Distance (Persamaan 5 artikel).

Fungsi yang tersedia:
    euclidean(a, b)                          -> jarak antara 2 vektor fitur
    knn_predict(X_train, y_train, x_test, K) -> prediksi 1 data uji
    knn_predict_all(X_train, y_train, X_test, K) -> prediksi banyak data uji

COMMAND:
    python knn.py          (menjalankan contoh uji cepat)
"""

import sys
import numpy as np

LABEL_NAMES = {0: "Matang", 1: "Setengah Matang", 2: "Mentah"}


def euclidean(a, b):
    """Euclidean Distance antara dua vektor fitur (Persamaan 5)."""
    return np.sqrt(np.sum((np.array(a) - np.array(b)) ** 2))


def knn_predict(X_train, y_train, x_test, K=5):
    """Memprediksi kelas untuk 1 data uji:
       1. hitung jarak ke semua data latih (vektorisasi NumPy)
       2. urutkan, ambil K tetangga terdekat
       3. pilih kelas mayoritas dari K tetangga (majority voting)
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    x_test = np.asarray(x_test)

    jarak = np.linalg.norm(X_train - x_test, axis=1)
    idx = np.argsort(jarak)[:K]          # indeks K tetangga terdekat
    k_labels = y_train[idx]
    # kelas mayoritas
    counts = np.bincount(k_labels, minlength=len(LABEL_NAMES))
    return int(np.argmax(counts))


def knn_predict_all(X_train, y_train, X_test, K=5):
    """Memprediksi semua data uji sekaligus (hasil: array label)."""
    return np.array([knn_predict(X_train, y_train, x, K) for x in X_test])


if __name__ == "__main__":
    # Contoh uji cepat (tanpa perlu dataset):
    # fitur [meanH, meanS, meanI], kelas: 0=Matang, 1=Setengah, 2=Mentah
    X_train = np.array([
        [0.035, 0.64, 0.38],  # matang (hue kecil/merah)
        [0.040, 0.62, 0.37],  # matang
        [0.070, 0.68, 0.42],  # setengah matang
        [0.075, 0.66, 0.43],  # setengah matang
        [0.225, 0.60, 0.40],  # mentah (hue besar/hijau)
        [0.220, 0.58, 0.39],  # mentah
    ])
    y_train = np.array([0, 0, 1, 1, 2, 2])

    X_test = np.array([[0.038, 0.63, 0.38]])  # seharusnya: matang

    for K in (3, 5, 7):
        pred = knn_predict_all(X_train, y_train, X_test, K)[0]
        print(f"K={K} -> prediksi: {LABEL_NAMES[pred]}")