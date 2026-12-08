"""
LANGKAH 4 - ALGORITMA SUPPORT VECTOR MACHINE (SVM)
Implementasi klasifikasi SVM menggunakan Pipeline (StandardScaler + SVC).

Fungsi yang tersedia:
    buat_model_svm(kernel, C)                -> membuat pipeline StandardScaler + SVC
    latih_svm(X_train, y_train, kernel, C)   -> melatih model SVM
    prediksi_svm(model, x_fitur)             -> prediksi 1 data uji + probabilitas
    simpan_model(model, path)                -> simpan model ke file .joblib
    muat_model(path)                         -> muat model dari file .joblib

COMMAND:
    python svm_model.py          (menjalankan contoh uji cepat)
"""

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABEL_NAMES = {0: "Matang", 1: "Setengah Matang", 2: "Mentah"}


def buat_model_svm(kernel="rbf", C=10.0):
    """Membuat pipeline StandardScaler + SVC."""
    return make_pipeline(
        StandardScaler(),
        SVC(kernel=kernel, C=C, gamma="scale", probability=True, random_state=42),
    )


def latih_svm(X_train, y_train, kernel="rbf", C=10.0):
    """Melatih model SVM pada data latih."""
    model = buat_model_svm(kernel=kernel, C=C)
    model.fit(np.asarray(X_train), np.asarray(y_train))
    return model


def prediksi_svm(model, x_fitur):
    """Memprediksi 1 vektor fitur.
    Mengembalikan (label_int, array_probabilitas)."""
    x_arr = np.asarray(x_fitur).reshape(1, -1)
    pred = int(model.predict(x_arr)[0])
    proba = model.predict_proba(x_arr)[0]
    return pred, proba


def simpan_model(model, path="model_svm.joblib"):
    """Menyimpan model SVM ke disk."""
    joblib.dump(model, path)


def muat_model(path="model_svm.joblib"):
    """Memuat model SVM dari disk."""
    return joblib.load(path)


if __name__ == "__main__":
    X_train = np.array([
        [0.02, 0.1, 0.7, 0.1, 0.5, 0.1],
        [0.03, 0.1, 0.68, 0.1, 0.48, 0.1],
        [0.10, 0.1, 0.7, 0.1, 0.55, 0.1],
        [0.11, 0.1, 0.65, 0.1, 0.52, 0.1],
        [0.28, 0.1, 0.6, 0.1, 0.45, 0.1],
        [0.30, 0.1, 0.58, 0.1, 0.44, 0.1],
    ])
    y_train = np.array([0, 0, 1, 1, 2, 2])

    model = latih_svm(X_train, y_train, kernel="rbf", C=10.0)
    pred, proba = prediksi_svm(model, [0.025, 0.1, 0.69, 0.1, 0.49, 0.1])
    print(f"Prediksi: {LABEL_NAMES[pred]} | Probabilitas: {[round(float(p), 3) for p in proba]}")
