"""
deteksi_multi.py - DETEKSI & KLASIFIKASI BANYAK TOMAT DALAM SATU FOTO
Menggunakan segmentasi warna HSV + morfologi + pemisahan objek (distance transform)
lalu mengklasifikasikan setiap buah menggunakan ekstraksi_hsi + model SVM.

Warna lingkaran hasil:
  - Matang          -> Merah
  - Setengah Matang -> Kuning
  - Mentah          -> Hijau
"""

import cv2
import numpy as np

from ekstraksi_hsi import ekstraksi_hsi
from svm_model import prediksi_svm

LABEL_NAMES = {0: "Matang", 1: "Setengah Matang", 2: "Mentah"}

# Warna lingkaran dalam format BGR (OpenCV)
WARNA_BGR = {
    0: (0, 0, 255),     # Merah  -> Matang
    1: (0, 255, 255),   # Kuning -> Setengah Matang
    2: (0, 220, 0),     # Hijau  -> Mentah
}


def _segmentasi_kandidat_tomat(img_bgr):
    """Membuat mask biner kandidat buah tomat (merah, kuning/oranye, dan hijau cerah halus)
    sambil menekan area daun yang gelap dan bertekstur kasar."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H = hsv[..., 0]
    S = hsv[..., 1]
    V = hsv[..., 2]

    # 1. Mask buah matang (merah) & setengah matang (kuning/oranye)
    mask_merah = (((H <= 13) | (H >= 165)) & (S >= 75) & (V >= 45)).astype(np.uint8) * 255
    mask_kuning = ((H > 13) & (H <= 30) & (S >= 65) & (V >= 75)).astype(np.uint8) * 255

    # 2. Mask kandidat tomat hijau (lebih cerah & lebih halus daripada daun)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lap = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
    tek_halus = cv2.GaussianBlur(lap, (11, 11), 0) < 12.0

    mask_hijau = (
        (H >= 28) & (H <= 58) & (S >= 55) & (S <= 190) & (V >= 95) & tek_halus
    ).astype(np.uint8) * 255

    mask_gabungan = cv2.bitwise_or(mask_merah, mask_kuning)
    mask_gabungan = cv2.bitwise_or(mask_gabungan, mask_hijau)

    # Bersihkan noise kecil dan rapikan bentuk buah
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_bersih = cv2.morphologyEx(mask_gabungan, cv2.MORPH_OPEN, k_small, iterations=2)
    mask_bersih = cv2.morphologyEx(mask_bersih, cv2.MORPH_CLOSE, k_med, iterations=2)

    return mask_bersih, mask_merah, mask_kuning, mask_hijau


def _ekstrak_kandidat_lingkaran(mask_bersih, min_radius=12, max_radius_ratio=0.18):
    """Mencari kandidat lingkaran buah dari mask menggunakan distance transform
    agar buah yang berdempetan tetap terpisah."""
    h_img, w_img = mask_bersih.shape[:2]
    luas_img = h_img * w_img
    max_radius = int(min(h_img, w_img) * max_radius_ratio)

    dist = cv2.distanceTransform(mask_bersih, cv2.DIST_L2, 5)
    # Puncak lokal (pusat buah) dengan jarak minimal antar pusat
    dist_blur = cv2.GaussianBlur(dist, (5, 5), 0)
    kernel_nms = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    local_max = (dist_blur == cv2.dilate(dist_blur, kernel_nms)) & (dist_blur >= min_radius * 0.75)

    ys, xs = np.where(local_max)
    kandidat = []
    for y, x in zip(ys, xs):
        r = int(round(dist[y, x] * 1.15))
        if r < min_radius or r > max_radius:
            continue
        kandidat.append((int(x), int(y), r, float(dist[y, x])))

    # Urutkan dari radius terbesar, lalu buang lingkaran yang terlalu tumpang-tindih (NMS)
    kandidat.sort(key=lambda t: t[3], reverse=True)
    terpilih = []
    for x, y, r, skor in kandidat:
        tumpang = False
        for tx, ty, tr in terpilih:
            jarak = np.hypot(x - tx, y - ty)
            if jarak < max(r, tr) * 0.75:
                tumpang = True
                break
        if not tumpang:
            # Cek rasio piksel aktif di dalam lingkaran (menolak garis daun tipis)
            roi_mask = np.zeros_like(mask_bersih)
            cv2.circle(roi_mask, (x, y), r, 255, -1)
            isi = cv2.countNonZero(cv2.bitwise_and(mask_bersih, roi_mask))
            luas_lingkaran = np.pi * (r ** 2) + 1e-6
            if isi / luas_lingkaran >= 0.45 and (luas_lingkaran / luas_img) <= 0.15:
                terpilih.append((x, y, r))

    return terpilih


def deteksi_dan_klasifikasi_multi(img_bgr, model, min_radius=12):
    """Mendeteksi banyak tomat dalam satu foto dan memberi lingkaran berwarna sesuai kelas.
    Mengembalikan (img_hasil_bgr, daftar_deteksi, ringkasan_jumlah, detail_step)."""
    h_img, w_img = img_bgr.shape[:2]

    # Samakan skala kerja agar parameter ukuran konsisten untuk berbagai resolusi foto
    skala = 1.0
    if max(h_img, w_img) > 900:
        skala = 900.0 / max(h_img, w_img)
        img_kerja = cv2.resize(img_bgr, (int(w_img * skala), int(h_img * skala)))
    else:
        img_kerja = img_bgr.copy()

    mask_bersih, mask_merah, mask_kuning, mask_hijau = _segmentasi_kandidat_tomat(img_kerja)
    lingkaran_list = _ekstrak_kandidat_lingkaran(mask_bersih, min_radius=min_radius)

    img_hasil = img_bgr.copy()
    deteksi = []
    ringkasan = {0: 0, 1: 0, 2: 0}

    hk, wk = img_kerja.shape[:2]

    for idx, (xk, yk, rk) in enumerate(lingkaran_list, start=1):
        # Crop ROI buah dari citra asli dengan sedikit padding
        x_asli = int(round(xk / skala))
        y_asli = int(round(yk / skala))
        r_asli = int(round(rk / skala))

        pad = int(round(r_asli * 1.2))
        x1 = max(0, x_asli - pad)
        y1 = max(0, y_asli - pad)
        x2 = min(w_img, x_asli + pad)
        y2 = min(h_img, y_asli + pad)

        roi = img_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        roi_500 = cv2.resize(roi, (500, 500))
        fitur = ekstraksi_hsi(roi_500)
        pred, proba = prediksi_svm(model, fitur)

        ringkasan[pred] += 1
        warna = WARNA_BGR[pred]
        tebal = max(2, int(round(min(h_img, w_img) / 220)))

        # Gambar lingkaran berwarna sesuai kriteria
        cv2.circle(img_hasil, (x_asli, y_asli), r_asli, warna, tebal)

        # Label nomor kecil agar mudah dicocokkan dengan tabel hasil
        teks = f"#{idx}"
        cv2.putText(
            img_hasil,
            teks,
            (max(5, x_asli - r_asli // 2), max(20, y_asli - r_asli - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            warna,
            2,
            cv2.LINE_AA,
        )

        deteksi.append({
            "id": idx,
            "kelas_idx": pred,
            "kelas": LABEL_NAMES[pred],
            "keyakinan": float(proba[pred]),
            "pusat": (x_asli, y_asli),
            "radius": r_asli,
        })

    detail_step = {
        "img_kerja": img_kerja,
        "mask_bersih": mask_bersih,
        "mask_merah": mask_merah,
        "mask_kuning": mask_kuning,
        "mask_hijau": mask_hijau,
    }
    return img_hasil, deteksi, ringkasan, detail_step
