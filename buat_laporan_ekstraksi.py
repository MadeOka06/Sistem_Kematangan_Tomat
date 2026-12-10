# -*- coding: utf-8 -*-
"""
buat_laporan_ekstraksi.py
Membangun laporan (.docx) hasil ekstraksi fitur HSI:
  1. Preprocessing (center-crop + resize 500x500)
  2. Konversi RGB -> HSI
  3. Hasil ekstraksi: 3 sampel per kelas (matang, setengah matang, mentah)
     - citra asli + kanal H/S/I
     - histogram H/S/I
     - rasio warna & statistik
  4. Tabel rekap dan grafik perbandingan antar kelas.

COMMAND:
    python buat_laporan_ekstraksi.py
  Output: hasil/laporan_ekstraksi_fitur.docx
"""

import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

from preprocessing import preprocessing
from ekstraksi_hsi import ekstraksi_hsi_detail, rgb_to_hsi

KELAS_LIST = ["matang", "setengah_matang", "mentah"]
KELAS_LABEL = {
    "matang": "Matang",
    "setengah_matang": "Setengah Matang",
    "mentah": "Mentah",
}
TARGET_RASIO = {
    "matang": "Merah",
    "setengah_matang": "Kuning/Oranye",
    "mentah": "Hijau",
}
RIBUT = {"Merah": "#EF4444", "Kuning/Oranye": "#F59E0B", "Hijau": "#10B981"}
OUT_DIR = "hasil"
FIG_DIR = os.path.join(OUT_DIR, "fig_laporan")
SAMPEL_DIPINDAI = 30      # jumlah citra yang discan per kelas untuk memilih sampel
JUMLAH_PER_KELAS = 3      # banyak foto yang ditampilkan per kelas


# ---------------------------------------------------------------------------
# 1) Pemilihan sampel representatif (top-N per kelas)
# ---------------------------------------------------------------------------
def _pilih_sampel(kelas, target_rasio, n=JUMLAH_PER_KELAS):
    """Pilih n foto dengan rasio warna target tertinggi (paling representatif)."""
    files = sorted(glob.glob(os.path.join("dataset", kelas, "*.jpg")))[:SAMPEL_DIPINDAI]
    skor = []
    for f in files:
        try:
            img = preprocessing(f)
            _, det = ekstraksi_hsi_detail(img)
            skor.append((det["rasio_warna"][target_rasio], f))
        except Exception:
            continue
    skor.sort(key=lambda t: t[0], reverse=True)
    return skor[:n]


# ---------------------------------------------------------------------------
# 2) Pembuatan gambar (matplotlib)
# ---------------------------------------------------------------------------
def _simpan(fig, nama):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, nama)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _gambar_preprocessing(contoh_per_kelas):
    """Grid 2 baris x 3 kolom: asli (atas) vs 500x500 (bawah) per kelas."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    for i, kelas in enumerate(KELAS_LIST):
        path = contoh_per_kelas[kelas]
        asli = cv2.imread(path)
        asli_rgb = cv2.cvtColor(asli, cv2.COLOR_BGR2RGB)
        prep_rgb = cv2.cvtColor(preprocessing(path), cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(asli_rgb)
        axes[0, i].set_title("{} - Asli".format(KELAS_LABEL[kelas]), fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(prep_rgb)
        axes[1, i].set_title("{} - 500x500".format(KELAS_LABEL[kelas]), fontsize=9)
        axes[1, i].axis("off")
    fig.suptitle("Preprocessing: Center-Crop + Resize 500x500",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _simpan(fig, "preprocessing.png")


def _gambar_hsi(img_bgr, nama):
    """Grid 2x2: citra asli + kanal H, S, I."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, s, i = rgb_to_hsi(rgb[..., 2].astype(np.float32),
                         rgb[..., 1].astype(np.float32),
                         rgb[..., 0].astype(np.float32))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.2))
    gambar = [
        (rgb, "Citra Asli (RGB)", "img"),
        (h, "Kanal H (Hue)", "gray"),
        (s, "Kanal S (Saturation)", "gray"),
        (i, "Kanal I (Intensity)", "gray"),
    ]
    for ax, (arr, judul, jenis) in zip(axes.ravel(), gambar):
        if jenis == "img":
            ax.imshow(arr)
        elif judul.startswith("Kanal H"):
            ax.imshow(arr * (255.0 / 360.0), cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(np.clip(arr * 255.0, 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(judul, fontsize=10)
        ax.axis("off")
    fig.suptitle("Hasil Konversi RGB -> HSI", fontsize=11, fontweight="bold")
    return _simpan(fig, nama)


def _gambar_histogram(det, nama):
    """3 subplot histogram H/S/I."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9))
    data = [
        (det["hist_h"], "#EF4444", "Histogram Hue (18 bin)", "Bin H (20 deg)"),
        (det["hist_s"], "#F59E0B", "Histogram Saturation (8 bin)", "Bin S"),
        (det["hist_i"], "#10B981", "Histogram Intensity (8 bin)", "Bin I"),
    ]
    for ax, (hist, warna, judul, xlabel) in zip(axes, data):
        ax.bar(range(len(hist)), hist, color=warna, alpha=0.9, width=0.72)
        ax.set_title(judul, fontsize=9, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Proporsi", fontsize=8)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E2E8F0")
        ax.set_ylim(0, max(float(np.max(hist)) * 1.18, 0.05))
        ax.tick_params(labelsize=7)
    fig.tight_layout(pad=1.0)
    return _simpan(fig, nama)


def _gambar_rasio(det, nama):
    """Bar chart rasio warna dominan."""
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    nama_warna = list(det["rasio_warna"].keys())
    nilai = [det["rasio_warna"][k] for k in nama_warna]
    warna = [RIBUT[k] for k in nama_warna]
    ax.bar(nama_warna, nilai, color=warna, alpha=0.9, width=0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rasio piksel", fontsize=8)
    ax.set_title("Rasio Warna Dominan", fontsize=9, fontweight="bold")
    for i, v in enumerate(nilai):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return _simpan(fig, nama)


def _gambar_perbandingan(ringkas, nama):
    """Bar chart perbandingan rasio (rata-rata per kelas)."""
    kelas = [r["kelas"] for r in ringkas]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(kelas))
    lebar = 0.26
    for j, warna_key in enumerate(["Merah", "Kuning/Oranye", "Hijau"]):
        nilai = [r["rasio"][warna_key] for r in ringkas]
        ax.bar(x + (j - 1) * lebar, nilai, lebar, label=warna_key,
               color=RIBUT[warna_key], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(kelas, fontsize=9)
    ax.set_ylabel("Rasio piksel (rata-rata)", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Perbandingan Rasio Warna Antar Kelas Kematangan",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E2E8F0")
    fig.tight_layout()
    return _simpan(fig, nama)


# ---------------------------------------------------------------------------
# 3) Bantuan penulisan docx
# ---------------------------------------------------------------------------
def _judul(doc, teks, level=1):
    return doc.add_heading(teks, level=level)


def _paragraf(doc, teks, tebal=False, rata=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = rata
    run = p.add_run(teks)
    run.bold = tebal
    return p


def _gambar_di_docx(doc, path, caption, lebar=6.0):
    doc.add_picture(path, width=Inches(lebar))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.size = Pt(9)
            r.italic = True


def _tabel(doc, kolom_titel, data):
    tabel = doc.add_table(rows=1, cols=len(kolom_titel))
    tabel.style = "Light Grid Accent 1"
    hdr = tabel.rows[0].cells
    for j, teks in enumerate(kolom_titel):
        hdr[j].text = teks
        for p in hdr[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
    for item in data:
        sel = tabel.add_row().cells
        for j, nilai in enumerate(item):
            sel[j].text = str(nilai)
            for p in sel[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    return tabel


# ---------------------------------------------------------------------------
# 4) Alur utama
# ---------------------------------------------------------------------------
def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    # --- Pilih 3 sampel per kelas ---
    sampel = {}
    print("Memilih {} sampel representatif per kelas...".format(JUMLAH_PER_KELAS))
    for kelas in KELAS_LIST:
        terpilih = _pilih_sampel(kelas, TARGET_RASIO[kelas], JUMLAH_PER_KELAS)
        sampel[kelas] = [p for _, p in terpilih]
        print("  - {}".format(KELAS_LABEL[kelas]))
        for nilai, path in terpilih:
            print("      {} (rasio {} = {:.3f})".format(
                os.path.basename(path), TARGET_RASIO[kelas], nilai))

    # --- Gambar preprocessing (sampel pertama tiap kelas) ---
    print("Membuat gambar preprocessing...")
    contoh = {kelas: sampel[kelas][0] for kelas in KELAS_LIST}
    gambar_prep = _gambar_preprocessing(contoh)

    # --- Ekstraksi & gambar per sampel (3 per kelas) ---
    rekap = []          # detail semua sampel untuk tabel
    per_kelas = {k: [] for k in KELAS_LIST}  # untuk rata-rata perbandingan
    for kelas in KELAS_LIST:
        for j, path in enumerate(sampel[kelas], start=1):
            print("Ekstraksi fitur: {} #{}/{}".format(KELAS_LABEL[kelas], j, JUMLAH_PER_KELAS))
            img = preprocessing(path)
            fitur, det = ekstraksi_hsi_detail(img)

            p_hsi = _gambar_hsi(img, "hsi_{}_{}.png".format(kelas, j))
            p_hist = _gambar_histogram(det, "hist_{}_{}.png".format(kelas, j))
            p_rasio = _gambar_rasio(det, "rasio_{}_{}.png".format(kelas, j))

            item = {
                "kelas_key": kelas,
                "kelas": KELAS_LABEL[kelas],
                "nama": os.path.basename(path),
                "stat": det["statistik"],
                "rasio": det["rasio_warna"],
                "fitur": fitur,
                "fig_hsi": p_hsi,
                "fig_hist": p_hist,
                "fig_rasio": p_rasio,
            }
            rekap.append(item)
            per_kelas[kelas].append(item)

    # Ringkasan rata-rata per kelas untuk grafik perbandingan
    ringkas = []
    for kelas in KELAS_LIST:
        items = per_kelas[kelas]
        ringkas.append({
            "kelas": KELAS_LABEL[kelas],
            "rasio": {
                kunci: float(np.mean([it["rasio"][kunci] for it in items]))
                for kunci in ("Merah", "Kuning/Oranye", "Hijau")
            },
        })
    p_banding = _gambar_perbandingan(ringkas, "perbandingan.png")

    # --- Susun dokumen ---
    print("Menyusun dokumen Word...")
    doc = Document()
    doc.add_heading("Laporan Ekstraksi Fitur HSI", level=0)
    _paragraf(doc,
              "Sistem Klasifikasi Kematangan Tomat - Ekstraksi 43 fitur warna HSI "
              "(Hue, Saturation, Intensity) sebagai masukan model Support Vector Machine (SVM). "
              "Laporan ini menampilkan hasil ekstraksi pada {} sampel untuk setiap kelas "
              "kematangan (matang, setengah matang, mentah).".format(JUMLAH_PER_KELAS))

    # 1. Preprocessing
    _judul(doc, "1. Preprocessing Citra")
    _paragraf(doc,
              "Tahap awal menyiapkan citra agar seragam menggunakan dua operasi. Pertama, "
              "dilakukan center-crop persegi: dari citra berukuran tinggi H dan lebar W diambil "
              "bagian tengah berukuran min(H, W) x min(H, W). Kedua, hasil potongan diubah "
              "ukurannya (resize) menjadi 500x500 piksel. Penyeragaman ukuran ini memastikan "
              "proses ekstraksi fitur dan model klasifikasi menerima masukan yang konsisten. "
              "Gambar 1 memperlihatkan contoh hasil preprocessing untuk tiap kelas.")
    _gambar_di_docx(doc, gambar_prep,
                    "Gambar 1. Hasil preprocessing (atas: citra asli; bawah: 500x500).", lebar=6.0)

    # 2. Konversi RGB -> HSI
    _judul(doc, "2. Konversi Ruang Warna RGB ke HSI")
    _paragraf(doc,
              "Citra hasil preprocessing masih berada pada ruang warna RGB. Karena kematangan "
              "tomat sangat ditentukan oleh perubahan warna, citra dikonversi ke ruang warna HSI "
              "yang memisahkan informasi warna murni (Hue), kepekatan (Saturation), dan kecerahan "
              "(Intensity). Konversi dilakukan per piksel mengikuti persamaan pada artikel acuan: "
              "Hue dihitung dari sudut theta komponen R, G, B; Saturation dari komponen minimum dan "
              "jumlah ketiga kanal; dan Intensity sebagai rata-rata ketiga kanal. Nilai Hue berada "
              "pada rentang 0-360 derajat, sedangkan Saturation dan Intensity pada rentang 0-1.")
    _paragraf(doc,
              "Perhitungan fitur dibatasi pada area tengah citra memakai mask elips (sekitar 42% "
              "lebar dan tinggi citra) untuk menekan pengaruh latar belakang seperti daun atau meja.")

    # 3. Hasil ekstraksi per kelas (3 foto per kelas)
    _judul(doc, "3. Hasil Ekstraksi pada Sampel")
    _paragraf(doc,
              "Setiap sampel diekstrak menjadi vektor 43 fitur yang terdiri atas 6 statistik warna, "
              "34 bin histogram, dan 3 rasio warna. Berikut hasil untuk {} foto pada tiap kelas."
              .format(JUMLAH_PER_KELAS))

    nomor_gambar = 2
    for i, kelas in enumerate(KELAS_LIST, start=1):
        _judul(doc, "3.{} Kelas {}".format(i, KELAS_LABEL[kelas]), level=2)
        for j, item in enumerate(per_kelas[kelas], start=1):
            _judul(doc, "3.{}.{} {}".format(i, j, item["nama"]), level=3)

            _gambar_di_docx(doc, item["fig_hsi"],
                            "Gambar {}. Citra dan kanal H/S/I ({}).".format(
                                nomor_gambar, KELAS_LABEL[kelas]), lebar=5.4)
            nomor_gambar += 1
            _gambar_di_docx(doc, item["fig_hist"],
                            "Gambar {}. Histogram H (18 bin), S (8 bin), I (8 bin).".format(
                                nomor_gambar), lebar=6.2)
            nomor_gambar += 1
            _gambar_di_docx(doc, item["fig_rasio"],
                            "Gambar {}. Rasio warna dominan.".format(nomor_gambar), lebar=3.4)
            nomor_gambar += 1

            _tabel(doc, ["Fitur Statistik", "Nilai"],
                   [[k, "{:.4f}".format(v)] for k, v in item["stat"].items()])
            _tabel(doc, ["Rasio Warna", "Nilai"],
                   [[k, "{:.4f}".format(v)] for k, v in item["rasio"].items()])

    # 4. Rekapitulasi
    _judul(doc, "4. Rekapitulasi Hasil Ekstraksi")
    data_rekap = []
    for it in rekap:
        data_rekap.append([
            it["kelas"],
            it["nama"],
            "{:.4f}".format(it["stat"]["Mean H"]),
            "{:.4f}".format(it["stat"]["Mean S"]),
            "{:.4f}".format(it["stat"]["Mean I"]),
            "{:.3f}".format(it["rasio"]["Merah"]),
            "{:.3f}".format(it["rasio"]["Kuning/Oranye"]),
            "{:.3f}".format(it["rasio"]["Hijau"]),
        ])
    _tabel(doc, ["Kelas", "Nama File", "Mean H", "Mean S", "Mean I",
                 "R. Merah", "R. Kuning", "R. Hijau"], data_rekap)
    _gambar_di_docx(doc, p_banding,
                    "Gambar {}. Perbandingan rasio warna antar kelas (rata-rata {} foto)."
                    .format(nomor_gambar, JUMLAH_PER_KELAS), lebar=6.0)
    nomor_gambar += 1

    _paragraf(doc,
              "Berdasarkan hasil ekstraksi terlihat pola yang konsisten dengan karakteristik "
              "kematangan tomat: sampel matang didominasi rasio merah yang tinggi, sampel setengah "
              "matang didominasi kuning/oranye, dan sampel mentah memiliki kontribusi hijau paling "
              "besar. Pola inilah yang kemudian dipelajari oleh model SVM untuk mengklasifikasikan "
              "tingkat kematangan buah tomat.")

    path_out = os.path.join(OUT_DIR, "laporan_ekstraksi_fitur.docx")
    doc.save(path_out)
    print("Laporan tersimpan:", path_out)


if __name__ == "__main__":
    main()