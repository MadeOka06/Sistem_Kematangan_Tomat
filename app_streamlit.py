"""
LANGKAH 7 (OPSIONAL) - APLIKASI WEB INTERAKTIF
Menjalankan sistem klasifikasi melalui antarmuka web (Streamlit) dengan 2 mode:
  1. Banyak Buah dalam 1 Foto (Multi-Kriteria): mendeteksi semua tomat,
     memberi lingkaran berwarna (Merah=Matang, Kuning=Setengah Matang, Hijau=Mentah),
     serta menampilkan proses per step.
  2. 1 Buah Tunggal: klasifikasi 1 foto buah tomat + visualisasi proses per step.

COMMAND:
    streamlit run app_streamlit.py
"""

import importlib
import os
import tempfile
import numpy as np
import cv2
import matplotlib.pyplot as plt
import streamlit as st

# Muat ulang modul lokal setiap kali skrip dijalankan ulang. Streamlit menyimpan
# modul yang sudah diimpor di memori, sehingga tanpa ini perubahan pada
# ekstraksi_hsv.py / svm_model.py / deteksi_multi.py baru berlaku setelah
# server di-restart (bisa memicu error "X has 58 features, but ... expects 43").
import ekstraksi_hsv as _ekstraksi_hsv_mod
import svm_model as _svm_mod
import deteksi_multi as _deteksi_multi_mod
importlib.reload(_ekstraksi_hsv_mod)
importlib.reload(_svm_mod)
importlib.reload(_deteksi_multi_mod)

from preprocessing import preprocessing
from ekstraksi_hsv import ekstraksi_hsv_detail
from deteksi_multi import deteksi_dan_klasifikasi_multi
from svm_model import latih_svm, muat_model, prediksi_svm

LABEL_NAMES = {0: "Matang 🍅", 1: "Setengah Matang", 2: "Mentah"}
FILE_DATA = "dataset_fitur.npz"
FILE_MODEL = "model_svm.joblib"

st.set_page_config(page_title="Klasifikasi Kematangan Tomat", layout="wide")
st.title("🍅 Klasifikasi Kematangan Tomat (SVM + HSV)")
st.caption("Mendukung deteksi banyak kriteria dalam 1 foto maupun klasifikasi 1 buah tunggal beserta proses per step.")


@st.cache_resource
def load_or_train_model():
    """Muat model tersimpan; latih ulang otomatis bila jumlah fiturnya tidak
    cocok dengan dataset (misalnya setelah dataset diperbarui)."""
    data = np.load(FILE_DATA) if os.path.exists(FILE_DATA) else None

    if os.path.exists(FILE_MODEL):
        model = muat_model(FILE_MODEL)
        if data is None or getattr(model, "n_features_in_", None) == data["X"].shape[1]:
            return model, "model_svm.joblib"

    if data is not None:
        return latih_svm(data["X"], data["y"], kernel="rbf", C=10.0), "latih dari dataset_fitur.npz"
    return None, None


def _plot_histogram_hsv(hist_h, hist_s, hist_v):
    """Membuat grafik 3 subplot untuk histogram H, S, dan V."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    axes[0].bar(range(len(hist_h)), hist_h, color="#e74c3c")
    axes[0].set_title("Histogram Hue (18 bin)")
    axes[0].set_xlabel("Bin H")

    axes[1].bar(range(len(hist_s)), hist_s, color="#f39c12")
    axes[1].set_title("Histogram Saturation (8 bin)")
    axes[1].set_xlabel("Bin S")

    axes[2].bar(range(len(hist_v)), hist_v, color="#3498db")
    axes[2].set_title("Histogram Value (8 bin)")
    axes[2].set_xlabel("Bin V")

    plt.tight_layout()
    return fig


model, sumber = load_or_train_model()
if model is None:
    st.error("Model & dataset belum ada. Jalankan dulu:\n\n`python main.py`")
    st.stop()

st.sidebar.success(f"Model SVM siap ({sumber})")
mode = st.sidebar.radio(
    "Mode Analisis",
    [
        "Banyak Buah dalam 1 Foto (Multi-Kriteria)",
        "1 Buah Tunggal (Klasik)",
    ],
)

if mode == "Banyak Buah dalam 1 Foto (Multi-Kriteria)":
    min_radius = st.sidebar.slider("Radius minimum buah (px)", 8, 35, 12, 1)
    st.sidebar.markdown(
        "**Legenda Warna Lingkaran:**\n"
        "- 🔴 **Merah:** Matang\n"
        "- 🟡 **Kuning:** Setengah Matang\n"
        "- 🟢 **Hijau:** Mentah"
    )

uploaded_file = st.file_uploader("Upload citra tomat (JPG/PNG)", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        img_asli_bgr = cv2.imread(tmp_path)
        if img_asli_bgr is None:
            st.error("Gagal membaca file citra.")
            st.stop()

        h_asli, w_asli = img_asli_bgr.shape[:2]
        img_asli_rgb = cv2.cvtColor(img_asli_bgr, cv2.COLOR_BGR2RGB)

        if mode == "Banyak Buah dalam 1 Foto (Multi-Kriteria)":
            img_hasil_bgr, deteksi, ringkasan, detail_step = deteksi_dan_klasifikasi_multi(
                img_asli_bgr, model, min_radius=min_radius
            )
            img_hasil_rgb = cv2.cvtColor(img_hasil_bgr, cv2.COLOR_BGR2RGB)

            # ================= RINGKASAN HASIL =================
            st.divider()
            st.subheader(f"Total Tomat Terdeteksi: {len(deteksi)} buah")
            k1, k2, k3 = st.columns(3)
            k1.metric("🔴 Matang (Lingkaran Merah)", f"{ringkasan[0]} buah")
            k2.metric("🟡 Setengah Matang (Lingkaran Kuning)", f"{ringkasan[1]} buah")
            k3.metric("🟢 Mentah (Lingkaran Hijau)", f"{ringkasan[2]} buah")

            c_res1, c_res2 = st.columns(2)
            with c_res1:
                st.image(img_asli_rgb, caption=f"Step 1 — Citra Asli ({w_asli}×{h_asli} px)", width="stretch")
            with c_res2:
                st.image(img_hasil_rgb, caption="Hasil Deteksi & Klasifikasi Multi-Kriteria", width="stretch")

            # ================= STEP 2: SEGMENTASI & MORFOLOGI =================
            st.divider()
            st.markdown("### Step 2 — Segmentasi Warna HSV & Operasi Morfologi")
            st.caption("Memisahkan kandidat area buah (merah, kuning/oranye, hijau cerah halus) dari latar belakang daun.")
            s1, s2, s3, s4 = st.columns(4)
            s1.image(detail_step["mask_merah"], caption="Mask Merah", width="stretch")
            s2.image(detail_step["mask_kuning"], caption="Mask Kuning/Oranye", width="stretch")
            s3.image(detail_step["mask_hijau"], caption="Mask Hijau Buah", width="stretch")
            s4.image(detail_step["mask_bersih"], caption="Mask Gabungan (Morfologi)", width="stretch")

            # ================= STEP 3: DETAIL PER BUAH =================
            st.divider()
            st.markdown("### Step 3 — Klasifikasi SVM per Kandidat Buah")
            if deteksi:
                tabel = [
                    {
                        "No": f"#{d['id']}",
                        "Kriteria": d["kelas"],
                        "Warna Lingkaran": {0: "Merah", 1: "Kuning", 2: "Hijau"}[d["kelas_idx"]],
                        "Keyakinan SVM": f"{d['keyakinan'] * 100:.1f}%",
                        "Posisi (x, y)": f"{d['pusat']}",
                        "Radius (px)": d["radius"],
                    }
                    for d in deteksi
                ]
                st.dataframe(tabel, width="stretch", hide_index=True)
            else:
                st.warning("Tidak ada buah yang terdeteksi. Coba kecilkan 'Radius minimum buah' di sidebar.")

        else:
            # ================= MODE 1 BUAH TUNGGAL =================
            img_prep = preprocessing(tmp_path)
            img_prep_rgb = cv2.cvtColor(img_prep, cv2.COLOR_BGR2RGB)
            fitur, detail = ekstraksi_hsv_detail(img_prep)
            pred, proba = prediksi_svm(model, fitur)
            hasil = LABEL_NAMES[pred]

            st.divider()
            st.subheader(f"Hasil Akhir Klasifikasi: **{hasil}**")
            col_r1, col_r2, col_r3 = st.columns(3)
            for idx, nama in LABEL_NAMES.items():
                with (col_r1, col_r2, col_r3)[idx]:
                    st.metric(nama, f"{proba[idx] * 100:.1f}%")

            st.divider()
            st.markdown("### Step 1 — Citra Asli & Preprocessing")
            st.caption("Crop persegi di bagian tengah citra lalu resize ke 500×500 piksel.")
            c1, c2 = st.columns(2)
            with c1:
                st.image(img_asli_rgb, caption=f"Citra Asli ({w_asli}×{h_asli} px)", width="stretch")
            with c2:
                st.image(img_prep_rgb, caption="Hasil Preprocessing (500×500 px)", width="stretch")

            st.divider()
            st.markdown("### Step 2 — Konversi Ruang Warna HSV & Masking ROI")
            hsv = detail["hsv"]
            mask = detail["mask"]
            img_masked_rgb = cv2.bitwise_and(img_prep_rgb, img_prep_rgb, mask=mask)
            h_vis = (hsv[..., 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8)

            m1, m2, m3, m4 = st.columns(4)
            m1.image(img_masked_rgb, caption="ROI Mask Elips Tengah", width="stretch")
            m2.image(h_vis, caption="Channel H (Hue)", width="stretch")
            m3.image(hsv[..., 1], caption="Channel S (Saturation)", width="stretch")
            m4.image(hsv[..., 2], caption="Channel V (Value)", width="stretch")

            st.divider()
            st.markdown("### Step 3 — Ekstraksi Fitur HSV (43 Fitur)")
            stat_cols = st.columns(6)
            for col, (k_stat, v_stat) in zip(stat_cols, detail["statistik"].items()):
                col.metric(k_stat, f"{v_stat:.4f}")

            fig_hist = _plot_histogram_hsv(detail["hist_h"], detail["hist_s"], detail["hist_v"])
            st.pyplot(fig_hist)
            plt.close(fig_hist)

            for nama_warna, rasio in detail["rasio_warna"].items():
                st.progress(min(float(rasio), 1.0), text=f"{nama_warna}: {rasio * 100:.1f}%")

            st.divider()
            st.markdown("### Step 4 — Klasifikasi Support Vector Machine (SVM)")
            for idx, nama in LABEL_NAMES.items():
                st.progress(float(proba[idx]), text=f"{nama}: {proba[idx] * 100:.1f}%")
            st.info(f"Prediksi kelas dengan probabilitas tertinggi: **{hasil}** ({proba[pred] * 100:.1f}%)")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)