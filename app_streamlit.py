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

import html
import importlib
import os
import tempfile
import textwrap
import urllib.parse
import cv2
import matplotlib.pyplot as plt
import numpy as np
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

from deteksi_multi import deteksi_dan_klasifikasi_multi
from ekstraksi_hsv import ekstraksi_hsv_detail
from preprocessing import preprocessing
from svm_model import latih_svm, muat_model, prediksi_svm

LABEL_NAMES = {0: "Matang", 1: "Setengah Matang", 2: "Mentah"}
FILE_DATA = "dataset_fitur.npz"
FILE_MODEL = "model_svm.joblib"

STEPS = [
    (1, "Welcome"),
    (2, "Mode"),
    (3, "Config"),
    (4, "Upload"),
    (5, "Summary"),
]

MODES = [
    "Banyak Buah dalam 1 Foto (Multi-Kriteria)",
    "1 Buah Tunggal (Klasik)",
]

CLASS_THEME = {
    0: {
        "nama": "Matang",
        "accent": "#EF4444",
        "soft_bg": "#FEF2F2",
        "border": "#FECACA",
        "marker": "Lingkaran Merah",
        "desc": "Kematangan optimal dengan dominasi spektrum warna merah penuh.",
    },
    1: {
        "nama": "Setengah Matang",
        "accent": "#F59E0B",
        "soft_bg": "#FFFBEB",
        "border": "#FDE68A",
        "marker": "Lingkaran Kuning",
        "desc": "Fase transisi warna kuning-oranye menuju tingkat matang penuh.",
    },
    2: {
        "nama": "Mentah",
        "accent": "#10B981",
        "soft_bg": "#ECFDF5",
        "border": "#A7F3D0",
        "marker": "Lingkaran Hijau",
        "desc": "Dominasi warna hijau klorofil, buah belum mencapai tahap matang.",
    },
}

st.set_page_config(
    page_title="TomatoVision · Klasifikasi Kematangan Tomat",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _topo_bg_uri():
    """SVG pola garis kontur topografi halus untuk latar pastel."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="520" viewBox="0 0 720 520" fill="none">'
        '<g stroke="#94A3B8" stroke-opacity="0.16" stroke-width="1.2">'
        '<path d="M-40 120 C 80 40, 210 190, 340 110 C 470 30, 610 170, 760 90"/>'
        '<path d="M-40 165 C 95 85, 225 235, 360 155 C 495 75, 625 215, 760 135"/>'
        '<path d="M-40 210 C 110 135, 240 280, 380 200 C 520 120, 640 255, 760 180"/>'
        '<path d="M-40 260 C 125 185, 255 325, 400 245 C 545 165, 655 295, 760 225"/>'
        '<path d="M-40 315 C 140 240, 270 375, 420 295 C 570 215, 670 340, 760 275"/>'
        '<path d="M-40 370 C 155 295, 285 425, 440 345 C 595 265, 685 385, 760 325"/>'
        '<path d="M-40 430 C 170 355, 300 475, 460 395 C 620 315, 700 430, 760 380"/>'
        '<ellipse cx="140" cy="80" rx="135" ry="62" transform="rotate(-14 140 80)"/>'
        '<ellipse cx="140" cy="80" rx="92" ry="40" transform="rotate(-14 140 80)"/>'
        '<ellipse cx="590" cy="420" rx="145" ry="68" transform="rotate(12 590 420)"/>'
        '<ellipse cx="590" cy="420" rx="95" ry="42" transform="rotate(12 590 420)"/>'
        '</g>'
        '</svg>'
    )
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def _inject_wizard_css(max_width_px):
    """Menerapkan desain light-pastel minimalis dengan kartu wizard terpusat."""
    topo_uri = _topo_bg_uri()
    css = textwrap.dedent(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #111827;
        }}

        /* Sembunyikan sidebar & tombol collapse karena kontrol sudah terintegrasi di wizard */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {{
            display: none !important;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Latar pastel lembut + garis kontur topografi */
        [data-testid="stAppViewContainer"] {{
            background-color: #F6F8FC;
            background-image:
                url("{topo_uri}"),
                radial-gradient(circle at 12% 85%, rgba(199, 210, 254, 0.55) 0%, transparent 48%),
                radial-gradient(circle at 88% 15%, rgba(254, 215, 195, 0.52) 0%, transparent 45%),
                radial-gradient(circle at 50% 50%, rgba(255, 255, 255, 0.85) 0%, rgba(246, 248, 252, 0.95) 100%);
            background-size: 720px 520px, 100% 100%, 100% 100%, 100% 100%;
            background-attachment: fixed;
        }}

        .block-container {{
            max-width: {max_width_px}px;
            padding-top: 2.2rem;
            padding-bottom: 3.5rem;
            margin: 0 auto;
        }}

        /* Brand Header di atas Stepper */
        .tv-brand {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.65rem;
            margin-bottom: 1.25rem;
        }}
        .tv-brand-icon {{
            width: 30px;
            height: 30px;
            border-radius: 9px;
            background: #10B981;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 14px rgba(16, 185, 129, 0.25);
        }}
        .tv-brand-name {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #111827;
        }}

        /* Floating Pill Stepper Bar */
        .tv-stepper-wrap {{
            display: flex;
            justify-content: center;
            margin-bottom: 1.35rem;
        }}
        .tv-stepper {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            background: #FFFFFF;
            padding: 0.5rem 0.75rem;
            border-radius: 999px;
            border: 1px solid rgba(226, 232, 240, 0.95);
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.045);
            width: 100%;
        }}
        .tv-step-item {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.36rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
            color: #6B7280;
            background: #F8FAFC;
            border: 1px solid #F1F5F9;
            white-space: nowrap;
        }}
        .tv-step-item.done {{
            background: #F8FAFC;
            color: #374151;
        }}
        .tv-step-item.active {{
            background: #111827;
            color: #FFFFFF;
            border-color: #111827;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(17, 24, 39, 0.14);
        }}
        .tv-step-badge-done {{
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #10B981;
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.68rem;
            font-weight: 700;
        }}
        .tv-step-badge-num {{
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #FFFFFF;
            color: #111827;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.7rem;
            font-weight: 700;
        }}
        .tv-step-badge-pending {{
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #E5E7EB;
            color: #6B7280;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.7rem;
            font-weight: 600;
        }}
        .tv-step-chevron {{
            font-size: 0.85rem;
            opacity: 0.85;
            margin-left: 0.15rem;
        }}

        /* Main White Card */
        .st-key-wizard_card {{
            background: #FFFFFF !important;
            border: 1px solid rgba(226, 232, 240, 0.95) !important;
            border-radius: 26px !important;
            padding: 2rem 2.25rem 1.85rem 2.25rem !important;
            box-shadow: 0 20px 50px rgba(15, 23, 42, 0.06), 0 4px 16px rgba(15, 23, 42, 0.03) !important;
        }}

        /* Card Title & Subtitle */
        .tv-card-head {{
            text-align: center;
            margin-bottom: 1.45rem;
        }}
        .tv-card-title {{
            font-size: 1.72rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #111827;
            margin: 0 0 0.35rem 0;
        }}
        .tv-card-sub {{
            font-size: 0.9rem;
            color: #6B7280;
            margin: 0;
            line-height: 1.45;
        }}

        /* Upload Dropzone — meniru desain kotak dashed bersih pada referensi */
        [data-testid="stFileUploader"] label {{
            display: none;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: #FFFFFF !important;
            border: 1.5px dashed #CBD5E1 !important;
            border-radius: 18px !important;
            padding: 2.35rem 1.5rem !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            gap: 0.75rem !important;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: #10B981 !important;
            background: #FAFFFD !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            gap: 0.35rem !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] > div {{
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] span {{
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            color: #1F2937 !important;
        }}
        [data-testid="stFileUploaderDropzoneInstructions"] small {{
            font-size: 0.84rem !important;
            color: #9CA3AF !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            border-radius: 999px !important;
            border: 1px solid #E5E7EB !important;
            background: #FFFFFF !important;
            color: #4B5563 !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.45rem 1.45rem !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
            transition: all 0.18s ease !important;
        }}
        [data-testid="stFileUploaderDropzone"] button:hover {{
            border-color: #10B981 !important;
            color: #059669 !important;
            background: #F0FDF4 !important;
        }}

        /* Tombol Back (Putih Pill) & Next (Hijau Pill) */
        .st-key-btn_back button {{
            width: 100%;
            height: 46px;
            border-radius: 999px !important;
            background: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            color: #374151 !important;
            font-weight: 500 !important;
            font-size: 0.92rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
        }}
        .st-key-btn_back button:hover {{
            background: #F9FAFB !important;
            border-color: #D1D5DB !important;
            color: #111827 !important;
        }}

        .st-key-btn_next button {{
            width: 100%;
            height: 46px;
            border-radius: 999px !important;
            background: #10B981 !important;
            border: 1px solid #10B981 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            box-shadow: 0 8px 20px rgba(16, 185, 129, 0.24) !important;
        }}
        .st-key-btn_next button:hover {{
            background: #059669 !important;
            border-color: #059669 !important;
            box-shadow: 0 10px 24px rgba(16, 185, 129, 0.30) !important;
        }}

        /* Tombol Download Pill */
        .stDownloadButton button {{
            border-radius: 999px !important;
            background: #F0FDF4 !important;
            border: 1px solid #A7F3D0 !important;
            color: #047857 !important;
            font-weight: 600 !important;
        }}
        .stDownloadButton button:hover {{
            background: #DCFCE7 !important;
            border-color: #10B981 !important;
        }}

        /* File preview pill di Upload step */
        .tv-file-chip {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.75rem 1rem;
            margin-top: 0.85rem;
            border-radius: 14px;
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            font-size: 0.86rem;
            color: #065F46;
        }}

        /* Info / Mode boxes */
        .tv-soft-card {{
            border-radius: 16px;
            padding: 1rem 1.15rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            margin-bottom: 0.75rem;
        }}
        .tv-soft-title {{
            font-size: 0.92rem;
            font-weight: 600;
            color: #111827;
            margin-bottom: 0.25rem;
        }}
        .tv-soft-desc {{
            font-size: 0.83rem;
            color: #6B7280;
            line-height: 1.45;
        }}

        /* KPI Metric Cards */
        .tv-kpi {{
            border-radius: 16px;
            padding: 0.95rem 1.05rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            margin-bottom: 0.5rem;
        }}
        .tv-kpi-top {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #6B7280;
            margin-bottom: 0.35rem;
        }}
        .tv-kpi-val {{
            font-size: 1.55rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.15;
        }}
        .tv-kpi-sub {{
            font-size: 0.75rem;
            color: #6B7280;
            margin-top: 0.25rem;
        }}

        /* Verdict Banner */
        .tv-verdict {{
            border-radius: 18px;
            padding: 1.15rem 1.35rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 1rem;
        }}

        /* Tabs minimalis bersih */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.4rem;
            background: #F3F4F6;
            padding: 0.3rem;
            border-radius: 999px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 999px;
            padding: 0.42rem 1rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: #6B7280;
        }}
        .stTabs [aria-selected="true"] {{
            background: #FFFFFF !important;
            color: #111827 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Gauge bar */
        .tv-gauge-wrap {{
            margin-bottom: 0.75rem;
        }}
        .tv-gauge-head {{
            display: flex;
            justify-content: space-between;
            font-size: 0.84rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.28rem;
        }}
        .tv-gauge-track {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: #E5E7EB;
            overflow: hidden;
        }}
        .tv-gauge-fill {{
            height: 100%;
            border-radius: 999px;
        }}

        /* Image frame */
        [data-testid="stImage"] img {{
            border-radius: 14px;
            border: 1px solid #E5E7EB;
        }}

        /* Radio styling di step Mode */
        .stRadio label {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.4rem;
        }}
        </style>
        """
    )
    st.markdown(css, unsafe_allow_html=True)


def _render_brand_and_stepper(active_step):
    """Menampilkan logo brand di atas dan pill stepper 5 langkah persis gaya referensi."""
    brand_svg = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="13" r="8"/>'
        '<path d="M12 5V3"/>'
        '<path d="M9 5c1.5 1 4.5 1 6 0"/>'
        '</svg>'
    )
    st.markdown(
        f'<div class="tv-brand">'
        f'<span class="tv-brand-icon">{brand_svg}</span>'
        f'<span class="tv-brand-name">TomatoVision</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    pills = []
    for num, label in STEPS:
        if num < active_step:
            pills.append(
                f'<div class="tv-step-item done">'
                f'<span class="tv-step-badge-done">✓</span>'
                f'<span>{html.escape(label)}</span>'
                f'</div>'
            )
        elif num == active_step:
            chevron = '<span class="tv-step-chevron">›</span>' if num < len(STEPS) else ""
            pills.append(
                f'<div class="tv-step-item active">'
                f'<span class="tv-step-badge-num">{num}</span>'
                f'<span>{html.escape(label)}</span>'
                f'{chevron}'
                f'</div>'
            )
        else:
            pills.append(
                f'<div class="tv-step-item">'
                f'<span class="tv-step-badge-pending">{num}</span>'
                f'<span>{html.escape(label)}</span>'
                f'</div>'
            )

    st.markdown(
        f'<div class="tv-stepper-wrap"><div class="tv-stepper">{"".join(pills)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_card_header(title, subtitle):
    st.markdown(
        f'<div class="tv-card-head">'
        f'<h1 class="tv-card-title">{html.escape(title)}</h1>'
        f'<p class="tv-card-sub">{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_kpi_card(label, value, sub, dot_color):
    return (
        f'<div class="tv-kpi">'
        f'<div class="tv-kpi-top">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block;"></span>'
        f'{html.escape(label)}</div>'
        f'<div class="tv-kpi-val">{html.escape(str(value))}</div>'
        f'<div class="tv-kpi-sub">{html.escape(str(sub))}</div>'
        f'</div>'
    )


def _render_gauge(label, ratio, color):
    pct = max(0.0, min(float(ratio) * 100.0, 100.0))
    st.markdown(
        f'<div class="tv-gauge-wrap">'
        f'<div class="tv-gauge-head"><span>{html.escape(label)}</span><span>{pct:.1f}%</span></div>'
        f'<div class="tv-gauge-track">'
        f'<div class="tv-gauge-fill" style="width:{pct:.1f}%;background:{color};"></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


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
    """Membuat grafik 3 subplot terang minimalis untuk histogram H, S, dan V."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), facecolor="#FFFFFF")
    configs = [
        (hist_h, "#EF4444", "Histogram Hue (18 bin)", "Bin H"),
        (hist_s, "#F59E0B", "Histogram Saturation (8 bin)", "Bin S"),
        (hist_v, "#10B981", "Histogram Value (8 bin)", "Bin V"),
    ]
    for ax, (data_hist, color, title, xlabel) in zip(axes, configs):
        ax.set_facecolor("#F8FAFC")
        ax.bar(range(len(data_hist)), data_hist, color=color, alpha=0.9, width=0.72)
        ax.set_title(title, color="#111827", fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#6B7280", fontsize=8.5)
        ax.tick_params(colors="#6B7280", labelsize=8)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.spines["left"].set_color("#CBD5E1")
        ax.set_ylim(0, max(float(np.max(data_hist)) * 1.18, 0.05))
    plt.tight_layout(pad=1.2)
    return fig


def _init_state():
    """Inisialisasi state wizard (mulai di langkah 4 Upload seperti tampilan referensi)."""
    defaults = {
        "wizard_step": 4,
        "mode": MODES[0],
        "min_radius": 12,
        "uploaded_bytes": None,
        "uploaded_name": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _render_nav_buttons(back_label="Back", next_label="Next", show_back=True, next_action=None):
    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    c_back, c_next = st.columns(2, gap="medium")
    clicked_back = False
    clicked_next = False
    with c_back:
        if show_back:
            clicked_back = st.button(back_label, key="btn_back", use_container_width=True)
    with c_next:
        clicked_next = st.button(next_label, key="btn_next", use_container_width=True)

    if clicked_back:
        st.session_state["wizard_step"] = max(1, st.session_state["wizard_step"] - 1)
        st.rerun()
    if clicked_next:
        if next_action is not None:
            next_action()
        else:
            st.session_state["wizard_step"] = min(5, st.session_state["wizard_step"] + 1)
            st.rerun()


def _render_step_welcome(sumber):
    _render_card_header(
        "Selamat Datang di TomatoVision",
        "Klasifikasi tingkat kematangan buah tomat otomatis menggunakan ekstraksi warna HSV dan SVM.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="tv-soft-card">'
            '<div class="tv-soft-title">1. Preprocessing</div>'
            '<div class="tv-soft-desc">Normalisasi citra 500×500 atau isolasi tiap kandidat buah via Distance Transform.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="tv-soft-card">'
            '<div class="tv-soft-title">2. 43 Fitur HSV</div>'
            '<div class="tv-soft-desc">Statistik circular Hue/S/V, 34 bin histogram, dan rasio warna Merah, Kuning, Hijau.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="tv-soft-card">'
            '<div class="tv-soft-title">3. Model SVM RBF</div>'
            f'<div class="tv-soft-desc">Mesin siap ({html.escape(str(sumber))}) untuk kelas Matang, Setengah Matang, &amp; Mentah.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    eval_imgs = [
        ("hasil/confusion_matrix.png", "Confusion Matrix Holdout Test"),
        ("hasil/akurasi_per_model.png", "Perbandingan Cross-Validation SVM"),
    ]
    existing_eval = [(p, cap) for p, cap in eval_imgs if os.path.exists(p)]
    if existing_eval:
        with st.expander("Lihat Grafik Evaluasi Model Tersimpan", expanded=False):
            cols = st.columns(len(existing_eval))
            for col, (path, cap) in zip(cols, existing_eval):
                col.image(path, caption=cap, width="stretch")

    _render_nav_buttons(show_back=False, next_label="Next")


def _render_step_mode():
    _render_card_header(
        "Pilih Mode Analisis",
        "Tentukan apakah foto berisi banyak buah sekaligus atau satu buah tunggal.",
    )
    idx_mode = MODES.index(st.session_state["mode"])
    pilihan = st.radio(
        "Mode Analisis",
        MODES,
        index=idx_mode,
        label_visibility="collapsed",
    )
    st.session_state["mode"] = pilihan

    if pilihan == MODES[0]:
        st.markdown(
            '<div class="tv-soft-card">'
            '<div class="tv-soft-title">Mode Multi-Kriteria</div>'
            '<div class="tv-soft-desc">Mendeteksi semua tomat dalam satu foto dan memberi lingkaran berwarna '
            '(Merah = Matang, Kuning = Setengah Matang, Hijau = Mentah) beserta tabel keyakinan.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="tv-soft-card">'
            '<div class="tv-soft-title">Mode 1 Buah Tunggal</div>'
            '<div class="tv-soft-desc">Mengklasifikasikan satu foto tomat fokus di tengah beserta visualisasi lengkap '
            'preprocessing, kanal HSV, 43 fitur statistik/histogram, dan probabilitas SVM.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    _render_nav_buttons(back_label="Back", next_label="Next")


def _render_step_config():
    _render_card_header(
        "Pengaturan Deteksi",
        "Sesuaikan parameter deteksi objek dan pahami legenda warna hasil klasifikasi.",
    )
    if st.session_state["mode"] == MODES[0]:
        st.session_state["min_radius"] = st.slider(
            "Radius minimum buah (px)",
            min_value=8,
            max_value=35,
            value=int(st.session_state["min_radius"]),
            step=1,
        )
    else:
        st.info("Mode 1 Buah Tunggal menggunakan center-crop otomatis ke ukuran 500×500 px (tanpa parameter radius).")

    cols = st.columns(3)
    for col, idx in zip(cols, (0, 1, 2)):
        t = CLASS_THEME[idx]
        col.markdown(
            f'<div class="tv-soft-card" style="background:{t["soft_bg"]};border-color:{t["border"]};">'
            f'<div class="tv-soft-title" style="color:{t["accent"]};">● {t["nama"]}</div>'
            f'<div class="tv-soft-desc">{t["marker"]}<br>{t["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    _render_nav_buttons(back_label="Back", next_label="Next")


def _render_step_upload():
    _render_card_header(
        "Upload Your Photo",
        f"Unggah citra tomat (JPG, PNG, BMP) · Mode aktif: {st.session_state['mode']}",
    )
    uploaded_file = st.file_uploader(
        "Upload citra tomat (JPG/PNG)",
        type=["jpg", "jpeg", "png", "bmp"],
    )
    if uploaded_file is not None:
        st.session_state["uploaded_bytes"] = uploaded_file.getvalue()
        st.session_state["uploaded_name"] = uploaded_file.name

    if st.session_state["uploaded_bytes"] is not None:
        kb = len(st.session_state["uploaded_bytes"]) / 1024.0
        st.markdown(
            f'<div class="tv-file-chip">'
            f'<span><strong>Siap dianalisis:</strong> {html.escape(st.session_state["uploaded_name"])}</span>'
            f'<span>{kb:.1f} KB</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    def _go_summary():
        if st.session_state["uploaded_bytes"] is None:
            st.warning("Silakan pilih atau seret foto tomat terlebih dahulu sebelum menekan Next.")
            return
        st.session_state["wizard_step"] = 5
        st.rerun()

    _render_nav_buttons(back_label="Back", next_label="Next", next_action=_go_summary)


def _render_step_summary(model):
    img_bytes = st.session_state.get("uploaded_bytes")
    file_name = st.session_state.get("uploaded_name") or "tomat.jpg"

    if not img_bytes:
        _render_card_header("Ringkasan Analisis", "Belum ada citra yang diunggah.")
        st.warning("Silakan kembali ke langkah Upload untuk memilih foto tomat.")
        _render_nav_buttons(back_label="Back", next_label="Ke Upload", next_action=lambda: (
            st.session_state.__setitem__("wizard_step", 4), st.rerun()
        ))
        return

    suffix = os.path.splitext(file_name)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(img_bytes)
        tmp_path = tmp.name

    try:
        img_asli_bgr = cv2.imread(tmp_path)
        if img_asli_bgr is None:
            st.error("Gagal membaca file citra.")
            return

        h_asli, w_asli = img_asli_bgr.shape[:2]
        img_asli_rgb = cv2.cvtColor(img_asli_bgr, cv2.COLOR_BGR2RGB)
        mode = st.session_state["mode"]

        if mode == MODES[0]:
            min_radius = int(st.session_state["min_radius"])
            img_hasil_bgr, deteksi, ringkasan, detail_step = deteksi_dan_klasifikasi_multi(
                img_asli_bgr, model, min_radius=min_radius
            )
            img_hasil_rgb = cv2.cvtColor(img_hasil_bgr, cv2.COLOR_BGR2RGB)
            total_buah = len(deteksi)

            _render_card_header(
                "Ringkasan Deteksi Multi-Kriteria",
                f"Berkas: {file_name} ({w_asli}×{h_asli} px) · Total terdeteksi: {total_buah} buah",
            )

            k0, k1, k2, k3 = st.columns(4)
            k0.markdown(_render_kpi_card("Total Terdeteksi", f"{total_buah} buah", f"Min radius {min_radius} px", "#111827"), unsafe_allow_html=True)
            for col_k, idx in zip((k1, k2, k3), (0, 1, 2)):
                t = CLASS_THEME[idx]
                jml = ringkasan[idx]
                pct = (jml / total_buah * 100.0) if total_buah > 0 else 0.0
                col_k.markdown(_render_kpi_card(t["nama"], f"{jml} buah", f"{pct:.1f}% · {t['marker']}", t["accent"]), unsafe_allow_html=True)

            tab1, tab2, tab3 = st.tabs(["Hasil Deteksi", "Step 2: Segmentasi HSV", "Step 3: Detail Per Buah"])

            with tab1:
                c1, c2 = st.columns(2)
                c1.image(img_asli_rgb, caption=f"Step 1 — Citra Asli ({w_asli}×{h_asli} px)", width="stretch")
                c2.image(img_hasil_rgb, caption="Hasil Deteksi & Klasifikasi Multi-Kriteria", width="stretch")

                ok_enc, png_buf = cv2.imencode(".png", img_hasil_bgr)
                if ok_enc:
                    base_name = os.path.splitext(file_name)[0]
                    st.download_button(
                        label="Unduh Citra Hasil Deteksi (PNG)",
                        data=png_buf.tobytes(),
                        file_name=f"deteksi_{base_name}.png",
                        mime="image/png",
                    )

            with tab2:
                st.caption("Memisahkan kandidat area buah (merah, kuning/oranye, hijau cerah halus) dari latar belakang daun.")
                s1, s2, s3, s4 = st.columns(4)
                s1.image(detail_step["mask_merah"], caption="Mask Merah", width="stretch")
                s2.image(detail_step["mask_kuning"], caption="Mask Kuning/Oranye", width="stretch")
                s3.image(detail_step["mask_hijau"], caption="Mask Hijau Buah", width="stretch")
                s4.image(detail_step["mask_bersih"], caption="Mask Gabungan (Morfologi)", width="stretch")

            with tab3:
                if deteksi:
                    tabel = [
                        {
                            "No": f"#{d['id']}",
                            "Kriteria": d["kelas"],
                            "Lingkaran": {0: "Merah", 1: "Kuning", 2: "Hijau"}[d["kelas_idx"]],
                            "Keyakinan (%)": round(d["keyakinan"] * 100, 1),
                            "Posisi (x, y)": f"{d['pusat']}",
                            "Radius (px)": d["radius"],
                        }
                        for d in deteksi
                    ]
                    st.dataframe(
                        tabel,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Keyakinan (%)": st.column_config.ProgressColumn(
                                "Keyakinan SVM", format="%.1f%%", min_value=0.0, max_value=100.0
                            )
                        },
                    )
                else:
                    st.warning("Tidak ada buah yang terdeteksi. Kembali ke langkah Config untuk memperkecil 'Radius minimum buah'.")

        else:
            img_prep = preprocessing(tmp_path)
            img_prep_rgb = cv2.cvtColor(img_prep, cv2.COLOR_BGR2RGB)
            fitur, detail = ekstraksi_hsv_detail(img_prep)
            pred, proba = prediksi_svm(model, fitur)
            hasil = LABEL_NAMES[pred]
            t_pred = CLASS_THEME[pred]

            _render_card_header(
                "Ringkasan Klasifikasi Tunggal",
                f"Berkas: {file_name} ({w_asli}×{h_asli} px)",
            )

            st.markdown(
                f'<div class="tv-verdict" style="background:{t_pred["soft_bg"]};border:1px solid {t_pred["border"]};">'
                f'<div>'
                f'<div style="font-size:0.75rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:{t_pred["accent"]};">Hasil Akhir Klasifikasi</div>'
                f'<div style="font-size:1.55rem;font-weight:700;color:#111827;">{html.escape(hasil)}</div>'
                f'<div style="font-size:0.85rem;color:#4B5563;">{html.escape(t_pred["desc"])}</div>'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:1.85rem;font-weight:700;color:{t_pred["accent"]};">{proba[pred] * 100:.1f}%</div>'
                f'<div style="font-size:0.72rem;font-weight:600;color:#6B7280;">KEYAKINAN SVM</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            tab1, tab2, tab3 = st.tabs(["Probabilitas & Rasio", "Step 1 & 2: HSV", "Step 3: 43 Fitur & Histogram"])

            with tab1:
                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown("**Probabilitas Kelas SVM**")
                    for idx, nama in LABEL_NAMES.items():
                        _render_gauge(nama, proba[idx], CLASS_THEME[idx]["accent"])
                with c_right:
                    st.markdown("**Rasio Piksel Warna Dominan**")
                    rasio_colors = {"Merah": "#EF4444", "Kuning/Oranye": "#F59E0B", "Hijau": "#10B981"}
                    for nama_warna, rasio in detail["rasio_warna"].items():
                        _render_gauge(nama_warna, rasio, rasio_colors.get(nama_warna, "#10B981"))

            with tab2:
                c1, c2 = st.columns(2)
                c1.image(img_asli_rgb, caption=f"Citra Asli ({w_asli}×{h_asli} px)", width="stretch")
                c2.image(img_prep_rgb, caption="Hasil Preprocessing (500×500 px)", width="stretch")

                hsv = detail["hsv"]
                mask = detail["mask"]
                img_masked_rgb = cv2.bitwise_and(img_prep_rgb, img_prep_rgb, mask=mask)
                h_vis = (hsv[..., 0].astype(np.float32) * (255.0 / 179.0)).astype(np.uint8)
                m1, m2, m3, m4 = st.columns(4)
                m1.image(img_masked_rgb, caption="ROI Mask Elips Tengah", width="stretch")
                m2.image(h_vis, caption="Channel H (Hue)", width="stretch")
                m3.image(hsv[..., 1], caption="Channel S (Saturation)", width="stretch")
                m4.image(hsv[..., 2], caption="Channel V (Value)", width="stretch")

            with tab3:
                stat_cols = st.columns(6)
                for col, (k_stat, v_stat) in zip(stat_cols, detail["statistik"].items()):
                    col.metric(k_stat, f"{v_stat:.4f}")

                fig_hist = _plot_histogram_hsv(detail["hist_h"], detail["hist_s"], detail["hist_v"])
                st.pyplot(fig_hist)
                plt.close(fig_hist)

        def _reset_upload():
            st.session_state["uploaded_bytes"] = None
            st.session_state["uploaded_name"] = None
            st.session_state["wizard_step"] = 4
            st.rerun()

        _render_nav_buttons(back_label="Back", next_label="Upload Foto Baru", next_action=_reset_upload)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ==================== ALUR UTAMA APLIKASI ====================
_init_state()
active_step = int(st.session_state["wizard_step"])
_inject_wizard_css(960 if active_step == 5 else 720)

model, sumber = load_or_train_model()
if model is None:
    st.error("Model & dataset belum ada. Jalankan dulu:\n\n`python main.py`")
    st.stop()

_render_brand_and_stepper(active_step)

with st.container(key="wizard_card", border=True):
    if active_step == 1:
        _render_step_welcome(sumber)
    elif active_step == 2:
        _render_step_mode()
    elif active_step == 3:
        _render_step_config()
    elif active_step == 4:
        _render_step_upload()
    else:
        _render_step_summary(model)
