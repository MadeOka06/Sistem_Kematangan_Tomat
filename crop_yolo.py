r"""
crop_yolo.py - memotong setiap kotak tomat dari dataset YOLO
menjadi file gambar per kelas (matang / setengah_matang / mentah).

COMMAND:
    python crop_yolo.py "..\dataset_yolo\projectimage" dataset
    python crop_yolo.py "..\dataset_yolo\projectimage" dataset test
"""

import re
import sys
from pathlib import Path
import cv2

PAD = 0.15  # tambahan ruang 15% di sekeliling kotak

# nama kelas di data.yaml -> nama folder proyek
PETA = {
    "matang": "matang",
    "ripe": "matang",
    "mentah": "mentah",
    "unripe": "mentah",
    "setengah matang": "setengah_matang",
    "setengah_matang": "setengah_matang",
    "semiripe": "setengah_matang",
    "semi-ripe": "setengah_matang",
    "semi_ripe": "setengah_matang",
}

# akhiran file augmentasi (agar tidak dobel)
AKHIRAN_AUGMENTASI = (
    "_hflip", "_vflip", "_rotate", "_brightness",
    "_hue", "_gamma", "_blur", "_noise",
    "_shadow", "_dropout", "_perspective",
    "__clahe", "__color", "__comb", "__cont", "__flip", "__satu",
)


def baca_nama_kelas(yaml_path: Path):
    """Ambil daftar nama kelas dari data.yaml (format list atau blok)."""
    teks = yaml_path.read_text(encoding="utf-8")
    m = re.search(r"names\s*:\s*\[(.*?)\]", teks, re.S)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",")]

    hasil = {}
    for baris in teks.splitlines():
        m = re.match(r"\s*(\d+)\s*:\s*(.+)", baris)
        if m:
            hasil[int(m.group(1))] = m.group(2).strip().strip("'\"")
    return [hasil[i] for i in sorted(hasil)]


def potong_kotak(gambar, cx, cy, w, h):
    """Ubah koordinat YOLO -> piksel, lalu potong bentuk persegi."""
    H, W = gambar.shape[:2]

    x1 = (cx - w / 2) * W
    x2 = (cx + w / 2) * W
    y1 = (cy - h / 2) * H
    y2 = (cy + h / 2) * H

    # dibuat persegi + padding supaya saat preprocessing.py
    # crop tengah 500x500, tomat tidak terpotong
    sisi = max(x2 - x1, y2 - y1) * (1 + 2 * PAD)
    px = (x1 + x2) / 2
    py = (y1 + y2) / 2

    x1 = int(max(0, px - sisi / 2))
    x2 = int(min(W, px + sisi / 2))
    y1 = int(max(0, py - sisi / 2))
    y2 = int(min(H, py + sisi / 2))
    return gambar[y1:y2, x1:x2]


def main():
    if len(sys.argv) < 2:
        sys.exit('Cara pakai: python crop_yolo.py "folder_yolo" [folder_tujuan] [split]')

    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("dataset")
    pilih_split = [sys.argv[3]] if len(sys.argv) > 3 else ["train", "valid", "test"]

    yaml_path = src / "data.yaml"
    if not yaml_path.exists():
        sys.exit(f"data.yaml tidak ditemukan di {src}")

    nama = baca_nama_kelas(yaml_path)
    print("Kelas di data.yaml:", nama)
    print("Split yang diproses:", pilih_split)

    jumlah = {}
    dilewati = 0

    for split in pilih_split:
        img_dir = src / split / "images"
        lab_dir = src / split / "labels"
        if not img_dir.is_dir():
            continue

        for lab in sorted(lab_dir.glob("*.txt")):
            # lewati gambar augmentasi
            if any(s in lab.stem for s in AKHIRAN_AUGMENTASI):
                dilewati += 1
                continue

            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
                calon = img_dir / (lab.stem + ext)
                if calon.exists():
                    img_path = calon
                    break
            if img_path is None:
                continue

            gambar = cv2.imread(str(img_path))
            if gambar is None:
                continue

            for i, baris in enumerate(lab.read_text(encoding="utf-8").splitlines()):
                bagian = baris.split()
                if len(bagian) < 5:
                    continue

                idx = int(float(bagian[0]))
                kelas = PETA.get(nama[idx].lower().strip())
                if kelas is None:
                    print(f"[!] kelas '{nama[idx]}' tidak dikenal, dilewati")
                    continue

                cx, cy, w, h = map(float, bagian[1:5])
                potong = potong_kotak(gambar, cx, cy, w, h)
                if potong.size == 0:
                    continue

                folder = out / kelas
                folder.mkdir(parents=True, exist_ok=True)
                nama_file = f"{split}_{img_path.stem}_{i:02d}.jpg"
                cv2.imwrite(str(folder / nama_file), potong)
                jumlah[kelas] = jumlah.get(kelas, 0) + 1

    print(f"\nFile augmentasi dilewati: {dilewati}")
    print("Selesai. Jumlah potongan:")
    for kelas in ("matang", "setengah_matang", "mentah"):
        print(f"  {kelas}: {jumlah.get(kelas, 0)}")


if __name__ == "__main__":
    main()