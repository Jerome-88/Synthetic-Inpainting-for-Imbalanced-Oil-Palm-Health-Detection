"""Bangun dataset Exp C: kontrol volume-matched untuk Exp B2, tapi tanpa konten sintetis.

Isolasi variabel: apakah kecepatan konvergensi B2 itu efek dari konten AI-generated,
atau cuma efek volume/oversampling gambar yang sudah mengandung kelas minor?
Exp C = 1803 original + 1713 duplikat dari GAMBAR ASLI sumber sintetis (bukan hasil
inpainting-nya), pakai label asli (belum dimodifikasi). Volume & gambar sumber identik
dengan Exp B2, satu-satunya beda: pixel dan label yang ditambahkan bukan hasil AI.
"""

import shutil
from pathlib import Path

import yaml

ORIGINAL_DIR = Path("C:/research/yolo_format_2/data/train")
FIXED_VAL_DIR = Path("C:/research/yolo_format_2/data/val")
SYN_ROOT = Path("C:/research/yolo_format_2/data/Output_Batches")
SYN_BATCHES = ["Batch_0_Dead", "Batch_2_Mismanaged", "Batch_4_Yellowish"]

CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def build_common_val(out_dir: Path):
    img_out = out_dir / "val" / "images"
    lbl_out = out_dir / "val" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n = 0
    for img_path in sorted((FIXED_VAL_DIR / "images").iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        lbl_path = FIXED_VAL_DIR / "labels" / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        shutil.copy2(img_path, img_out / img_path.name)
        shutil.copy2(lbl_path, lbl_out / (img_path.stem + ".txt"))
        n += 1
    print(f"  val/: {n} gambar disalin (sama dengan A2/B2)")


def build_exp_c():
    out_dir = Path("C:/research/yolo_format_2/data/MOPAD_YOLO_C")
    print("Membangun Exp C (1803 original + 1713 duplikat gambar sumber sintetis, label asli)")

    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy semua original (sama seperti A2/B2)
    n_orig = 0
    for img_path in sorted((ORIGINAL_DIR / "images").iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        lbl_path = ORIGINAL_DIR / "labels" / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        shutil.copy2(img_path, img_out / img_path.name)
        shutil.copy2(lbl_path, lbl_out / (img_path.stem + ".txt"))
        n_orig += 1
    print(f"  train/ (original): {n_orig} gambar disalin")

    # 2. Duplikat gambar sumber asli untuk tiap gambar sintetis di B2 (prefix dup_,
    # pakai stem yang sama persis dengan versi syn_ di B2 supaya volume & frekuensi
    # per-gambar sumber identik -- hanya isi pixel/label yang beda: asli, bukan hasil inpainting)
    n_dup = 0
    n_skipped = 0
    for folder_name in SYN_BATCHES:
        syn_img_dir = SYN_ROOT / folder_name / "synth_images"

        for syn_path in sorted(syn_img_dir.iterdir()):
            if syn_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = syn_path.stem
            orig_stem = stem.split("-", 1)[1] if "-" in stem else stem

            src_img = ORIGINAL_DIR / "images" / f"{orig_stem}.jpg"
            src_lbl = ORIGINAL_DIR / "labels" / f"{orig_stem}.txt"
            if not src_img.exists() or not src_lbl.exists():
                n_skipped += 1
                continue

            out_name = f"dup_{stem}"
            shutil.copy2(src_img, img_out / (out_name + src_img.suffix))
            shutil.copy2(src_lbl, lbl_out / (out_name + ".txt"))
            n_dup += 1

    print(f"  train/ (duplikat): {n_dup} gambar disalin"
          + (f" ({n_skipped} dilewati, sumber tidak ditemukan)" if n_skipped else ""))
    print(f"  train/ TOTAL: {n_orig + n_dup} gambar")

    build_common_val(out_dir)
    generate_yaml(out_dir)


def generate_yaml(out_dir: Path):
    data = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"  data.yaml -> {yaml_path}")


if __name__ == "__main__":
    build_exp_c()
    print("\nSelesai. Dataset Exp C siap dipakai training.")
