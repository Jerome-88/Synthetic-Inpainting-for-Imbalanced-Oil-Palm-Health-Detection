"""
MOPAD-YOLO | Exp A2 & Exp B2 Dataset Builder
Jerome Maxcellino Budianto - BINUS University

Membangun dataset Exp A2 & Exp B2 sesuai kesepakatan diskusi:
  - Val SAMA untuk keduanya: folder val/ (500 gambar, fixed, sudah terverifikasi
    0% overlap dengan sumber gambar sintetis manapun).
  - Exp A2 training: SEMUA 1803 gambar original (tidak di-split lagi -- val terpisah).
    Ini replikasi persis setup Thapa et al. (2025): 1803 train / 500 val.
  - Exp B2 training: 1803 original + 1713 sintetis = 3516 gambar.

Tujuan: (1) perbandingan Exp A2 vs Exp B2 yang 100% adil (val identik),
        (2) bebas dari mekanisme leakage "kembaran asli-sintetis" (val tidak
            pernah jadi sumber generate sintetis manapun -- sudah diverifikasi),
        (3) Exp A2 bisa dibandingkan langsung ke baseline F1 99.6%/mAP 99.0%
            yang dilaporkan Thapa et al.
"""

import shutil
from pathlib import Path

import yaml

ORIGINAL_DIR = Path("C:/research/yolo_format_2/data/train")          # 1803 gambar asli
FIXED_VAL_DIR = Path("C:/research/yolo_format_2/data/val")            # 500 gambar asli (fixed val)
SYN_BATCHES = {
    "Batch_0_Dead":       {"class_id": 0, "img_folder": "synth_images", "lbl_folder": "synth_labels"},
    "Batch_2_Mismanaged": {"class_id": 2, "img_folder": "synth_images", "lbl_folder": "synth_labels"},
    "Batch_4_Yellowish":  {"class_id": 4, "img_folder": "synth_images", "lbl_folder": "synth_labels"},
}
SYN_ROOT = Path("C:/research/yolo_format_2/data/Output_Batches")

CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def build_common_val(out_dir: Path):
    """Copy val/ (500 gambar fixed) ke out_dir/val/{images,labels} -- dipakai bareng A2 & B2."""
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
    print(f"  val/: {n} gambar disalin (fixed, sama untuk A2 & B2)")


def build_exp_a2():
    out_dir = Path("C:/research/yolo_format_2/data/MOPAD_YOLO_A2")
    print("=== Membangun Exp A2 (full 1803 original, val fixed 500) ===")

    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n = 0
    for img_path in sorted((ORIGINAL_DIR / "images").iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        lbl_path = ORIGINAL_DIR / "labels" / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        shutil.copy2(img_path, img_out / img_path.name)
        shutil.copy2(lbl_path, lbl_out / (img_path.stem + ".txt"))
        n += 1
    print(f"  train/: {n} gambar disalin (semua original)")

    build_common_val(out_dir)
    generate_yaml(out_dir)


def build_exp_b2():
    out_dir = Path("C:/research/yolo_format_2/data/MOPAD_YOLO_B2")
    print("\n=== Membangun Exp B2 (1803 original + 1713 sintetis, val fixed 500) ===")

    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy semua original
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

    # 2. Copy semua sintetis (prefix syn_ biar gak collide nama)
    n_syn = 0
    n_skipped = 0
    for folder_name, info in SYN_BATCHES.items():
        syn_img_dir = SYN_ROOT / folder_name / info["img_folder"]
        syn_lbl_dir = SYN_ROOT / folder_name / info["lbl_folder"]

        for img_path in sorted(syn_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = img_path.stem
            orig_stem = stem.split("-", 1)[1] if "-" in stem else stem
            lbl_path = syn_lbl_dir / (orig_stem + ".txt")
            if not lbl_path.exists():
                n_skipped += 1
                continue

            out_name = f"syn_{stem}"
            shutil.copy2(img_path, img_out / (out_name + img_path.suffix))
            shutil.copy2(lbl_path, lbl_out / (out_name + ".txt"))
            n_syn += 1

    print(f"  train/ (sintetis): {n_syn} gambar disalin"
          + (f" ({n_skipped} dilewati, label tidak ditemukan)" if n_skipped else ""))
    print(f"  train/ TOTAL: {n_orig + n_syn} gambar")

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
    build_exp_a2()
    build_exp_b2()
    print("\nSelesai. Dataset Exp A2 & Exp B2 siap dipakai training.")
