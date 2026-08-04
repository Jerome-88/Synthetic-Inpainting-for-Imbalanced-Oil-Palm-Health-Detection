"""Bangun dataset Exp D: 1803 gambar (volume identik dengan A2), tapi 1713 di antaranya
DIGANTI (bukan ditambah) dengan versi hasil inpainting-nya. 90 sisanya (yang gak pernah
jadi sumber batch sintetis) tetap versi asli.

Beda dengan Exp B2 (1803 asli + 1713 sintetis DITAMBAH -> total 3516) dan Exp C (1803 asli
+ 1713 duplikat asli DITAMBAH -> total 3516 juga). Exp D gak nambah volume sama sekali,
jadi bisa dibandingin epoch-to-epoch langsung ke A2 tanpa perlu normalisasi batch/waktu.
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
    print(f"  val/: {n} gambar disalin (sama dengan A2/B2/C)")


def build_replacement_map():
    """orig_stem -> (synth_image_path, synth_label_path)"""
    mapping = {}
    for folder_name in SYN_BATCHES:
        syn_img_dir = SYN_ROOT / folder_name / "synth_images"
        syn_lbl_dir = SYN_ROOT / folder_name / "synth_labels"
        for syn_path in sorted(syn_img_dir.iterdir()):
            if syn_path.suffix.lower() not in IMG_EXTS:
                continue
            stem = syn_path.stem
            orig_stem = stem.split("-", 1)[1] if "-" in stem else stem
            lbl_path = syn_lbl_dir / (orig_stem + ".txt")
            if not lbl_path.exists():
                continue
            mapping[orig_stem] = (syn_path, lbl_path)
    return mapping


def build_exp_d():
    out_dir = Path("C:/research/yolo_format_2/data/MOPAD_YOLO_D")
    print("Membangun Exp D (1803 gambar, 1713 diganti versi inpainting, 90 tetap asli)")

    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    replacement = build_replacement_map()
    print(f"  {len(replacement)} gambar punya versi inpainting")

    n_replaced = 0
    n_kept = 0
    for img_path in sorted((ORIGINAL_DIR / "images").iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        stem = img_path.stem

        if stem in replacement:
            syn_img, syn_lbl = replacement[stem]
            shutil.copy2(syn_img, img_out / (stem + syn_img.suffix))
            shutil.copy2(syn_lbl, lbl_out / (stem + ".txt"))
            n_replaced += 1
        else:
            lbl_path = ORIGINAL_DIR / "labels" / (stem + ".txt")
            if not lbl_path.exists():
                continue
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / (stem + ".txt"))
            n_kept += 1

    print(f"  train/: {n_replaced} diganti versi inpainting, {n_kept} tetap asli, total {n_replaced + n_kept}")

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
    build_exp_d()
    print("\nSelesai. Dataset Exp D siap dipakai training.")
