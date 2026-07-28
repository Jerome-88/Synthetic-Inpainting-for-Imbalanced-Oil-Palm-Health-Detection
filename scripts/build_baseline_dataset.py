"""
MOPAD-YOLO | Exp A Baseline Dataset Builder
Jerome Maxcellino Budianto - BINUS University

Membangun dataset baseline (Exp A) SESUAI PRD_MOPAD_YOLO_Paper.md Section 3:
  - HANYA data original (1803 gambar), TANPA 1713 gambar sintetis.
  - Split 85/15 random shuffle, seed=42 (konsisten dengan seed di mopad_pipeline.ipynb).
  - Output: MOPAD_YOLO_baseline/{train,val}/{images,labels} + data.yaml

Tujuan: titik pembanding (baseline) untuk mengukur kontribusi nyata dari
pipeline synthetic inpainting (Exp B).
"""

import random
import shutil
from pathlib import Path

import yaml

CONFIG = {
    "original_dataset": Path("C:/research/yolo_format_2/data/train"),
    "output_dir": Path("C:/research/yolo_format_2/data/MOPAD_YOLO_baseline"),
    "val_split": 0.15,
    "random_seed": 42,
    "class_names": ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"],
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def read_label(label_path: Path) -> list:
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                boxes.append([int(parts[0])] + list(map(float, parts[1:])))
    return boxes


def scan_original(cfg: dict) -> list:
    """Kumpulkan semua pasangan (img, label) dari dataset original saja."""
    img_dir = cfg["original_dataset"] / "images"
    lbl_dir = cfg["original_dataset"] / "labels"

    if not img_dir.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {img_dir}")

    items = []
    skipped = 0
    class_counts = {}

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            skipped += 1
            continue
        boxes = read_label(lbl_path)
        if not boxes:
            skipped += 1
            continue
        for b in boxes:
            class_counts[b[0]] = class_counts.get(b[0], 0) + 1
        items.append((img_path, lbl_path))

    print(f"Original dataset (baseline, TANPA sintetis): {len(items)} gambar valid"
          + (f", {skipped} dilewati (label kosong/tidak ada)" if skipped else ""))
    print("Distribusi box per kelas (SELURUH original, sebelum split):")
    names = cfg["class_names"]
    for cid in sorted(class_counts.keys()):
        name = names[cid] if cid < len(names) else f"cls{cid}"
        print(f"     Class {cid} ({name:12s}): {class_counts[cid]:6d} boxes")

    return items


def split_dataset(items: list, cfg: dict, rng: random.Random) -> dict:
    items = list(items)
    rng.shuffle(items)

    n = len(items)
    n_val = int(n * cfg["val_split"])

    splits = {
        "val": items[:n_val],
        "train": items[n_val:],
    }

    print(f"\nTotal: {n} gambar (original only)")
    for s, its in splits.items():
        print(f"     {s:5s} : {len(its)} gambar")

    return splits


def build_yolo_structure(splits: dict, cfg: dict):
    out_dir = cfg["output_dir"]

    for split in ["train", "val"]:
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    for split_name, items in splits.items():
        img_out = out_dir / split_name / "images"
        lbl_out = out_dir / split_name / "labels"

        for img_path, lbl_path in items:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / (img_path.stem + ".txt"))

    print(f"\nDataset baseline tersimpan di: {out_dir.resolve()}")
    for split in ["train", "val"]:
        n = len(list((out_dir / split / "images").glob("*")))
        print(f"     {split:5s}/images: {n} files")


def generate_yaml(cfg: dict) -> Path:
    out_dir = cfg["output_dir"].resolve()
    data = {
        "path": str(out_dir),
        "train": "train/images",
        "val": "val/images",
        "nc": len(cfg["class_names"]),
        "names": cfg["class_names"],
    }
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"\ndata.yaml:")
    print("  " + "-" * 38)
    with open(yaml_path) as f:
        print("  " + f.read().replace("\n", "\n  "))
    return yaml_path


def print_split_distribution(splits: dict, cfg: dict):
    names = cfg["class_names"]
    print("\nDistribusi box per kelas PER SPLIT (setelah split):")
    for split_name, items in splits.items():
        class_counts = {}
        for _, lbl_path in items:
            for b in read_label(lbl_path):
                class_counts[b[0]] = class_counts.get(b[0], 0) + 1
        print(f"  [{split_name}]")
        for cid in sorted(class_counts.keys()):
            name = names[cid] if cid < len(names) else f"cls{cid}"
            print(f"     Class {cid} ({name:12s}): {class_counts[cid]:6d} boxes")


if __name__ == "__main__":
    cfg = dict(CONFIG)
    random.seed(cfg["random_seed"])
    rng = random.Random(cfg["random_seed"])

    items = scan_original(cfg)
    splits = split_dataset(items, cfg, rng)
    print_split_distribution(splits, cfg)
    build_yolo_structure(splits, cfg)
    generate_yaml(cfg)
    print("\nExp A baseline dataset siap.")
