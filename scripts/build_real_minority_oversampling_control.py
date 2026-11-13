"""Build Condition D: deterministic minority-aware real-image oversampling.

Condition D contains the 1,803 original Site 2 training images plus 1,713
duplicated real images. The added-image quota mirrors the synthetic target
assignment (568 Dead, 573 Mismanaged, 572 Yellowish), but every duplicated
image retains its original pixels and labels. Positive source images are
sampled in shuffled cycles so all available positive scenes are used before a
scene is repeated. Files are hard-linked where supported to avoid wasting disk
space; a byte copy is used as fallback.
"""

import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("C:/research/yolo_format_2")
SOURCE = ROOT / "data/MOPAD_YOLO_A2"
DEST = ROOT / "data/MOPAD_YOLO_D_ROS"
MANIFEST_DIR = ROOT / "results/manifests"
CLASS_NAMES = {0: "Dead", 1: "Healthy", 2: "Mismanaged", 3: "Smallish", 4: "Yellowish"}
QUOTAS = {0: 568, 2: 573, 4: 572}
SELECTION_SEED = 42


def link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def label_counts(path: Path) -> Counter:
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1
    return counts


def cyclic_sample(items: list[str], count: int, rng: random.Random) -> list[tuple[str, int]]:
    selected = []
    cycle = 0
    while len(selected) < count:
        pool = list(items)
        rng.shuffle(pool)
        take = min(len(pool), count - len(selected))
        selected.extend((stem, cycle) for stem in pool[:take])
        cycle += 1
    return selected


def main() -> None:
    if DEST.exists():
        raise RuntimeError(f"Destination already exists; inspect before rebuilding: {DEST}")

    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (DEST / split / kind).mkdir(parents=True, exist_ok=False)

    methods = Counter()
    source_image_by_stem = {
        path.stem: path for path in (SOURCE / "train/images").iterdir() if path.is_file()
    }
    source_label_by_stem = {
        path.stem: path for path in (SOURCE / "train/labels").glob("*.txt")
    }
    if set(source_image_by_stem) != set(source_label_by_stem):
        raise RuntimeError("Source train image/label stems differ")

    # Add the complete original train and validation partitions.
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            for source_path in sorted((SOURCE / split / kind).iterdir()):
                if source_path.is_file():
                    methods[link_or_copy(source_path, DEST / split / kind / source_path.name)] += 1

    per_image_counts = {
        stem: label_counts(label_path) for stem, label_path in source_label_by_stem.items()
    }
    positives = {
        class_id: sorted(stem for stem, counts in per_image_counts.items() if counts[class_id] > 0)
        for class_id in QUOTAS
    }

    manifest = []
    duplicate_number = 0
    source_repeat_counts = Counter()
    for class_id, quota in QUOTAS.items():
        rng = random.Random(SELECTION_SEED + class_id)
        chosen = cyclic_sample(positives[class_id], quota, rng)
        target_name = CLASS_NAMES[class_id]
        for local_index, (stem, cycle) in enumerate(chosen):
            image_source = source_image_by_stem[stem]
            label_source = source_label_by_stem[stem]
            prefix = f"ros_{target_name.lower()}_{local_index:04d}"
            image_name = f"{prefix}-{image_source.name}"
            label_name = f"{prefix}-{stem}.txt"
            methods[link_or_copy(image_source, DEST / "train/images" / image_name)] += 1
            methods[link_or_copy(label_source, DEST / "train/labels" / label_name)] += 1
            source_repeat_counts[stem] += 1
            counts = per_image_counts[stem]
            manifest.append(
                {
                    "duplicate_id": duplicate_number,
                    "sampling_target_class_id": class_id,
                    "sampling_target_class": target_name,
                    "source_image": image_source.name,
                    "duplicate_image": image_name,
                    "selection_cycle": cycle,
                    **{f"boxes_{CLASS_NAMES[i].lower()}": counts[i] for i in range(5)},
                }
            )
            duplicate_number += 1

    data_yaml = """path: C:\\research\\yolo_format_2\\data\\MOPAD_YOLO_D_ROS
train: train/images
val: val/images
nc: 5
names:
- Dead
- Healthy
- Mismanaged
- Smallish
- Yellowish
"""
    (DEST / "data.yaml").write_text(data_yaml, encoding="utf-8")

    train_images = list((DEST / "train/images").iterdir())
    train_labels = list((DEST / "train/labels").glob("*.txt"))
    val_images = list((DEST / "val/images").iterdir())
    if len(train_images) != 3516 or len(train_labels) != 3516 or len(val_images) != 500:
        raise RuntimeError(
            f"Unexpected dataset sizes: train images={len(train_images)}, "
            f"train labels={len(train_labels)}, val images={len(val_images)}"
        )

    total_counts = Counter()
    added_counts = Counter()
    for path in train_labels:
        total_counts.update(label_counts(path))
        if path.name.startswith("ros_"):
            added_counts.update(label_counts(path))

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_DIR / "real_minority_oversampling_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    summary = {
        "selection_seed": SELECTION_SEED,
        "original_images": 1803,
        "added_real_duplicates": len(manifest),
        "total_train_images": len(train_images),
        "validation_images": len(val_images),
        "sampling_quotas": {CLASS_NAMES[k]: v for k, v in QUOTAS.items()},
        "positive_source_images": {CLASS_NAMES[k]: len(v) for k, v in positives.items()},
        "unique_duplicated_sources": len(source_repeat_counts),
        "maximum_repeats_of_one_source": max(source_repeat_counts.values()),
        "added_box_counts": {CLASS_NAMES[i]: added_counts[i] for i in range(5)},
        "total_train_box_counts": {CLASS_NAMES[i]: total_counts[i] for i in range(5)},
        "file_materialization": dict(methods),
    }
    summary_path = MANIFEST_DIR / "real_minority_oversampling_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Built {DEST}")
    print(f"Wrote {manifest_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
