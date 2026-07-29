"""Perbaiki bug label: category_id=3 ("Grass") di data eksternal sebenarnya Mismanaged
(cocok persis dengan Table 1 Zheng et al. 2021), tapi di-skip oleh convert_coco_to_yolo
di notebooks/04_build_external_validation_set.ipynb. Regenerate ulang label palm_validation/labels/val/."""

import json
from pathlib import Path
from collections import defaultdict

# Mapping category_id COCO -> class_id model (5 kelas)
CATEGORY_TO_CLASS = {
    1: 0,  # Dead        -> Dead
    2: 1,  # Healthy     -> Healthy
    3: 2,  # "Grass"     -> Mismanaged (FIX: sebelumnya di-skip)
    4: 3,  # Small       -> Smallish
    5: 4,  # Yellow      -> Yellowish
}
CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]


def convert_coco_to_yolo_fixed(json_path: str, output_dir: str = "palm_validation"):
    json_path = Path(json_path)
    output_dir = Path(output_dir)

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    image_info = {img["id"]: img for img in data["images"]}

    ann_per_image = defaultdict(list)
    for ann in data["annotations"]:
        ann_per_image[ann["image_id"]].append(ann)

    labels_dir = output_dir / "labels" / "val"
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Bersihkan label lama dulu (biar gak ada sisa file dari mapping yang salah)
    for old_txt in labels_dir.glob("*.txt"):
        old_txt.unlink()

    class_counts = {i: 0 for i in range(5)}
    converted_count = 0

    for img_id, anns in ann_per_image.items():
        if img_id not in image_info:
            continue

        img = image_info[img_id]
        file_name = img["file_name"]
        w, h = img["width"], img["height"]

        relevant_anns = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in CATEGORY_TO_CLASS:
                continue
            class_id = CATEGORY_TO_CLASS[cat_id]

            x_min, y_min, box_w, box_h = ann["bbox"]
            x_center = (x_min + box_w / 2) / w
            y_center = (y_min + box_h / 2) / h
            norm_w = box_w / w
            norm_h = box_h / h

            relevant_anns.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
            class_counts[class_id] += 1

        if not relevant_anns:
            continue

        txt_path = labels_dir / f"{Path(file_name).stem}.txt"
        with open(txt_path, "w") as f:
            f.write("\n".join(relevant_anns) + "\n")

        converted_count += 1

    print(f"Berhasil convert {converted_count} gambar (dengan fix Grass->Mismanaged)")
    print("\nDistribusi box per kelas (setelah fix):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:12s}: {class_counts[i]:6d} boxes")


if __name__ == "__main__":
    convert_coco_to_yolo_fixed(
        json_path="data/coco/annotations/instances_train2017.json",
        output_dir="data/palm_validation",
    )
