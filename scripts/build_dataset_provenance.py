"""Create deterministic provenance records for the manuscript datasets.

The Site 2 release is stored as YOLO text labels rather than one annotation
file, so its annotation checksum is a SHA-256 digest of a canonical manifest:
one line per label file, sorted by relative path, containing the path and the
file's SHA-256.  The Site 1 source is a COCO JSON file and is hashed directly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path("C:/research/yolo_format_2")
OUT_JSON = ROOT / "results/validation/dataset_provenance.json"
OUT_MD = ROOT / "docs/dataset_provenance.md"
CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_manifest(directory: Path, pattern: str) -> dict:
    files = sorted(directory.glob(pattern), key=lambda path: path.name.lower())
    lines = [f"{path.name}\t{sha256_file(path)}" for path in files]
    canonical = "\n".join(lines) + "\n"
    return {
        "directory": str(directory.relative_to(ROOT)).replace("\\", "/"),
        "pattern": pattern,
        "file_count": len(files),
        "manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def yolo_counts(directory: Path) -> dict[str, int]:
    counts: Counter[int] = Counter()
    for path in directory.glob("*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    return {name: counts[index] for index, name in enumerate(CLASS_NAMES)}


def coco_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    category_names = {int(row["id"]): row["name"] for row in data["categories"]}
    counts = Counter(int(row["category_id"]) for row in data["annotations"])
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "image_count": len(data["images"]),
        "annotation_count": len(data["annotations"]),
        "categories": [
            {"id": category_id, "name": category_names[category_id], "instances": counts[category_id]}
            for category_id in sorted(category_names)
        ],
    }


def main() -> None:
    # Hash the exact A2 files consumed by training/evaluation.  The broader
    # source directories contain unused files, so hashing them would describe
    # the release on disk rather than the realised experimental partition.
    site2_train_labels = ROOT / "data/MOPAD_YOLO_A2/train/labels"
    site2_val_labels = ROOT / "data/MOPAD_YOLO_A2/val/labels"
    site2_train_images = ROOT / "data/MOPAD_YOLO_A2/train/images"
    site2_val_images = ROOT / "data/MOPAD_YOLO_A2/val/images"
    site1_json = ROOT / "data/coco/annotations/instances_train2017.json"

    required = [
        site2_train_labels,
        site2_val_labels,
        site2_train_images,
        site2_val_images,
        site1_json,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing provenance inputs:\n" + "\n".join(missing))

    result = {
        "method": (
            "Directory manifest hashes are SHA-256 digests of UTF-8 lines "
            "'<filename>\\t<file_sha256>\\n' sorted case-insensitively by filename."
        ),
        "site2": {
            "taxonomy": CLASS_NAMES,
            "train_label_manifest": canonical_manifest(site2_train_labels, "*.txt"),
            "validation_label_manifest": canonical_manifest(site2_val_labels, "*.txt"),
            "train_image_filename_manifest": {
                "directory": "data/MOPAD_YOLO_A2/train/images",
                "file_count": len([path for path in site2_train_images.iterdir() if path.is_file()]),
                "sha256": hashlib.sha256(
                    ("\n".join(sorted(path.name for path in site2_train_images.iterdir() if path.is_file())) + "\n").encode("utf-8")
                ).hexdigest(),
            },
            "validation_image_filename_manifest": {
                "directory": "data/MOPAD_YOLO_A2/val/images",
                "file_count": len([path for path in site2_val_images.iterdir() if path.is_file()]),
                "sha256": hashlib.sha256(
                    ("\n".join(sorted(path.name for path in site2_val_images.iterdir() if path.is_file())) + "\n").encode("utf-8")
                ).hexdigest(),
            },
            "train_box_counts": yolo_counts(site2_train_labels),
            "validation_box_counts": yolo_counts(site2_val_labels),
        },
        "site1": {
            "source_annotation": coco_summary(site1_json),
            "category_mapping": {
                "1": "Dead",
                "2": "Healthy",
                "3": "Mismanaged (source name: Grass)",
                "4": "Smallish (source name: Small)",
                "5": "Yellowish (source name: Yellow)",
            },
            "mapping_basis": (
                "The 319 category-3 instances in the Site 1 training annotation "
                "match the 319 Mismanaged training instances reported by Zheng et al.; "
                "the mapping is treated as taxonomy alignment, not independent visual relabelling."
            ),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    s2 = result["site2"]
    s1 = result["site1"]["source_annotation"]
    markdown = f"""# Dataset provenance for the anonymous submission

Generated deterministically by `scripts/build_dataset_provenance.py`.

## Site 2

- Taxonomy: {', '.join(CLASS_NAMES)}
- Training labels: {s2['train_label_manifest']['file_count']} files; manifest SHA-256 `{s2['train_label_manifest']['manifest_sha256']}`
- Validation labels: {s2['validation_label_manifest']['file_count']} files; manifest SHA-256 `{s2['validation_label_manifest']['manifest_sha256']}`
- Training image-name manifest: {s2['train_image_filename_manifest']['file_count']} files; SHA-256 `{s2['train_image_filename_manifest']['sha256']}`
- Validation image-name manifest: {s2['validation_image_filename_manifest']['file_count']} files; SHA-256 `{s2['validation_image_filename_manifest']['sha256']}`
- Training box counts: {json.dumps(s2['train_box_counts'], ensure_ascii=False)}
- Validation box counts: {json.dumps(s2['validation_box_counts'], ensure_ascii=False)}

The Site 2 image counts/split match the 1,803/500 setup discussed by Thapa et al., but this study retains the original five-class Zheng taxonomy. It is therefore not claimed as a direct reproduction of Thapa et al.'s corrected four-class annotation experiment.

## Site 1

- Source annotation: `{s1['path']}`
- Direct SHA-256: `{s1['sha256']}`
- Images: {s1['image_count']}; annotations: {s1['annotation_count']}
- Source categories: {json.dumps(s1['categories'], ensure_ascii=False)}
- Model mapping: {json.dumps(result['site1']['category_mapping'], ensure_ascii=False)}

Category 3 is named `Grass` in the source JSON and contains 319 instances. It is mapped to `Mismanaged` because this count matches the 319 Mismanaged training instances reported for Site 1 by Zheng et al. This is documented as taxonomy alignment rather than independent visual relabelling.

## Hash construction

{result['method']}
"""
    OUT_MD.write_text(markdown, encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
