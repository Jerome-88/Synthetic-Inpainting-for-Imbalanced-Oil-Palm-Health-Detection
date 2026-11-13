"""Quantify source-to-inpainting changes inside converted YOLO boxes.

This is a pixel-level edit verification, not a semantic-label validation.
Metrics are computed per converted box and summarized per source image so
multiple boxes from the same UAV tile are not treated as independent images.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity


ROOT = Path("C:/research/yolo_format_2")
MANIFEST = ROOT / "results/manifests/synthetic_selection_manifest.csv"
SOURCE_IMAGES = ROOT / "data/MOPAD_YOLO_A2/train/images"
SOURCE_LABELS = ROOT / "data/MOPAD_YOLO_A2/train/labels"
EDITED_IMAGES = ROOT / "data/MOPAD_YOLO_B2/train/images"
EDITED_LABELS = ROOT / "data/MOPAD_YOLO_B2/train/labels"
OUT = ROOT / "results/faculty_revision/pixel_edit_verification"

BOX_CSV = OUT / "pixel_metrics_per_converted_box.csv"
IMAGE_CSV = OUT / "pixel_metrics_per_image.csv"
SUMMARY_JSON = OUT / "pixel_edit_summary.json"
SUMMARY_MD = OUT / "pixel_edit_summary.md"

TARGET_ORDER = ("Dead", "Mismanaged", "Yellowish")
METRICS = (
    "ssim",
    "rgb_mae_percent",
    "mean_color_delta_e00",
    "changed_pixel_fraction_10",
    "mean_lab_delta_l",
    "mean_lab_delta_b",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_yolo(path: Path) -> list[list[float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append([float(value) for value in line.split()])
    return rows


def box_bounds(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    _, cx, cy, bw, bh = box[:5]
    left = max(0, int(np.floor((cx - bw / 2) * width)))
    top = max(0, int(np.floor((cy - bh / 2) * height)))
    right = min(width, int(np.ceil((cx + bw / 2) * width)))
    bottom = min(height, int(np.ceil((cy + bh / 2) * height)))
    if right <= left or bottom <= top:
        raise RuntimeError(f"Degenerate box: {box}")
    return left, top, right, bottom


def mean_lab(rgb: np.ndarray) -> np.ndarray:
    mean_rgb = rgb.reshape(-1, 3).mean(axis=0, dtype=np.float64) / 255.0
    return rgb2lab(mean_rgb.reshape(1, 1, 3))[0, 0]


def box_metrics(source: np.ndarray, edited: np.ndarray) -> dict[str, float]:
    if source.shape != edited.shape:
        raise RuntimeError(f"Crop-shape mismatch: {source.shape} vs {edited.shape}")
    height, width = source.shape[:2]
    if min(height, width) < 3:
        raise RuntimeError(f"Crop too small for SSIM: {width}x{height}")

    source_gray = np.dot(source[..., :3], [0.2126, 0.7152, 0.0722])
    edited_gray = np.dot(edited[..., :3], [0.2126, 0.7152, 0.0722])
    win_size = min(7, height, width)
    if win_size % 2 == 0:
        win_size -= 1
    ssim = structural_similarity(
        source_gray,
        edited_gray,
        data_range=255.0,
        win_size=win_size,
    )

    difference = np.abs(edited.astype(np.float32) - source.astype(np.float32))
    rgb_mae_percent = float(difference.mean() / 255.0 * 100.0)
    changed_fraction = float(np.mean(np.max(difference, axis=2) >= 10.0))

    source_lab = mean_lab(source)
    edited_lab = mean_lab(edited)
    delta_e = float(
        deltaE_ciede2000(source_lab.reshape(1, 1, 3), edited_lab.reshape(1, 1, 3))[0, 0]
    )
    return {
        "ssim": float(ssim),
        "rgb_mae_percent": rgb_mae_percent,
        "mean_color_delta_e00": delta_e,
        "changed_pixel_fraction_10": changed_fraction,
        "mean_lab_delta_l": float(edited_lab[0] - source_lab[0]),
        "mean_lab_delta_b": float(edited_lab[2] - source_lab[2]),
    }


def quartiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    for target in (*TARGET_ORDER, "Overall"):
        group = rows if target == "Overall" else [row for row in rows if row["target_class"] == target]
        result[target] = {
            "n_images": len(group),
            "n_boxes": int(sum(row["converted_box_count"] for row in group)),
            "metrics": {
                metric: quartiles([float(row[metric]) for row in group]) for metric in METRICS
            },
        }
    return result


def format_median_iqr(stats: dict, scale: float = 1.0) -> str:
    return (
        f"{scale * stats['median']:.3f} "
        f"({scale * stats['q1']:.3f}–{scale * stats['q3']:.3f})"
    )


def write_summary(summary: dict) -> None:
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Pixel-level source-to-inpainting verification",
        "",
        "Metrics were computed inside every converted YOLO bounding box and averaged within each synthetic image. "
        "The table reports the median (IQR) across images. SSIM ranges from -1 to 1, with 1 indicating identical "
        "structure. RGB MAE is the mean absolute channel difference as a percentage of the 0–255 range. ΔE00 is "
        "the CIEDE2000 distance between the mean crop colors. Changed-pixel fraction is the share of pixels for "
        "which at least one RGB channel changed by 10 or more intensity levels.",
        "",
        "| Intended target | Images | Boxes | SSIM | RGB MAE (%) | Mean-color ΔE00 | Changed pixels (%) | Δb* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for target in (*TARGET_ORDER, "Overall"):
        row = summary[target]
        metrics = row["metrics"]
        lines.append(
            f"| {target} | {row['n_images']:,} | {row['n_boxes']:,} | "
            f"{format_median_iqr(metrics['ssim'])} | "
            f"{format_median_iqr(metrics['rgb_mae_percent'])} | "
            f"{format_median_iqr(metrics['mean_color_delta_e00'])} | "
            f"{format_median_iqr(metrics['changed_pixel_fraction_10'], 100.0)} | "
            f"{format_median_iqr(metrics['mean_lab_delta_b'])} |"
        )
    lines.extend(
        [
            "",
            "Interpretation boundary: these metrics verify the magnitude and color direction of pixel edits. They "
            "do not establish that an edited palm is semantically correct for the intended health class and are not "
            "a substitute for expert agronomic label validation.",
        ]
    )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(MANIFEST)
    box_rows: list[dict] = []
    image_rows: list[dict] = []

    for image_number, row in enumerate(manifest, 1):
        source_path = SOURCE_IMAGES / row["source_image"]
        edited_path = EDITED_IMAGES / row["synthetic_image"]
        source = np.asarray(Image.open(source_path).convert("RGB"))
        edited = np.asarray(Image.open(edited_path).convert("RGB"))
        if source.shape != edited.shape:
            raise RuntimeError(f"Image-shape mismatch: {source_path.name}")

        source_boxes = read_yolo(SOURCE_LABELS / f"{source_path.stem}.txt")
        edited_boxes = read_yolo(EDITED_LABELS / f"{edited_path.stem}.txt")
        indices = [int(value) for value in row["converted_label_indices_zero_based"].split(";")]
        if len(indices) != int(row["converted_box_count"]):
            raise RuntimeError(f"Manifest box-count mismatch: {edited_path.name}")

        per_image = defaultdict(list)
        height, width = source.shape[:2]
        for box_index in indices:
            source_box = source_boxes[box_index]
            edited_box = edited_boxes[box_index]
            if int(source_box[0]) != 1 or int(edited_box[0]) != int(row["target_class_id"]):
                raise RuntimeError(f"Unexpected class conversion: {edited_path.name}:{box_index}")
            if any(abs(source_box[i] - edited_box[i]) > 1e-6 for i in range(1, 5)):
                raise RuntimeError(f"Changed box geometry: {edited_path.name}:{box_index}")
            left, top, right, bottom = box_bounds(edited_box, width, height)
            metrics = box_metrics(source[top:bottom, left:right], edited[top:bottom, left:right])
            output = {
                "source_image": row["source_image"],
                "synthetic_image": row["synthetic_image"],
                "target_class": row["target_class"],
                "box_index_zero_based": box_index,
                "box_width_px": right - left,
                "box_height_px": bottom - top,
                **metrics,
            }
            box_rows.append(output)
            for metric, value in metrics.items():
                per_image[metric].append(value)

        image_rows.append(
            {
                "source_image": row["source_image"],
                "synthetic_image": row["synthetic_image"],
                "target_class": row["target_class"],
                "converted_box_count": len(indices),
                **{metric: float(np.mean(per_image[metric])) for metric in METRICS},
            }
        )
        if image_number % 100 == 0 or image_number == len(manifest):
            print(f"Processed {image_number}/{len(manifest)} image pairs", flush=True)

    with BOX_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(box_rows[0]))
        writer.writeheader()
        writer.writerows(box_rows)
    with IMAGE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)

    summary = summarize(image_rows)
    write_summary(summary)
    print(f"Saved {BOX_CSV}")
    print(f"Saved {IMAGE_CSV}")
    print(f"Saved {SUMMARY_MD}")


if __name__ == "__main__":
    main()
