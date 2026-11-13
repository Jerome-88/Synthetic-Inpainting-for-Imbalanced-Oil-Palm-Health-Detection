"""Run non-training audits requested during manuscript review.

The script performs three analyses without modifying any trained checkpoint:

1. Reconstruct the effective optimizer-step counts from the Ultralytics 8.4.41
   accumulation rule used by the recorded configurations.
2. Audit the realised Site 2 train/validation split using exact hashes,
   perceptual hashes, and the crop coordinates encoded in each filename.
3. Evaluate Site 1 class-agnostic AP50 and fixed-threshold error matrices for
   the three A and three B checkpoints, and use the three A checkpoints as an
   automated semantic-fidelity audit of the converted synthetic boxes.

Outputs are written beneath results/diagnostics/reviewer_followup.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("C:/research/yolo_format_2")
OUT = ROOT / "results/diagnostics/reviewer_followup"
SITE2 = ROOT / "data/MOPAD_YOLO_A2"
SITE1 = ROOT / "data/palm_validation"
SYNTHETIC = ROOT / "data/MOPAD_YOLO_B2/train"
MANIFEST = ROOT / "results/manifests/synthetic_selection_manifest.csv"
SEEDS = (123, 2026, 777)
CLASS_NAMES = ("Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish")
FILENAME_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)$")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash64(path: Path) -> int:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(image)[:8, :8]
    values = low.ravel()
    median = float(np.median(values[1:]))
    bits = values > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def parse_tile(path: Path) -> tuple[tuple[int, int], int, int] | None:
    match = FILENAME_RE.fullmatch(path.stem)
    if not match:
        return None
    source_w, source_h, x, y = map(int, match.groups())
    return (source_w, source_h), x, y


def aligned_similarity(train_path: Path, val_path: Path) -> dict:
    train_meta = parse_tile(train_path)
    val_meta = parse_tile(val_path)
    if train_meta is None or val_meta is None or train_meta[0] != val_meta[0]:
        raise ValueError("Images are not coordinate-comparable tiles")
    _, tx, ty = train_meta
    _, vx, vy = val_meta
    train = cv2.imread(str(train_path))
    val = cv2.imread(str(val_path))
    if train is None or val is None:
        raise RuntimeError("Failed to read a tile for aligned similarity")
    height = min(train.shape[0], val.shape[0])
    width = min(train.shape[1], val.shape[1])
    left, top = max(tx, vx), max(ty, vy)
    right, bottom = min(tx + width, vx + width), min(ty + height, vy + height)
    a = train[top - ty : bottom - ty, left - tx : right - tx].astype(np.float32)
    b = val[top - vy : bottom - vy, left - vx : right - vx].astype(np.float32)
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return {
        "overlap_pixels": int(a.shape[0] * a.shape[1]),
        "mae": float(np.abs(a - b).mean()),
        "correlation": corr,
    }


def audit_site2_split() -> dict:
    train_paths = sorted((SITE2 / "train/images").glob("*"))
    val_paths = sorted((SITE2 / "val/images").glob("*"))
    if len(train_paths) != 1803 or len(val_paths) != 500:
        raise RuntimeError(f"Unexpected Site 2 split size: {len(train_paths)}/{len(val_paths)}")

    train_sha = defaultdict(list)
    train_phash: list[tuple[Path, int]] = []
    train_groups: dict[tuple[int, int], list[tuple[Path, int, int, int, int]]] = defaultdict(list)
    for path in train_paths:
        train_sha[sha256(path)].append(path)
        train_phash.append((path, phash64(path)))
        parsed = parse_tile(path)
        if parsed:
            group, x, y = parsed
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            train_groups[group].append((path, x, y, image.shape[1], image.shape[0]))

    rows = []
    exact_matches = 0
    for val_path in val_paths:
        val_digest = sha256(val_path)
        exact = train_sha.get(val_digest, [])
        exact_matches += int(bool(exact))
        val_hash = phash64(val_path)
        nearest_path, nearest_hash = min(
            train_phash, key=lambda item: (val_hash ^ item[1]).bit_count()
        )
        nearest_distance = (val_hash ^ nearest_hash).bit_count()

        best_fraction = 0.0
        best_train = None
        parsed = parse_tile(val_path)
        if parsed:
            group, vx, vy = parsed
            val_image = cv2.imread(str(val_path), cv2.IMREAD_GRAYSCALE)
            vw, vh = val_image.shape[1], val_image.shape[0]
            for train_path, tx, ty, tw, th in train_groups.get(group, []):
                overlap_w = max(0, min(tx + tw, vx + vw) - max(tx, vx))
                overlap_h = max(0, min(ty + th, vy + vh) - max(ty, vy))
                fraction = overlap_w * overlap_h / float(vw * vh)
                if fraction > best_fraction:
                    best_fraction = fraction
                    best_train = train_path

        rows.append(
            {
                "validation_image": val_path.name,
                "exact_sha256_match": bool(exact),
                "nearest_phash_train": nearest_path.name,
                "nearest_phash_hamming": nearest_distance,
                "max_coordinate_overlap_fraction": best_fraction,
                "max_overlap_train": best_train.name if best_train else "",
            }
        )

    csv_path = OUT / "site2_train_val_overlap_audit.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    strongest = sorted(rows, key=lambda row: row["max_coordinate_overlap_fraction"], reverse=True)[:20]
    similarity = []
    train_lookup = {path.name: path for path in train_paths}
    val_lookup = {path.name: path for path in val_paths}
    for row in strongest:
        stats = aligned_similarity(
            train_lookup[row["max_overlap_train"]], val_lookup[row["validation_image"]]
        )
        similarity.append({**row, **stats})

    distances = np.asarray([row["nearest_phash_hamming"] for row in rows], dtype=float)
    overlaps = np.asarray([row["max_coordinate_overlap_fraction"] for row in rows], dtype=float)
    correlations = np.asarray([row["correlation"] for row in similarity], dtype=float)
    summary = {
        "train_images": len(train_paths),
        "validation_images": len(val_paths),
        "exact_sha256_matches": exact_matches,
        "perceptual_hash": {
            "algorithm": "64-bit DCT pHash on 32x32 grayscale images",
            "validation_with_nearest_hamming_le_5": int((distances <= 5).sum()),
            "validation_with_nearest_hamming_le_10": int((distances <= 10).sum()),
            "nearest_hamming_min": int(distances.min()),
            "nearest_hamming_median": float(np.median(distances)),
            "nearest_hamming_max": int(distances.max()),
        },
        "coordinate_overlap": {
            "interpretation": "The final two filename tokens are treated as 1024x1024 crop origins within the source dimensions encoded by the first two tokens.",
            "validation_with_any_overlap": int((overlaps > 0).sum()),
            "validation_with_overlap_ge_25pct": int((overlaps >= 0.25).sum()),
            "validation_with_overlap_ge_50pct": int((overlaps >= 0.50).sum()),
            "validation_with_overlap_ge_75pct": int((overlaps >= 0.75).sum()),
            "validation_with_overlap_ge_90pct": int((overlaps >= 0.90).sum()),
            "max_overlap_fraction_median": float(np.median(overlaps)),
            "max_overlap_fraction_min": float(overlaps.min()),
            "max_overlap_fraction_max": float(overlaps.max()),
            "top20_aligned_pixel_correlation_min": float(correlations.min()),
            "top20_aligned_pixel_correlation_median": float(np.median(correlations)),
            "top20_aligned_pixel_mae_median": float(np.median([r["mae"] for r in similarity])),
        },
        "top20_overlap_similarity": similarity,
    }
    write_json(OUT / "site2_train_val_overlap_summary.json", summary)
    return summary


def simulate_optimizer_steps(num_batches: int, epochs: int, nbs: int = 64, batch: int = 8) -> int:
    """Mirror the accumulation/warm-up branch in Ultralytics 8.4.41 BaseTrainer."""
    warmup_iterations = max(round(3.0 * num_batches), 100)
    last_optimizer_step = -1
    steps = 0
    for epoch in range(epochs):
        for batch_index in range(num_batches):
            ni = batch_index + num_batches * epoch
            accumulation = max(round(nbs / batch), 1)
            if ni <= warmup_iterations:
                accumulation = max(
                    1,
                    int(
                        np.interp(
                            ni,
                            [0, warmup_iterations],
                            [1, nbs / batch],
                        ).round()
                    ),
                )
            if ni - last_optimizer_step >= accumulation:
                steps += 1
                last_optimizer_step = ni
    return steps


def optimizer_audit() -> dict:
    configurations = {
        "A": {"images": 1803, "epochs": 31},
        "A-step": {"images": 1803, "epochs": 60},
        "B/C/D-ROS": {"images": 3516, "epochs": 31},
    }
    output = {
        "ultralytics_version": "8.4.41",
        "batch": 8,
        "nbs": 64,
        "warmup_epochs": 3.0,
        "close_mosaic": 10,
        "conditions": {},
    }
    for name, values in configurations.items():
        batches = math.ceil(values["images"] / 8)
        output["conditions"][name] = {
            **values,
            "batches_per_epoch": batches,
            "total_batches": batches * values["epochs"],
            "reconstructed_optimizer_steps": simulate_optimizer_steps(batches, values["epochs"]),
            "mosaic_active_epochs": values["epochs"] - 10,
        }
    a_step = output["conditions"]["A-step"]
    larger = output["conditions"]["B/C/D-ROS"]
    output["A_step_vs_larger"] = {
        "batch_difference": a_step["total_batches"] - larger["total_batches"],
        "batch_difference_percent_of_larger": 100
        * (a_step["total_batches"] - larger["total_batches"])
        / larger["total_batches"],
        "optimizer_step_difference": a_step["reconstructed_optimizer_steps"]
        - larger["reconstructed_optimizer_steps"],
        "optimizer_step_difference_percent_of_larger": 100
        * (
            a_step["reconstructed_optimizer_steps"]
            - larger["reconstructed_optimizer_steps"]
        )
        / larger["reconstructed_optimizer_steps"],
    }
    write_json(OUT / "optimizer_step_audit.json", output)
    return output


def xywhn_to_xyxy(values: np.ndarray, width: int, height: int) -> np.ndarray:
    output = np.empty_like(values, dtype=np.float32)
    output[:, 0] = (values[:, 0] - values[:, 2] / 2) * width
    output[:, 1] = (values[:, 1] - values[:, 3] / 2) * height
    output[:, 2] = (values[:, 0] + values[:, 2] / 2) * width
    output[:, 3] = (values[:, 1] + values[:, 3] / 2) * height
    return output


def load_yolo_label(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    data = np.loadtxt(path, dtype=np.float32, ndmin=2)
    return data[:, 0].astype(np.int64), xywhn_to_xyxy(data[:, 1:5], width, height)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-9)


def greedy_matches(iou: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int, float]]:
    gt_index, pred_index = np.where(iou >= threshold)
    candidates = sorted(
        ((int(g), int(p), float(iou[g, p])) for g, p in zip(gt_index, pred_index)),
        key=lambda row: row[2],
        reverse=True,
    )
    used_gt, used_pred, matches = set(), set(), []
    for gt, pred, value in candidates:
        if gt in used_gt or pred in used_pred:
            continue
        used_gt.add(gt)
        used_pred.add(pred)
        matches.append((gt, pred, value))
    return matches


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x=x))


def one_class_ap(records: list[dict], gt_total: int, iou_threshold: float = 0.5) -> float:
    confidences, true_positive = [], []
    for record in records:
        pred_boxes = record["pred_boxes"]
        pred_conf = record["pred_conf"]
        gt_boxes = record["gt_boxes"]
        order = np.argsort(-pred_conf)
        pred_boxes = pred_boxes[order]
        pred_conf = pred_conf[order]
        used_gt = set()
        iou = box_iou(gt_boxes, pred_boxes)
        for pred_index, confidence in enumerate(pred_conf):
            confidences.append(float(confidence))
            if len(gt_boxes) == 0:
                true_positive.append(0)
                continue
            ranked_gt = np.argsort(-iou[:, pred_index])
            match = next(
                (
                    int(gt_index)
                    for gt_index in ranked_gt
                    if iou[gt_index, pred_index] >= iou_threshold and int(gt_index) not in used_gt
                ),
                None,
            )
            if match is None:
                true_positive.append(0)
            else:
                used_gt.add(match)
                true_positive.append(1)
    order = np.argsort(-np.asarray(confidences))
    tp = np.asarray(true_positive, dtype=float)[order]
    fp = 1.0 - tp
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / max(gt_total, 1)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
    return compute_ap(recall, precision)


def run_site1_diagnostics() -> dict:
    from ultralytics import YOLO

    image_paths = sorted((SITE1 / "images/val").glob("*"))
    label_dir = SITE1 / "labels/val"
    conditions = {
        "A": lambda seed: ROOT / f"runs/mopad_yolov8m_A_s{seed}_e31/weights/last.pt",
        "B": lambda seed: ROOT / f"runs/mopad_yolov8m_B_s{seed}_e31/weights/last.pt",
    }
    runs = []
    matrices: dict[str, list[np.ndarray]] = defaultdict(list)
    for condition, weight_fn in conditions.items():
        for seed in SEEDS:
            cache_path = OUT / f"site1_diagnostic_{condition}_s{seed}.json"
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                runs.append(cached)
                matrices[condition].append(np.asarray(cached["confusion_counts"], dtype=float))
                print(f"SKIP {condition} seed {seed}: diagnostic cache exists", flush=True)
                continue
            print(f"SITE1 {condition} seed {seed}: inference", flush=True)
            model = YOLO(str(weight_fn(seed)))
            predictions = model.predict(
                source=str(SITE1 / "images/val"),
                imgsz=640,
                batch=1,
                conf=0.001,
                iou=0.7,
                max_det=300,
                device=0,
                half=True,
                verbose=False,
                stream=True,
            )
            records = []
            matrix = np.zeros((6, 6), dtype=np.int64)
            gt_total = 0
            for result in predictions:
                stem = Path(result.path).stem
                height, width = result.orig_shape
                gt_cls, gt_boxes = load_yolo_label(label_dir / f"{stem}.txt", width, height)
                pred_boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                pred_conf = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
                pred_cls = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
                gt_total += len(gt_boxes)
                records.append(
                    {"gt_boxes": gt_boxes, "pred_boxes": pred_boxes, "pred_conf": pred_conf}
                )

                keep = pred_conf >= 0.25
                fixed_boxes, fixed_cls = pred_boxes[keep], pred_cls[keep]
                matches = greedy_matches(box_iou(gt_boxes, fixed_boxes), 0.5)
                matched_gt = {row[0] for row in matches}
                matched_pred = {row[1] for row in matches}
                for gt_index, pred_index, _ in matches:
                    matrix[gt_cls[gt_index], fixed_cls[pred_index]] += 1
                for gt_index in set(range(len(gt_boxes))) - matched_gt:
                    matrix[gt_cls[gt_index], 5] += 1
                for pred_index in set(range(len(fixed_boxes))) - matched_pred:
                    matrix[5, fixed_cls[pred_index]] += 1

            class_agnostic_ap50 = one_class_ap(records, gt_total, 0.5)
            row = {
                "condition": condition,
                "seed": seed,
                "images": len(image_paths),
                "ground_truth_boxes": gt_total,
                "class_agnostic_ap50": class_agnostic_ap50,
                "confusion_confidence": 0.25,
                "confusion_iou": 0.5,
                "confusion_counts": matrix.tolist(),
            }
            write_json(cache_path, row)
            runs.append(row)
            matrices[condition].append(matrix.astype(float))

    aggregate = {
        "class_names": [*CLASS_NAMES, "Background"],
        "matrix_convention": "rows are ground-truth classes; columns are predicted classes; Background column denotes false negatives and Background row false positives",
        "runs": runs,
        "conditions": {},
    }
    for condition in conditions:
        values = np.asarray(
            [row["class_agnostic_ap50"] for row in runs if row["condition"] == condition]
        )
        matrix = np.sum(matrices[condition], axis=0)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        aggregate["conditions"][condition] = {
            "class_agnostic_ap50_mean": float(values.mean()),
            "class_agnostic_ap50_sd": float(values.std(ddof=1)),
            "class_agnostic_ap50_values": values.tolist(),
            "three_seed_confusion_counts": matrix.astype(int).tolist(),
            "three_seed_row_normalized_confusion": normalized.tolist(),
            "healthy_true_as_healthy_rate": float(normalized[1, 1]),
            "healthy_false_negative_rate": float(normalized[1, 5]),
            "healthy_other_class_rate": float(normalized[1, :5].sum() - normalized[1, 1]),
        }

        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(6), [*CLASS_NAMES, "BG"], rotation=35, ha="right")
        ax.set_yticks(range(6), [*CLASS_NAMES, "BG"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        ax.set_title(f"Site 1 error matrix: Condition {condition}, three seeds")
        for row_index in range(6):
            for column_index in range(6):
                value = normalized[row_index, column_index]
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value > 0.55 else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(OUT / f"site1_confusion_{condition}.png", dpi=220)
        plt.close(fig)

    write_json(OUT / "site1_crossdomain_diagnostics.json", aggregate)
    return aggregate


def run_synthetic_fidelity_audit() -> dict:
    from ultralytics import YOLO

    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        manifest = list(csv.DictReader(handle))
    image_paths = [SYNTHETIC / "images" / row["synthetic_image"] for row in manifest]
    manifest_by_stem = {Path(row["synthetic_image"]).stem: row for row in manifest}
    runs = []
    for seed in SEEDS:
        cache_path = OUT / f"synthetic_fidelity_A_s{seed}.json"
        if cache_path.exists():
            runs.append(json.loads(cache_path.read_text(encoding="utf-8")))
            print(f"SKIP synthetic audit seed {seed}: cache exists", flush=True)
            continue
        weights = ROOT / f"runs/mopad_yolov8m_A_s{seed}_e31/weights/last.pt"
        print(f"SYNTHETIC FIDELITY A seed {seed}: inference", flush=True)
        model = YOLO(str(weights))
        predictions = model.predict(
            source=str(SYNTHETIC / "images/syn_*.png"),
            imgsz=640,
            batch=1,
            conf=0.001,
            iou=0.7,
            max_det=300,
            device=0,
            half=True,
            verbose=False,
            stream=True,
        )
        counts = {
            name: {"total": 0, "target": 0, "healthy": 0, "other": 0, "not_detected": 0}
            for name in ("Dead", "Mismanaged", "Yellowish")
        }
        for result in predictions:
            stem = Path(result.path).stem
            row = manifest_by_stem[stem]
            target_class = int(row["target_class_id"])
            target_name = row["target_class"]
            converted_indices = [
                int(value) for value in row["converted_label_indices_zero_based"].split(";")
            ]
            height, width = result.orig_shape
            label_path = SYNTHETIC / "labels" / f"{stem}.txt"
            _, all_gt_boxes = load_yolo_label(label_path, width, height)
            gt_boxes = all_gt_boxes[converted_indices]
            pred_conf = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            keep = pred_conf >= 0.25
            pred_boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)[keep]
            pred_cls = result.boxes.cls.detach().cpu().numpy().astype(np.int64)[keep]
            matches = greedy_matches(box_iou(gt_boxes, pred_boxes), 0.5)
            matched = {gt: pred for gt, pred, _ in matches}
            counts[target_name]["total"] += len(gt_boxes)
            for gt_index in range(len(gt_boxes)):
                if gt_index not in matched:
                    counts[target_name]["not_detected"] += 1
                    continue
                predicted = int(pred_cls[matched[gt_index]])
                if predicted == target_class:
                    counts[target_name]["target"] += 1
                elif predicted == 1:
                    counts[target_name]["healthy"] += 1
                else:
                    counts[target_name]["other"] += 1
        output = {
            "seed": seed,
            "model": "Condition A, Site 2 real-only",
            "confidence": 0.25,
            "matching_iou": 0.5,
            "counts": counts,
        }
        write_json(cache_path, output)
        runs.append(output)

    aggregate_counts = {
        name: {key: 0 for key in ("total", "target", "healthy", "other", "not_detected")}
        for name in ("Dead", "Mismanaged", "Yellowish")
    }
    for run in runs:
        for name, values in run["counts"].items():
            for key, value in values.items():
                aggregate_counts[name][key] += value
    summary = {"runs": runs, "aggregate_three_seed_counts": aggregate_counts, "rates": {}}
    for name, values in aggregate_counts.items():
        total = values["total"]
        summary["rates"][name] = {
            key: value / total for key, value in values.items() if key != "total"
        }
    write_json(OUT / "synthetic_fidelity_detector_audit.json", summary)
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("AUDIT optimizer accounting", flush=True)
    optimizer = optimizer_audit()
    print(json.dumps(optimizer["A_step_vs_larger"], indent=2), flush=True)
    print("AUDIT Site 2 train/validation overlap", flush=True)
    overlap_path = OUT / "site2_train_val_overlap_summary.json"
    overlap = (
        json.loads(overlap_path.read_text(encoding="utf-8"))
        if overlap_path.exists()
        else audit_site2_split()
    )
    print(json.dumps(overlap["coordinate_overlap"], indent=2), flush=True)
    print("AUDIT Site 1 cross-domain errors", flush=True)
    crossdomain = run_site1_diagnostics()
    print(json.dumps(crossdomain["conditions"], indent=2), flush=True)
    print("AUDIT converted synthetic boxes", flush=True)
    fidelity = run_synthetic_fidelity_audit()
    print(json.dumps(fidelity["rates"], indent=2), flush=True)
    print(f"Saved reviewer-follow-up diagnostics to {OUT}", flush=True)


if __name__ == "__main__":
    main()
