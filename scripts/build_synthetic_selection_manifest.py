"""Reconstruct the realized synthetic-selection manifest from final labels.

The original preprocessing notebook sampled Healthy boxes without persisting
the Python RNG state. The realized selection is recoverable exactly because
synthetic labels retain box order and coordinates while changing only the
selected class IDs. This script records that fixed realization for audit and
reproduction of the reported experiments.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("C:/research/yolo_format_2")
ORIGINAL = ROOT / "data/MOPAD_YOLO_A2/train/labels"
SYNTHETIC = ROOT / "data/MOPAD_YOLO_B2/train/labels"
CONTROL = ROOT / "data/MOPAD_YOLO_C/train/labels"
OUT_DIR = ROOT / "results/manifests"
CLASS_NAMES = {0: "Dead", 1: "Healthy", 2: "Mismanaged", 3: "Smallish", 4: "Yellowish"}


def read_label(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    rows = []
    converted_by_target: Counter = Counter()
    images_by_target: Counter = Counter()
    count_distributions: dict[str, Counter] = defaultdict(Counter)

    for synthetic_path in sorted(SYNTHETIC.glob("syn_*.txt")):
        numbered_stem = synthetic_path.stem.removeprefix("syn_")
        if "-" not in numbered_stem:
            raise RuntimeError(f"Unexpected synthetic name: {synthetic_path.name}")
        source_stem = numbered_stem.split("-", 1)[1]
        original_path = ORIGINAL / f"{source_stem}.txt"
        control_path = CONTROL / f"dup_{numbered_stem}.txt"
        if not original_path.exists() or not control_path.exists():
            raise FileNotFoundError((original_path, control_path))

        original = read_label(original_path)
        synthetic = read_label(synthetic_path)
        control = read_label(control_path)
        if original != control:
            raise RuntimeError(f"Control labels differ from source: {source_stem}")
        if len(original) != len(synthetic):
            raise RuntimeError(f"Box count changed in synthetic labels: {source_stem}")

        changed_indices = []
        target_ids = set()
        for index, (before, after) in enumerate(zip(original, synthetic)):
            if before[1:] != after[1:]:
                raise RuntimeError(f"Box coordinates changed at {source_stem}:{index}")
            if before[0] != after[0]:
                if int(before[0]) != 1:
                    raise RuntimeError(f"Non-Healthy source relabelled at {source_stem}:{index}")
                changed_indices.append(index)
                target_ids.add(int(after[0]))

        if len(target_ids) != 1 or not (1 <= len(changed_indices) <= 15):
            raise RuntimeError(
                f"Unexpected target/count for {source_stem}: targets={target_ids}, "
                f"changed={len(changed_indices)}"
            )
        target_id = next(iter(target_ids))
        if target_id not in (0, 2, 4):
            raise RuntimeError(f"Unexpected target class {target_id}: {source_stem}")
        target_name = CLASS_NAMES[target_id]
        converted_by_target[target_name] += len(changed_indices)
        images_by_target[target_name] += 1
        count_distributions[target_name][len(changed_indices)] += 1
        rows.append(
            {
                "source_image": f"{source_stem}.jpg",
                "synthetic_image": f"syn_{numbered_stem}.png",
                "control_image": f"dup_{numbered_stem}.jpg",
                "target_class_id": target_id,
                "target_class": target_name,
                "converted_box_count": len(changed_indices),
                "converted_label_indices_zero_based": ";".join(map(str, changed_indices)),
            }
        )

    if len(rows) != 1713:
        raise RuntimeError(f"Expected 1,713 synthetic samples, found {len(rows)}")
    expected = {"Dead": 8061, "Mismanaged": 8035, "Yellowish": 8102}
    if dict(converted_by_target) != expected:
        raise RuntimeError(f"Unexpected converted totals: {dict(converted_by_target)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "synthetic_selection_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "synthetic_images": len(rows),
        "converted_boxes_total": sum(converted_by_target.values()),
        "images_by_target": dict(images_by_target),
        "converted_boxes_by_target": dict(converted_by_target),
        "converted_boxes_per_image_distribution": {
            name: {str(k): v for k, v in sorted(counts.items())}
            for name, counts in count_distributions.items()
        },
        "selection_rule": "Up to 15 Healthy boxes per source image; all selected boxes use one assigned target class.",
        "reconstruction_rule": "Compare ordered original and synthetic YOLO labels; coordinates are identical and selected class IDs change from Healthy.",
    }
    json_path = OUT_DIR / "synthetic_selection_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {csv_path} ({len(rows)} rows)")
    print(f"Wrote {json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
