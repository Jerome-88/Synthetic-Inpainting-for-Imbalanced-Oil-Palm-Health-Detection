"""Evaluate the real-only batch-exposure and real-oversampling controls.

Only the new checkpoints are evaluated. Existing A/B/C evaluation records are
loaded from results/metrics/multiseed_e31 and combined for one compact summary.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path("C:/research/yolo_format_2")
OUT_DIR = ROOT / "results/metrics/additional_controls"
BASELINE_RECORDS = ROOT / "results/metrics/multiseed_e31/all_runs.json"
CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]
SEEDS = (123, 2026, 777)
DATASETS = {
    "site2": ROOT / "data/MOPAD_YOLO_A2/data.yaml",
    "site1": ROOT / "data/palm_validation/data.yaml",
}
NEW_CONDITIONS = {
    "A-step": {
        "epochs": 60,
        "weights": lambda seed: ROOT
        / f"runs/mopad_yolov8m_A_stepmatched_s{seed}_e60/weights/last.pt",
    },
    "D-ROS": {
        "epochs": 31,
        "weights": lambda seed: ROOT
        / f"runs/mopad_yolov8m_D_ros_s{seed}_e31/weights/last.pt",
    },
}
ALL_CONDITIONS = ("A", "A-step", "B", "C", "D-ROS")


def evaluate_one(condition: str, seed: int, split: str, weights: Path, data: Path) -> dict:
    from ultralytics import YOLO

    safe_condition = condition.lower().replace("-", "_")
    run_name = f"eval_{safe_condition}_s{seed}_{split}"
    result = YOLO(str(weights)).val(
        data=str(data),
        imgsz=640,
        batch=8,
        device="0",
        plots=False,
        project=str(ROOT / "runs/additional_controls_eval"),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )
    box = result.box
    per_class = {}
    for i, cid_raw in enumerate(box.ap_class_index):
        cid = int(cid_raw)
        precision = float(box.p[i])
        recall = float(box.r[i])
        per_class[CLASS_NAMES[cid]] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
            "ap50": float(box.ap50[i]),
            "ap50_95": float(box.ap[i]),
        }
    mp, mr = float(box.mp), float(box.mr)
    return {
        "condition": condition,
        "seed": seed,
        "epoch_budget": NEW_CONDITIONS[condition]["epochs"],
        "split": split,
        "weights": str(weights),
        "overall": {
            "precision": mp,
            "recall": mr,
            "f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "per_class": per_class,
    }


def summary_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def aggregate(records: list[dict]) -> dict:
    output = {}
    for split in DATASETS:
        output[split] = {}
        for condition in ALL_CONDITIONS:
            rows = [
                row
                for row in records
                if row["split"] == split
                and row["condition"] == condition
                and row["seed"] in SEEDS
            ]
            if len(rows) != len(SEEDS):
                raise RuntimeError(
                    f"Expected {len(SEEDS)} records for {condition}/{split}, got {len(rows)}"
                )
            output[split][condition] = {
                metric: summary_stats([row["overall"][metric] for row in rows])
                for metric in ("precision", "recall", "f1", "map50", "map50_95")
            }
            output[split][condition]["per_class_ap50"] = {
                name: summary_stats([row["per_class"][name]["ap50"] for row in rows])
                for name in CLASS_NAMES
            }

        comparisons = (
            ("A-step", "A"),
            ("B", "A-step"),
            ("C", "A-step"),
            ("B", "D-ROS"),
            ("C", "D-ROS"),
            ("D-ROS", "A"),
        )
        output[split]["paired_differences"] = {}
        for left, right in comparisons:
            key = f"{left}-{right}"
            output[split]["paired_differences"][key] = {}
            for metric in ("f1", "map50", "map50_95"):
                diffs = []
                for seed in SEEDS:
                    left_value = next(
                        row["overall"][metric]
                        for row in records
                        if row["split"] == split
                        and row["condition"] == left
                        and row["seed"] == seed
                    )
                    right_value = next(
                        row["overall"][metric]
                        for row in records
                        if row["split"] == split
                        and row["condition"] == right
                        and row["seed"] == seed
                    )
                    diffs.append(left_value - right_value)
                output[split]["paired_differences"][key][metric] = summary_stats(diffs)
    return output


def main() -> None:
    required = [BASELINE_RECORDS, *DATASETS.values()]
    for condition in NEW_CONDITIONS.values():
        required.extend(condition["weights"](seed) for seed in SEEDS)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_records = json.loads(BASELINE_RECORDS.read_text(encoding="utf-8"))
    baseline_records = [
        row
        for row in baseline_records
        if row["condition"] in ("A", "B", "C") and row["seed"] in SEEDS
    ]
    new_records = []
    for condition, config in NEW_CONDITIONS.items():
        for seed in SEEDS:
            weights = config["weights"](seed)
            for split, data in DATASETS.items():
                safe_condition = condition.lower().replace("-", "_")
                output_file = OUT_DIR / f"{safe_condition}_s{seed}_{split}.json"
                if output_file.exists():
                    record = json.loads(output_file.read_text(encoding="utf-8"))
                    print(f"SKIP existing evaluation: {output_file.name}")
                else:
                    print(f"EVAL condition={condition} seed={seed} split={split}")
                    record = evaluate_one(condition, seed, split, weights, data)
                    output_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
                new_records.append(record)

    records = baseline_records + new_records
    aggregate_result = aggregate(records)
    (OUT_DIR / "all_runs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (OUT_DIR / "aggregate.json").write_text(
        json.dumps(aggregate_result, indent=2), encoding="utf-8"
    )

    for split in DATASETS:
        print(f"\n{split.upper()} mean +/- SD")
        for condition in ALL_CONDITIONS:
            metrics = aggregate_result[split][condition]
            print(
                f"  {condition}: F1={metrics['f1']['mean']:.6f} +/- {metrics['f1']['sd']:.6f}; "
                f"mAP50={metrics['map50']['mean']:.6f} +/- {metrics['map50']['sd']:.6f}; "
                f"mAP50-95={metrics['map50_95']['mean']:.6f} +/- {metrics['map50_95']['sd']:.6f}"
            )
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
