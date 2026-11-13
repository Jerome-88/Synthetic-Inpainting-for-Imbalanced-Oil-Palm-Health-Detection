"""Evaluate the matched 31-epoch A/B/C multi-seed models and aggregate them."""

import json
from pathlib import Path

import numpy as np


ROOT = Path("C:/research/yolo_format_2")
OUT_DIR = ROOT / "results/metrics/multiseed_e31"
CLASS_NAMES = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]
DATASETS = {
    "site2": ROOT / "data/MOPAD_YOLO_A2/data.yaml",
    "site1": ROOT / "data/palm_validation/data.yaml",
}
PRIMARY_SEEDS = (123, 2026, 777)
WEIGHTS = {}
for _seed in PRIMARY_SEEDS:
    for _condition in ("A", "B", "C"):
        WEIGHTS[(_condition, _seed)] = (
            ROOT / f"runs/mopad_yolov8m_{_condition}_s{_seed}_e31/weights/last.pt"
        )


def evaluate_one(condition: str, seed: int, split: str, weights: Path, data: Path) -> dict:
    from ultralytics import YOLO

    run_name = f"eval_{condition}_s{seed}_e31_{split}"
    result = YOLO(str(weights)).val(
        data=str(data),
        imgsz=640,
        batch=8,
        device="0",
        plots=False,
        project=str(ROOT / "runs/multiseed_e31_eval"),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )
    box = result.box
    per_class = {}
    for i, cid_raw in enumerate(box.ap_class_index):
        cid = int(cid_raw)
        p = float(box.p[i])
        r = float(box.r[i])
        per_class[CLASS_NAMES[cid]] = {
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "ap50": float(box.ap50[i]),
            "ap50_95": float(box.ap[i]),
        }
    mp, mr = float(box.mp), float(box.mr)
    return {
        "condition": condition,
        "seed": seed,
        "epoch_budget": 31,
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
        for condition in ("A", "B", "C"):
            rows = [r for r in records if r["split"] == split and r["condition"] == condition]
            output[split][condition] = {
                metric: summary_stats([r["overall"][metric] for r in rows])
                for metric in ("precision", "recall", "f1", "map50", "map50_95")
            }
            output[split][condition]["per_class_ap50"] = {
                name: summary_stats([r["per_class"][name]["ap50"] for r in rows])
                for name in CLASS_NAMES
            }

        output[split]["paired_differences"] = {}
        for left, right in (("B", "A"), ("B", "C"), ("C", "A")):
            key = f"{left}-{right}"
            output[split]["paired_differences"][key] = {}
            for metric in ("f1", "map50", "map50_95"):
                diffs = []
                for seed in PRIMARY_SEEDS:
                    lv = next(r["overall"][metric] for r in records if r["split"] == split and r["condition"] == left and r["seed"] == seed)
                    rv = next(r["overall"][metric] for r in records if r["split"] == split and r["condition"] == right and r["seed"] == seed)
                    diffs.append(lv - rv)
                output[split]["paired_differences"][key][metric] = summary_stats(diffs)
    return output


def main() -> None:
    missing = [str(path) for path in [*DATASETS.values(), *WEIGHTS.values()] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for (condition, seed), weights in WEIGHTS.items():
        for split, data in DATASETS.items():
            out_file = OUT_DIR / f"{condition}_s{seed}_{split}.json"
            if out_file.exists():
                record = json.loads(out_file.read_text(encoding="utf-8"))
                print(f"SKIP existing evaluation: {out_file.name}")
            else:
                print(f"EVAL condition={condition} seed={seed} split={split}")
                record = evaluate_one(condition, seed, split, weights, data)
                out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
            records.append(record)

    aggregate_result = aggregate(records)
    (OUT_DIR / "all_runs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (OUT_DIR / "aggregate.json").write_text(json.dumps(aggregate_result, indent=2), encoding="utf-8")

    for split in DATASETS:
        print(f"\n{split.upper()} mean +/- SD")
        for condition in ("A", "B", "C"):
            m = aggregate_result[split][condition]["map50"]
            print(f"  {condition}: mAP50={m['mean']:.6f} +/- {m['sd']:.6f} values={m['values']}")
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
