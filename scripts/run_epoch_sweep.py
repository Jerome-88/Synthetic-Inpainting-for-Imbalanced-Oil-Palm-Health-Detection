"""
MOPAD-YOLO | Epoch-sweep external validation
Jerome Maxcellino Budianto - BINUS University

Evaluasi checkpoint per-epoch (10/30/50/70/90/best) dari Exp A dan Exp B (v1) ke data eksternal
Site 1, memakai label yang sudah diperbaiki (Grass -> Mismanaged, fix_mismanaged_labels.py).
Hasil disimpan ke JSON supaya bisa dipakai ulang tanpa perlu re-run evaluasi setiap kali.
"""

import json
from pathlib import Path

from ultralytics import YOLO

CHECKPOINTS = ["epoch10", "epoch30", "epoch50", "epoch70", "epoch90", "best"]
EXPERIMENTS = {
    "Exp A": "C:/research/yolo_format_2/runs/mopad_yolov8m_baseline/weights",
    "Exp B": "C:/research/yolo_format_2/runs/mopad_yolov8m/weights",
}
DATA_YAML = "C:/research/yolo_format_2/data/palm_validation/data.yaml"


def run():
    results = {}
    for exp_name, weights_dir in EXPERIMENTS.items():
        results[exp_name] = {}
        for ckpt in CHECKPOINTS:
            weights_path = Path(weights_dir) / f"{ckpt}.pt"
            model = YOLO(str(weights_path))
            r = model.val(data=DATA_YAML, imgsz=640, batch=16, device=0,
                          plots=False, verbose=False, save=False)
            epoch_label = 100 if ckpt == "best" else int(ckpt.replace("epoch", ""))
            results[exp_name][epoch_label] = {
                "map50": float(r.box.map50),
                "map50_95": float(r.box.map),
            }
            print(f"{exp_name} {ckpt}: mAP50={r.box.map50:.4f}")

    out_path = "C:/research/yolo_format_2/results/metrics/epoch_sweep_external.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    run()
