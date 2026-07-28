"""
MOPAD-YOLO | Per-class Metric Extractor
Jerome Maxcellino Budianto - BINUS University

Implementasi PRD_MOPAD_YOLO_Paper.md Section 3 (Exp B) & Section 4 (Ablation table):
Ekstrak Precision, Recall, F1, AP50, AP50-95 PER KELAS dari sebuah model .pt
yang sudah dievaluasi (bukan cuma rata-rata seperti di notebook lama).

Jalankan:
    python extract_metrics.py --weights <path/to/best.pt> --data <path/to/data.yaml> \
        --name <run_name> --device cpu --out <output_json>
"""

import argparse
import json
from pathlib import Path


def extract(weights: str, data: str, name: str, device: str, project: str, batch: int, imgsz: int):
    from ultralytics import YOLO

    model = YOLO(weights)
    results = model.val(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,
        project=project,
        name=name,
    )

    box = results.box
    names = results.names  # dict {class_id: class_name}

    # box.ap_class_index -> index kelas yang punya instance di val set
    # box.p, box.r, box.f1, box.ap50, box.ap -> array per kelas (urutan sama dgn ap_class_index)
    per_class = {}
    for i, cid in enumerate(box.ap_class_index):
        cid = int(cid)
        cname = names[cid]
        p = float(box.p[i])
        r = float(box.r[i])
        f1 = float(box.f1[i]) if hasattr(box, "f1") else (2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        ap50 = float(box.ap50[i])
        ap = float(box.ap[i])
        per_class[cname] = {
            "class_id": cid,
            "precision": p,
            "recall": r,
            "f1": f1,
            "ap50": ap50,
            "ap50_95": ap,
        }

    summary = {
        "weights": str(weights),
        "data": str(data),
        "run_name": name,
        "overall": {
            "precision_mean": float(box.mp),
            "recall_mean": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "per_class": per_class,
        "save_dir": str(results.save_dir),
    }

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--project", default="C:/research/yolo_format_2/runs")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    summary = extract(args.weights, args.data, args.name, args.device, args.project, args.batch, args.imgsz)

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"\nSaved -> {args.out}")
