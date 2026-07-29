"""Training Exp A2 lalu Exp B2 berurutan (1 proses, GPU 8GB single device). Hyperparameter identik dengan Exp A/B v1 -- yang beda cuma komposisi data training."""

BASE_CONFIG = {
    "model": "C:/research/yolo_format_2/weights/yolov8m.pt",
    "epochs": 100,
    "patience": 20,
    "batch": 8,
    "imgsz": 640,
    "workers": 4,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.3,
    "degrees": 5.0,
    "translate": 0.1,
    "scale": 0.3,
    "shear": 2.0,
    "flipud": 0.2,
    "fliplr": 0.5,
    "mosaic": 0.8,
    "mixup": 0.1,
    "copy_paste": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "device": "0",
    "amp": True,
    "save": True,
    "save_period": 10,
    "val": True,
    "plots": True,
    "verbose": True,
    "seed": 42,
    "deterministic": True,
    "single_cls": False,
    "rect": False,
    "cos_lr": True,
    "close_mosaic": 10,
    "exist_ok": False,
}

RUNS = [
    {
        "data": "C:/research/yolo_format_2/data/MOPAD_YOLO_A2/data.yaml",
        "project": "C:/research/yolo_format_2/runs",
        "name": "mopad_yolov8m_A2",
    },
    {
        "data": "C:/research/yolo_format_2/data/MOPAD_YOLO_B2/data.yaml",
        "project": "C:/research/yolo_format_2/runs",
        "name": "mopad_yolov8m_B2",
    },
]


def train_one(cfg: dict):
    from ultralytics import YOLO

    print(f"MULAI TRAINING: {cfg['name']}")
    print(f"Dataset: {cfg['data']}")

    model = YOLO(cfg["model"])
    train_kwargs = {k: v for k, v in cfg.items() if k not in ("model",)}
    results = model.train(**train_kwargs)

    print(f"\nSELESAI: {cfg['name']}")
    print(f"Weights: {cfg['project']}/{cfg['name']}/weights/best.pt\n")
    return results


if __name__ == "__main__":
    for run_overrides in RUNS:
        cfg = dict(BASE_CONFIG)
        cfg.update(run_overrides)
        train_one(cfg)

    print("\nExp A2 & Exp B2 selesai semua.")
