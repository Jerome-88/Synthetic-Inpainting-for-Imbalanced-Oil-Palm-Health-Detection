"""Training Exp D: 1803 gambar, 1713 diganti versi inpainting (lihat build_expD_replace.py).
Volume identik A2, jadi hasilnya bisa dibandingin epoch-to-epoch langsung tanpa normalisasi."""

TRAIN_CONFIG = {
    "model": "C:/research/yolo_format_2/weights/yolov8m.pt",
    "data": "C:/research/yolo_format_2/data/MOPAD_YOLO_D/data.yaml",
    "project": "C:/research/yolo_format_2/runs",
    "name": "mopad_yolov8m_D",
    "epochs": 40,
    "patience": 15,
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


def train(cfg: dict):
    from ultralytics import YOLO

    print("MOPAD YOLOv8m -- Exp D Replace Training")
    print(f"Dataset: {cfg['data']}")
    print(f"Epochs : {cfg['epochs']}  Patience: {cfg['patience']}")

    model = YOLO(cfg["model"])
    train_kwargs = {k: v for k, v in cfg.items() if k not in ("model",)}
    results = model.train(**train_kwargs)
    return model, results


if __name__ == "__main__":
    model, results = train(TRAIN_CONFIG)
    print("\nExp D training selesai.")
    print(f"Weights: {TRAIN_CONFIG['project']}/{TRAIN_CONFIG['name']}/weights/best.pt")
