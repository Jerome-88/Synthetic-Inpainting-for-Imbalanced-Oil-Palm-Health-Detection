"""
MOPAD-YOLO | Exp A - YOLOv8m Baseline Training (no synthetic augmentation)
Jerome Maxcellino Budianto - BINUS University

Implementasi PRD_MOPAD_YOLO_Paper.md Section 3, Exp A:
Hyperparameter DIBUAT IDENTIK dengan Exp B (notebooks/03_train_expB_with_synthetic.ipynb /
TRAIN_CONFIG) -- satu-satunya perbedaan adalah dataset (original only, tanpa 1713 gambar sintetis).

Jalankan:
    "C:/Users/LENOVO/anaconda3/envs/mopad_gpu/python.exe" scripts/train_baseline.py
"""

TRAIN_CONFIG = {
    "model": "C:/research/yolo_format_2/weights/yolov8m.pt",

    # Dataset -- BEDA dari Exp B: pakai MOPAD_YOLO_baseline (original only)
    "data": "C:/research/yolo_format_2/data/MOPAD_YOLO_baseline/data.yaml",
    "project": "C:/research/yolo_format_2/runs",
    "name": "mopad_yolov8m_baseline",

    # Training hyperparameters -- IDENTIK dengan Exp B
    "epochs": 100,
    "patience": 20,
    "batch": 8,
    "imgsz": 640,
    "workers": 4,

    # Optimizer -- IDENTIK dengan Exp B
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,

    # Augmentasi -- IDENTIK dengan Exp B (PRD eksplisit minta ini SAMA PERSIS)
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

    # Loss weights -- IDENTIK dengan Exp B
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,

    # Hardware
    "device": "0",
    "amp": True,

    # Lain-lain -- IDENTIK dengan Exp B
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


def check_dependencies():
    import torch
    import ultralytics
    print(f"ultralytics: {ultralytics.__version__}")
    print(f"torch: {torch.__version__}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            vram = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i}: {name} ({vram:.1f} GB VRAM)")
    else:
        print("CUDA tidak tersedia -- training di CPU (sangat lambat!)")


def validate_dataset(data_yaml: str) -> bool:
    from pathlib import Path
    import yaml

    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        print(f"data.yaml tidak ditemukan: {yaml_path}")
        return False

    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    base = Path(data.get("path", "."))
    ok = True
    for split in ["train", "val"]:
        split_path = base / data.get(split, "")
        if not split_path.exists():
            print(f"Folder {split} tidak ditemukan: {split_path}")
            ok = False
        else:
            n = len(list(split_path.glob("*")))
            print(f"{split:5s}: {n} gambar  ({split_path})")

    print(f"Classes ({data.get('nc', '?')}): {data.get('names', [])}")
    return ok


def train(cfg: dict):
    from ultralytics import YOLO

    print("MOPAD YOLOv8m -- Exp A Baseline Training (original data only)")
    print("=" * 60)
    print(f"Model  : {cfg['model']}")
    print(f"Dataset: {cfg['data']}")
    print(f"Epochs : {cfg['epochs']}")
    print(f"ImgSz  : {cfg['imgsz']}")
    print(f"Batch  : {cfg['batch']}")
    print(f"Device : {cfg['device']}")

    model = YOLO(cfg["model"])
    train_kwargs = {k: v for k, v in cfg.items() if k not in ("model",)}
    results = model.train(**train_kwargs)
    return model, results


if __name__ == "__main__":
    check_dependencies()
    print()
    if not validate_dataset(TRAIN_CONFIG["data"]):
        raise SystemExit("Dataset baseline belum siap, jalankan build_baseline_dataset.py dulu.")
    print()
    model, results = train(TRAIN_CONFIG)
    print("\nExp A training selesai.")
    print(f"Weights: {TRAIN_CONFIG['project']}/{TRAIN_CONFIG['name']}/weights/best.pt")
