"""Train only the two additional controls requested after the main study.

A-step is the legacy run identifier for the real-only dataset trained for 60
epochs. It closely matches the processed mini-batch count of the 3,516-image
conditions trained for 31 epochs, but not their accumulated optimizer steps.
D-ROS is the 3,516-image minority-aware real-oversampling control trained for
the common 31-epoch schedule. Existing completed runs are skipped.
"""

from pathlib import Path


ROOT = Path("C:/research/yolo_format_2")
SEEDS = (123, 2026, 777)
EXPERIMENTS = (
    ("A_stepmatched", ROOT / "data/MOPAD_YOLO_A2/data.yaml", 60, "e60"),
    ("D_ros", ROOT / "data/MOPAD_YOLO_D_ROS/data.yaml", 31, "e31"),
)

BASE_CONFIG = {
    "model": str(ROOT / "weights/yolov8m.pt"),
    "project": str(ROOT / "runs"),
    "patience": 100,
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
    "save_period": -1,
    "val": True,
    "plots": True,
    "verbose": True,
    "deterministic": True,
    "single_cls": False,
    "rect": False,
    "cos_lr": True,
    "close_mosaic": 10,
    "exist_ok": False,
}


def main() -> None:
    import torch
    import ultralytics
    from ultralytics import YOLO

    required = [Path(BASE_CONFIG["model"]), *(data for _, data, _, _ in EXPERIMENTS)]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start long CPU training.")

    print(f"ultralytics={ultralytics.__version__} torch={torch.__version__}")
    print(f"gpu={torch.cuda.get_device_name(0)}")
    for experiment, data_yaml, epochs, suffix in EXPERIMENTS:
        for seed in SEEDS:
            run_name = f"mopad_yolov8m_{experiment}_s{seed}_{suffix}"
            run_dir = ROOT / "runs" / run_name
            last_weight = run_dir / "weights/last.pt"
            if last_weight.exists():
                print(f"SKIP completed run: {run_name}")
                continue
            if run_dir.exists():
                raise RuntimeError(
                    f"Incomplete run directory already exists: {run_dir}. "
                    "Inspect it before resuming or removing it."
                )
            cfg = dict(BASE_CONFIG)
            cfg.update(
                {
                    "data": str(data_yaml),
                    "name": run_name,
                    "seed": seed,
                    "epochs": epochs,
                }
            )
            model_path = cfg.pop("model")
            print(f"\nSTART {run_name} data={data_yaml} epochs={epochs}")
            YOLO(model_path).train(**cfg)
            print(f"DONE {run_name} -> {last_weight}")


if __name__ == "__main__":
    main()
