"""Train the clean three-seed A/B/C runs for the revision study.

The final analysis uses seeds 123, 2026, and 777 with a common 31-epoch cosine
schedule. Existing completed runs are skipped. Earlier seed-42 checkpoints are
excluded because they were created under a different configured training
horizon and therefore followed a different cosine learning-rate trajectory.
All conditions use identical settings except for the training dataset. B and C
also have identical dataset cardinality and therefore identical update counts;
A has fewer updates per epoch because its dataset is smaller.
"""

from pathlib import Path


ROOT = Path("C:/research/yolo_format_2")
# Seeds 123/2026 are already complete.  The runner skips them and trains only
# seed 777, which completes a clean three-seed set with the same LR schedule.
SEEDS = (123, 2026, 777)
CONDITIONS = {
    "A": ROOT / "data/MOPAD_YOLO_A2/data.yaml",
    "B": ROOT / "data/MOPAD_YOLO_B2/data.yaml",
    "C": ROOT / "data/MOPAD_YOLO_C/data.yaml",
}

BASE_CONFIG = {
    "model": str(ROOT / "weights/yolov8m.pt"),
    "project": str(ROOT / "runs"),
    "epochs": 31,
    # Common epoch schedule; B and C are also matched in optimizer updates.
    "patience": 50,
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


def validate_inputs() -> None:
    missing = [BASE_CONFIG["model"]]
    missing.extend(str(path) for path in CONDITIONS.values())
    missing = [path for path in missing if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def main() -> None:
    import torch
    import ultralytics
    from ultralytics import YOLO

    validate_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start long CPU training.")

    print(f"ultralytics={ultralytics.__version__} torch={torch.__version__}")
    print(f"gpu={torch.cuda.get_device_name(0)}")

    for seed in SEEDS:
        for condition, data_yaml in CONDITIONS.items():
            run_name = f"mopad_yolov8m_{condition}_s{seed}_e31"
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
            cfg.update({"data": str(data_yaml), "name": run_name, "seed": seed})
            model_path = cfg.pop("model")
            print(f"\nSTART {run_name} data={data_yaml}")
            YOLO(model_path).train(**cfg)
            print(f"DONE {run_name} -> {last_weight}")


if __name__ == "__main__":
    main()
