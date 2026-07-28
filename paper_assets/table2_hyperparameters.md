# Table 2 — Training Hyperparameters (Exp A & Exp B — IDENTIK)

Diambil dari `train.ipynb` (`TRAIN_CONFIG`, Exp B) dan direplikasi persis di `train_baseline.py` (Exp A),
sesuai instruksi PRD Section 3: *"Augmentasi SAMA PERSIS dengan Exp B"*.

| Hyperparameter | Value |
|---|---|
| Model | YOLOv8m (`yolov8m.pt`, pretrained COCO) |
| Epochs | 100 |
| Patience (early stop) | 20 |
| Batch size | 8 |
| Image size | 640 |
| Optimizer | AdamW |
| lr0 / lrf | 0.001 / 0.01 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Warmup epochs | 3.0 |
| cos_lr | True |
| close_mosaic | 10 |
| box / cls / dfl loss weight | 7.5 / 0.5 / 1.5 |
| hsv_h / hsv_s / hsv_v | 0.015 / 0.5 / 0.3 |
| degrees / translate / scale / shear | 5.0 / 0.1 / 0.3 / 2.0 |
| flipud / fliplr | 0.2 / 0.5 |
| mosaic / mixup / copy_paste | 0.8 / 0.1 / 0.1 |
| Seed | 42 (deterministic=True) |
| Hardware | NVIDIA RTX 5050 Laptop GPU, 8GB VRAM |
| Software | Ultralytics 8.4.41, torch 2.11.0+cu128, CUDA 12.8 |

**Satu-satunya perbedaan Exp A vs Exp B:** komposisi dataset training (lihat Table 1) — bukan hyperparameter.
Ini penting untuk isolasi variabel: perbedaan hasil antara Exp A dan Exp B dapat diatribusikan ke pipeline
synthetic augmentation, bukan ke perbedaan setup training.
