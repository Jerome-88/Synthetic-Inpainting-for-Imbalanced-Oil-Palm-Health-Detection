# MOPAD-YOLO Synthetic Augmentation Ablation Study

Ablation study yang menguji apakah synthetic data augmentation (diffusion inpainting)
membantu YOLOv8m mendeteksi kondisi kesehatan pohon sawit di bawah class imbalance,
mengikuti rekomendasi eksplisit yang belum pernah diuji di Thapa et al. (2025).

Ringkasan temuan dan detail metodologi ada di `docs/IMPLEMENTATION_REPORT.md` dan
`docs/BRIEFING_UNTUK_DOSEN.md`.

## Struktur folder

```
notebooks/    Notebook pipeline, urut sesuai tahapan (01-04) + notebook hasil eksperimen
scripts/      Script Python untuk build dataset, training, evaluasi, dan tooling
data/         Dataset (gitignored -- tidak masuk repo, lihat catatan di bawah)
weights/      Model weights .pt (gitignored)
runs/         Output training Ultralytics: weights per-epoch, curves, confusion matrix (gitignored)
results/      Metrik hasil evaluasi (metrics/, JSON) dan log training (logs/)
docs/         Dokumen temuan, tabel paper, related work, dan referensi (references/, gitignored)
scratch/      File percobaan yang tidak masuk pipeline (gitignored)
```

## Urutan pipeline (notebooks/)

1. `01_generate_inpainting_batches.ipynb` -- membagi source image ke tiga target class,
   memilih maksimal 15 box Healthy per gambar, lalu membuat mask dan label sintetis
   untuk diproses dengan Stable Diffusion.
2. `02_build_synthetic_dataset.ipynb` -- gabungkan data original + hasil sintetis jadi
   dataset training `data/MOPAD_YOLO/` (dipakai Exp B).
3. `03_train_expB_with_synthetic.ipynb` -- training Exp B (YOLOv8m, +sintetis).
4. `04_build_external_validation_set.ipynb` -- konversi data eksternal Site 1 (Zheng et al.)
   dari COCO ke format YOLO, jadi `data/palm_validation/` (validasi independen).

Exp A (baseline, tanpa sintetis) dan Exp A2/B2 (desain split kedua) dibangun lewat script
di `scripts/`, bukan notebook -- lihat `scripts/build_baseline_dataset.py`,
`scripts/train_baseline.py`, `scripts/build_a2b2_datasets.py`, `scripts/train_a2b2.py`.

Setelah training, `scripts/fix_mismanaged_labels.py` memperbaiki bug label pada data
eksternal (lihat `docs/IMPLEMENTATION_REPORT.md` Section 2.4), lalu `scripts/extract_metrics.py`
dan `scripts/run_epoch_sweep.py` menghasilkan JSON di `results/metrics/`.
`scripts/build_results_notebook.py` merangkum semuanya jadi `notebooks/hasil_eksperimen.ipynb`.

## Catatan soal data

Folder `data/`, `weights/`, dan `runs/` sengaja tidak masuk git (ukuran puluhan GB, dan PDF
paper rujukan di `docs/references/` punya hak cipta). Untuk reproduksi penuh dari nol,
dataset original + hasil generate sintetis + data eksternal Site 1 perlu diminta terpisah.

## Environment

Training dijalankan di conda env `mopad_gpu` (Python + Ultralytics YOLOv8 + torch/CUDA).
Beberapa script konversi (`extract_metrics.py`, dll) hanya perlu `ultralytics`; script
lain (`convert_briefing_to_docx.py`) perlu `python-docx`.

## Final three-seed controlled evaluation

The revised paper uses clean runs for seeds `123`, `2026`, and `777` under a
common 31-epoch cosine schedule. Earlier seed-42 checkpoints are excluded from
the final aggregate because they were configured for a different total
training horizon. Conditions B and C both contain 3,516 images and therefore
match image volume, repeated source scenes, and optimizer-update count; A
contains 1,803 images and consequently has fewer updates per epoch.

The synthetic preprocessing selected up to 15 Healthy boxes per source image,
not one. Across 1,713 generated images, 24,198 boxes were inpainted and
relabelled: 8,061 Dead, 8,035 Mismanaged, and 8,102 Yellowish. The exact
realized source-to-target assignment and zero-based label indices can be
reconstructed with:

```powershell
python scripts/build_synthetic_selection_manifest.py
```

Final revision artifacts:

- `scripts/train_multiseed_added.py`: clean A/B/C training runner.
- `scripts/evaluate_multiseed.py`: Site 2 and Site 1 evaluation/aggregation.
- `results/metrics/multiseed_e31/all_runs.json`: all 18 split-level records.
- `results/metrics/multiseed_e31/aggregate.json`: three-seed summary.
- `results/manifests/synthetic_selection_manifest.csv`: exact synthetic box selection.
- `results/manifests/synthetic_selection_summary.json`: audited selection totals.

`scripts/build_ieee_paper.py` belongs to the earlier single-seed draft and is
not the source of the final three-seed manuscript. The current revision is
documented by `scripts/revise_paper_multiseed.py` and
`scripts/finalize_paper_methodology.py`.
