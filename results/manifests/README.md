# Synthetic selection manifest

`synthetic_selection_manifest.csv` records the exact realized preprocessing
assignment for every one of the 1,713 generated images used by Condition B.
It was reconstructed by comparing the ordered YOLO labels of each source image
with its synthetic derivative and verified against the duplicated-source
labels used by Condition C.

Columns:

- `source_image`: original Site 2 training image.
- `synthetic_image`: generated derivative used by Condition B.
- `control_image`: duplicated real source used by Condition C.
- `target_class_id` and `target_class`: assigned synthetic target.
- `converted_box_count`: number of Healthy boxes inpainted and relabelled.
- `converted_label_indices_zero_based`: exact line indices in the source YOLO label.

The original preprocessing notebook used `random.shuffle` and `random.sample`
without persisting the Python RNG seed. This manifest is therefore the
authoritative record of the realized source assignment and box selection. It
contains 24,198 converted boxes: 8,061 Dead, 8,035 Mismanaged, and 8,102
Yellowish. Run `scripts/build_synthetic_selection_manifest.py` to validate and
reconstruct both the CSV and the JSON summary from the final dataset labels.
