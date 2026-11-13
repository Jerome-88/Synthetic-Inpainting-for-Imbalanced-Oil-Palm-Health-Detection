# Matched-Budget Multi-Seed Results (31 Epochs)

## Purpose and protocol

This robustness experiment addresses the reviewer request for independent
training runs. Conditions A, B, and C were compared at the same fixed budget
of 31 completed epochs using clean runs with seeds 123, 2026, and 777. The
earlier seed-42 checkpoint is excluded because it came from a run configured
for a different total training horizon and therefore used a different cosine
learning-rate trajectory.

All nine final-epoch checkpoints (`last.pt`) were evaluated without fine-tuning
on the same 500-image held-out Site 2 evaluation partition and the same
828-image Site 1 cross-domain partition. The Site 2 partition supplied
validation metrics during training but no gradient updates and was not used to
select the reported checkpoint. Values below are mean +/- sample standard
deviation across three seeds.

The 31-epoch schedule is common across A, B, and C, but it is not a
compute-matched comparison between A and the larger datasets: A has 1,803
images and therefore fewer optimizer updates per epoch. B and C both have
3,516 images and are matched in image volume, repeated source scenes, and
optimizer-update count; B-versus-C is the primary controlled contrast.

## Overall results

| Site | Condition | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---|---|---|---|---|---|
| Site 2 | A | 0.9880 +/- 0.0057 | 0.9945 +/- 0.0015 | 0.9913 +/- 0.0030 | 0.99379 +/- 0.00120 | 0.94103 +/- 0.00391 |
| Site 2 | B | 0.9945 +/- 0.0008 | 0.9964 +/- 0.0004 | 0.9955 +/- 0.0006 | 0.99466 +/- 0.00035 | 0.96520 +/- 0.00335 |
| Site 2 | C | 0.9972 +/- 0.0003 | 0.9965 +/- 0.0004 | 0.9968 +/- 0.0002 | 0.99496 +/- 0.000003 | 0.97431 +/- 0.00290 |
| Site 1 | A | 0.2450 +/- 0.0275 | 0.3880 +/- 0.0969 | 0.2944 +/- 0.0061 | 0.19634 +/- 0.01847 | 0.09077 +/- 0.01419 |
| Site 1 | B | 0.2407 +/- 0.0056 | 0.1960 +/- 0.0739 | 0.2104 +/- 0.0426 | 0.07981 +/- 0.03839 | 0.03504 +/- 0.01739 |
| Site 1 | C | 0.2387 +/- 0.0405 | 0.3245 +/- 0.0940 | 0.2669 +/- 0.0132 | 0.20814 +/- 0.02266 | 0.09232 +/- 0.01731 |

## Paired differences by seed

Cross-domain mAP50 is lower for B than both controls in every paired run:

| Contrast | Seed 123 | Seed 2026 | Seed 777 | Mean +/- SD |
|---|---:|---:|---:|---:|
| B - A, Site 1 mAP50 | -0.09313 | -0.15447 | -0.10200 | -0.11653 +/- 0.03315 |
| B - C, Site 1 mAP50 | -0.11384 | -0.15169 | -0.11946 | -0.12833 +/- 0.02043 |

Within Site 2, the matched-volume control remains stronger than the synthetic
condition at the stricter localization metric:

| Contrast | Mean +/- SD |
|---|---:|
| B - A, Site 2 mAP50 | +0.000864 +/- 0.000864 |
| B - C, Site 2 mAP50 | -0.000307 +/- 0.000350 |
| B - A, Site 2 mAP50:95 | +0.024174 +/- 0.003139 |
| B - C, Site 2 mAP50:95 | -0.009109 +/- 0.003238 |

With only three seeds, these results are described as a consistent direction
across independent runs, not as definitive statistical significance.

## Site 1 per-class AP50

| Class (instances) | A | B | C |
|---|---:|---:|---:|
| Dead (266) | 0.0154 +/- 0.0035 | 0.0004 +/- 0.0003 | 0.0104 +/- 0.0108 |
| Healthy (72,219) | 0.8244 +/- 0.0903 | 0.3511 +/- 0.1788 | 0.8844 +/- 0.0297 |
| Mismanaged (319) | 0.0004 +/- 0.0003 | 0.0001 +/- 0.0002 | 0.0005 +/- 0.0004 |
| Smallish (11,185) | 0.0830 +/- 0.0122 | 0.0410 +/- 0.0157 | 0.0623 +/- 0.0234 |
| Yellowish (3,005) | 0.0585 +/- 0.0060 | 0.0064 +/- 0.0059 | 0.0831 +/- 0.0785 |

## Interpretation for the revised paper

At a matched 31-epoch budget, both larger datasets converge faster than A,
but C is stronger than B on Site 2. The early advantage of B over A is
therefore not a content-specific synthetic-data benefit: matching the image
volume and source repetition with real duplicates performs better. Separate
long-budget preliminary runs near 0.995 mAP50 support the benchmark-saturation
interpretation.

On Site 1, B has lower mAP50 than both A and C for every seed. This supports a
robust association between the evaluated synthetic intervention and poorer
cross-domain generalization. It rules out training-image volume as the sole
explanation, but does not identify whether inpainting artifacts, relabeling,
or altered class composition caused the degradation.

## Reproducibility artifacts

- Training runner: `scripts/train_multiseed_added.py`
- Evaluation and aggregation: `scripts/evaluate_multiseed.py`
- Per-run metrics: `results/metrics/multiseed_e31/*_site1.json` and
  `results/metrics/multiseed_e31/*_site2.json`
- Combined clean records: `results/metrics/multiseed_e31/all_runs.json`
- Aggregate statistics: `results/metrics/multiseed_e31/aggregate.json`
