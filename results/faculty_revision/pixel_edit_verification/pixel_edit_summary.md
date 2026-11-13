# Pixel-level source-to-inpainting verification

Metrics were computed inside every converted YOLO bounding box and averaged within each synthetic image. The table reports the median (IQR) across images. SSIM ranges from -1 to 1, with 1 indicating identical structure. RGB MAE is the mean absolute channel difference as a percentage of the 0–255 range. ΔE00 is the CIEDE2000 distance between the mean crop colors. Changed-pixel fraction is the share of pixels for which at least one RGB channel changed by 10 or more intensity levels.

| Intended target | Images | Boxes | SSIM | RGB MAE (%) | Mean-color ΔE00 | Changed pixels (%) | Δb* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dead | 568 | 8,061 | 0.283 (0.232–0.312) | 7.133 (6.602–8.604) | 4.657 (3.951–5.441) | 84.854 (82.158–88.853) | -1.199 (-1.779–-0.596) |
| Mismanaged | 573 | 8,035 | 0.292 (0.243–0.320) | 6.995 (6.277–8.304) | 2.818 (2.283–3.441) | 82.722 (78.990–86.928) | -0.341 (-0.958–0.287) |
| Yellowish | 572 | 8,102 | 0.283 (0.239–0.309) | 7.320 (6.717–8.677) | 3.566 (2.908–4.436) | 83.649 (80.542–87.913) | 2.277 (1.490–3.159) |
| Overall | 1,713 | 24,198 | 0.285 (0.238–0.315) | 7.127 (6.531–8.493) | 3.662 (2.839–4.692) | 83.780 (80.549–87.850) | -0.083 (-1.095–1.685) |

Interpretation boundary: these metrics verify the magnitude and color direction of pixel edits. They do not establish that an edited palm is semantically correct for the intended health class and are not a substitute for expert agronomic label validation.
