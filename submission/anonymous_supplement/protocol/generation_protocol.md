# Diffusion-inpainting protocol

The settings below were reconstructed from the generation notebooks and the parameters embedded in every output PNG by Stable Diffusion WebUI Forge.

## Mask and region selection

- Input: 1,803 RGB training tiles at 1024 × 1024 pixels with YOLO labels.
- The label files were randomly ordered and divided into three chunks assigned to Dead, Mismanaged, and Yellowish.
- Images without a Healthy instance were skipped.
- Up to 15 Healthy boxes were selected in each retained image.
- The union of selected boxes was filled and Gaussian blurred with a 61 × 61 kernel.
- Retained images: 568 Dead, 573 Mismanaged, and 572 Yellowish.
- Only selected Healthy labels were changed to the assigned target class; all other labels were retained.

## Common generator settings

- Interface: Stable Diffusion WebUI Forge `f1.0.0v2-v1.10.1RC-latest-2504-gd55faec6`.
- Checkpoint: `juggernautXL_versionXInpaint`, hash `b1689257e6`.
- Mode: img2img inpainting with batch processing.
- Resolution: 1024 × 1024 pixels.
- Sampling: 35 steps, DPM++ 2M, Karras schedule.
- CFG scale: 8.
- Denoising strength: 0.7.
- Mask blur: 12.
- Conditional mask weight: 1.0.
- One fixed diffusion seed was used for every image assigned to the same target class.

## Dead

Seed: `2927338171`

Positive prompt:

> (top-down aerial drone photography:1.2), (dead oil palm tree:1.3), skeletal withered fronds, brittle desiccated brown leaves, dry straw brown organic texture, (rust and pale gray color palette:1.1), high contrast, (shriveled vegetation:1.2), dead center, intricate natural decay, 8k resolution, sharp focus, natural harsh sunlight, real life plantation, deep shadows

Negative prompt:

> green leaves, lush, vibrant, soft texture, blurry, smudge, out of focus, (watermark:1.3), (text:1.3), cartoon, illustration, painting, 3d render, plastic look, saturated green, grass texture

## Mismanaged

Seed: `2592490068`

Positive prompt:

> (top-down aerial drone photography:1.2), (mismanaged oil palm tree:1.3), neglected plantation, (oil palm crown overgrown with wild vines and weeds:1.2), tangled vegetation, messy agricultural environment, unmaintained ground, (wild bushes covering parts of the palm:1.2), dull green foliage, organic clutter, high contrast, 8k resolution, sharp focus, natural harsh sunlight, deep shadows, realistic plantation failure

Negative prompt:

> clean plantation, well-maintained, pruned trees, (clear ground:1.3), manicured lawn, (dead brown:1.4), scorched texture, vibrant green, healthy growth, 3d render, cartoon, illustration, plastic texture

## Yellowish

Seed: `2592490068`

Positive prompt:

> (top-down aerial drone view:1.1), (oil palm tree with yellowish palm syndrome:1.3), chlorosis on leaves, pale yellow fronds, bright yellow spots, (color palette: lime green and lemon yellow:1.2), healthy crown shape but discolored, sharp focus, 8k resolution, photorealistic, natural harsh sunlight, deep shadows, well-maintained plantation ground, agricultural monitoring

Negative prompt:

> (overgrown weeds:1.3), vines, messy ground, (dead brown:1.4), scorched, burnt texture, dark green, lush foliage, 3d render, cartoon, illustration, blurry, out of focus, watermark

## Realised label conversions

The pipeline converted 24,198 selected Healthy boxes: 8,061 to Dead, 8,035 to Mismanaged, and 8,102 to Yellowish. The source identities and selected box indices are recorded in `manifests/synthetic_selection_manifest.csv`.

The converted boxes were checked through representative visual examples, but no systematic expert review was conducted across all 24,198 conversions. A post-hoc automated audit matched predictions from the three real-only A checkpoints to each converted region at confidence 0.25 and IoU 0.5. Most matched regions were still classified as Healthy, but A had been trained on the corresponding unedited source tiles. The audit is therefore reported as a reproducible diagnostic and annotation-fidelity warning, not independent agronomic validation.
