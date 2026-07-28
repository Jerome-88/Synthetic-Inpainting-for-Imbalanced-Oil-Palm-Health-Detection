# Rekonstruksi Pipeline Synthetic Generation (untuk Section 4.2 Paper)

Direkonstruksi dari kode (`tesi.ipynb`, `mopad_pipeline.ipynb`) + metadata generasi yang masih ter-embed
di file PNG (`Output_Batches/*/synth_images/*.png` → PIL `.info['parameters']`). Metadata ini adalah
standar yang otomatis disisipkan Stable Diffusion WebUI/Forge ke setiap PNG yang di-generate, jadi
angka-angka di bawah adalah nilai PERSIS yang dipakai, bukan estimasi/ingatan.

## Tahap 1 — Mask & Region Selection (scripted, `tesi.ipynb`)

- Input: `train/images` + `train/labels` (1803 foto asli, tile drone 1024×1024 RGB)
- Untuk tiap foto dengan box `Healthy` (class 1): pilih acak maks 15 box
- Mask: area box diisi putih, di-Gaussian-blur (kernel 61×61) untuk soft edge
- 1803 foto dibagi 3 chunk acak (`np.array_split`), tiap chunk ditugaskan ke 1 target class
- Output per batch: `raw_images_copy/` (foto asli, tidak diubah), `masks/` (1024×1024, grayscale/mode L),
  `synth_labels/` (box terpilih di-relabel ke target class, box lain dibiarkan)
- Hasil: Batch_0_Dead (568 img), Batch_2_Mismanaged (573 img), Batch_4_Yellowish (572 img)

## Tahap 2 — Inpainting (manual, Stable Diffusion WebUI Forge)

**Setting umum (sama di ketiga batch):**

| Parameter | Nilai |
|---|---|
| Model checkpoint | `juggernautXL_versionXInpaint` (hash `b1689257e6`) |
| Mode | img2img → Inpaint, batch processing |
| Input | `raw_images_copy/` (init image) + `masks/` (inpaint mask) |
| Steps | 35 |
| Sampler / Schedule | DPM++ 2M / Karras |
| CFG scale | 8 |
| Denoising strength | 0.7 |
| Mask blur | 12 |
| Conditional mask weight | 1.0 |
| Size | 1024×1024 |
| Seed | fixed per batch (1 seed dipakai utk semua gambar dalam batch yg sama) |
| Forge version tag | `f1.0.0v2-v1.10.1RC-latest-2504-gd55faec6` |

**Prompt per kelas (verbatim dari metadata):**

### Dead (seed 2927338171)
```
Positive: (top-down aerial drone photography:1.2), (dead oil palm tree:1.3), skeletal withered fronds,
brittle desiccated brown leaves, dry straw brown organic texture, (rust and pale gray color palette:1.1),
high contrast, (shriveled vegetation:1.2), dead center, intricate natural decay, 8k resolution,
sharp focus, natural harsh sunlight, real life plantation, deep shadows

Negative: green leaves, lush, vibrant, soft texture, blurry, smudge, out of focus, (watermark:1.3),
(text:1.3), cartoon, illustration, painting, 3d render, plastic look, saturated green, grass texture
```

### Mismanaged (seed 2592490068)
```
Positive: (top-down aerial drone photography:1.2), (mismanaged oil palm tree:1.3), neglected plantation,
(oil palm crown overgrown with wild vines and weeds:1.2), tangled vegetation, messy agricultural
environment, unmaintained ground, (wild bushes covering parts of the palm:1.2), dull green foliage,
organic clutter, high contrast, 8k resolution, sharp focus, natural harsh sunlight, deep shadows,
realistic plantation failure

Negative: clean plantation, well-maintained, pruned trees, (clear ground:1.3), manicured lawn,
(dead brown:1.4), scorched texture, vibrant green, healthy growth, 3d render, cartoon, illustration,
plastic texture
```

### Yellowish (seed 2592490068)
```
Positive: (top-down aerial drone view:1.1), (oil palm tree with yellowish palm syndrome:1.3),
chlorosis on leaves, pale yellow fronds, bright yellow spots, (color palette: lime green and lemon
yellow:1.2), healthy crown shape but discolored, sharp focus, 8k resolution, photorealistic,
natural harsh sunlight, deep shadows, well-maintained plantation ground, agricultural monitoring

Negative: (overgrown weeds:1.3), vines, messy ground, (dead brown:1.4), scorched, burnt texture,
dark green, lush foliage, 3d render, cartoon, illustration, blurry, out of focus, watermark
```

Output: `synth_images/00000-<stem_asli>.png`, `00001-...`, dst — penomoran berurutan ini ciri khas
output batch img2img Forge/AUTOMATIC1111 (bukan proses custom kita).

## Tahap 3 — Merge ke Dataset Training (scripted, `mopad_pipeline.ipynb`)

`scan_synthetic()` melepas prefix angka (`00000-`) dari nama file `synth_images` untuk mencocokkan
kembali ke stem asli, lalu pasangkan ke `synth_labels/<stem>.txt`. Digabung dengan hasil `scan_original()`,
di-shuffle (`random_seed=42`), split 85/15, disalin ke `MOPAD_YOLO/{train,val}` dengan prefix `syn_`.

## Catatan untuk Diskusi/Limitation Paper

Denoising strength 0.7 (cukup tinggi — mengizinkan perubahan visual signifikan dari gambar asli) +
model checkpoint & sampler yang SAMA + prompt yang SAMA + seed yang SAMA per batch berarti seluruh
~570 gambar per kelas dihasilkan dari kombinasi (model, prompt, seed) yang identik, hanya beda konten
init image/mask. Ini kemungkinan menghasilkan "gaya visual" yang sangat konsisten/homogen antar sampel
sintetis dalam satu kelas (warna, tekstur, pencahayaan mengikuti bias model+prompt tunggal) — yang
justru mendukung hipotesis shortcut learning: classifier punya sinyal statistik yang sangat seragam
dan mudah dipelajari untuk membedakan "sintetis kelas X" dari "foto asli", terlepas dari apakah sinyal
itu relevan secara biologis dengan kondisi pohon sakit sungguhan.
