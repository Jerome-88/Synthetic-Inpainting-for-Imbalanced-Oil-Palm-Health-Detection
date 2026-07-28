# PRD — MOPAD-YOLO Paper: Experiment Improvements & Writing Plan

**Author:** Jerome Maxcellino Budianto  
**Target:** Conference Paper (ICORIS / ICACSIS level)  
**Status:** Pre-submission — experiments incomplete  
**Last updated:** July 2026

---

## 1. Context & Problem Statement

Eksperimen awal MOPAD-YOLO sudah selesai dijalankan dengan hasil internal yang sangat tinggi (mAP50 = 0.994). Namun sebelum paper bisa ditulis dengan jujur dan defensible, ada satu masalah struktural yang harus diselesaikan dan satu eksperimen yang harus ditambahkan.

### 1.1 Masalah yang Sudah Diidentifikasi

**Problem 1 — Val split tidak benar-benar independen**  
Dataset digabung (original 1803 + sintetis 1713 = 3516), lalu di-shuffle random dan di-split 85/15. Masalahnya:
- Synthetic images adalah inpainting dari original images. Ada kemungkinan `original_tile_XY.jpg` masuk val, sementara `synth_tile_XY_dead.jpg` masuk train — background identik, model bisa hafal.
- Tiles bertetangga dari orthomosaic yang sama (pola nama `44000_16000_X_Y.jpg`) bisa tersebar ke train dan val, padahal kontennya overlapping di tepi.
- Akibatnya: mAP50 0.994 kemungkinan besar inflated, bukan cerminan kemampuan generalisasi nyata.

**Problem 2 — Tidak ada baseline**  
Tidak ada eksperimen YOLOv8m tanpa synthetic augmentation. Tanpa baseline ini, tidak bisa diklaim bahwa pipeline sintetis memberi kontribusi nyata. Paper hanya punya satu titik data tanpa pembanding internal.

**Problem 3 — Comparison dengan Zheng et al. tidak apple-to-apple**  
Zheng et al. (2021) menggunakan F1-score pada test region yang terpisah secara geografis. Metrik gw mAP50 pada val split yang bocor. Tidak bisa langsung diklaim "model gw mengalahkan MOPAD asli".

### 1.2 Yang Sudah Valid dan Bisa Digunakan

- Pipeline sintetis (preprocessing, masking, inpainting, penggabungan dataset) → **novelty utama, pertahankan**
- Arsitektur YOLOv8m dan semua hyperparameter → **pertahankan persis sama untuk baseline**
- Hasil Exp B (dengan synthetic aug) → **tetap dilaporkan, tapi dengan caveat yang jujur**
- Analisis distribusi kelas sebelum dan sesudah augmentasi → **material valid untuk paper**

---

## 2. Novelty Statement (Final)

> *"Kami mengusulkan pipeline synthetic data augmentation berbasis diffusion inpainting untuk mengatasi class imbalance pada deteksi kesehatan pohon kelapa sawit dari citra drone UAV, menggunakan YOLOv8m sebagai detektor. Berbeda dengan pendekatan Zheng et al. (2021) yang mengatasi imbalance melalui class-balanced loss (sisi model), kami mengatasi imbalance dari sisi data dengan menghasilkan citra sintetis untuk kelas minoritas (Dead, Mismanaged, Yellowish) menggunakan Stable Diffusion inpainting."*

Klaim ini valid dan defensible selama Exp A dijalankan.

---

## 3. Experiments Required

### Exp A — YOLOv8m Baseline (WAJIB, belum ada)

**Tujuan:** Mengukur performa YOLOv8m tanpa intervensi synthetic aug, sebagai titik pembanding untuk mengkuantifikasi kontribusi pipeline sintetis.

**Setup:**
```
Model       : YOLOv8m (yolov8m.pt, pretrained COCO)
Dataset     : Original ONLY — 1803 gambar (TANPA 1713 sintetis)
Split       : 85/15 random shuffle dari 1803 gambar itu saja
              → train: ~1532 gambar, val: ~271 gambar
Epochs      : 100 (sama persis dengan Exp B)
Patience    : 20
Batch       : 8
imgsz       : 640
Optimizer   : AdamW
lr0         : 0.001
lrf         : 0.01
cos_lr      : True
Augmentasi  : SAMA PERSIS dengan Exp B (mosaic 0.8, mixup 0.1, copy_paste 0.1, dll)
Seed        : 42
```

**Yang harus dilaporkan:**
- mAP50 overall dan per kelas
- Precision, Recall, F1 per kelas (untuk comparison dengan Zheng et al.)
- Confusion matrix
- mAP50-95

**Output folder:** `runs/mopad_yolov8m_baseline/`

**Estimasi waktu:** ~2.5 jam (sama dengan Exp B sebelumnya)

---

### Exp B — YOLOv8m + Synthetic Inpainting (SUDAH ADA)

**Yang perlu dilengkapi dari hasil yang sudah ada:**
- Ekstrak F1 per kelas dari `results.csv` atau confusion matrix (bukan hanya mAP50)
- Hitung Precision & Recall per kelas
- Screenshot/save confusion matrix normalized

Semua ini sudah ter-generate di folder `runs/mopad_yolov8m/`, tinggal diekstrak.

---

### Exp C — External Validation (OPSIONAL, sudah ada)

Hasil external val (mAP50 = 0.0875 pada 828 gambar COCO format) **dimasukkan ke paper** bukan sebagai hasil utama, tapi sebagai bagian dari Discussion/Limitations dengan framing:

> *"Evaluasi pada dataset dari sumber annotator berbeda menunjukkan penurunan performa yang signifikan, mengindikasikan adanya domain gap antara data training dan data lapangan dari lokasi/penerbangan yang berbeda. Analisis ini menjadi dasar rekomendasi penelitian lanjutan."*

**Tidak perlu dijalankan ulang** — hasil yang ada sudah cukup untuk diskusi.

---

## 4. Ablation Study Design

Tabel utama yang dilaporkan di paper:

| Experiment | Data Train | Avg mAP50 | Dead AP50 | Mismanaged AP50 | Yellowish AP50 | Healthy AP50 | Smallish AP50 |
|---|---|---|---|---|---|---|---|
| **Exp A** — YOLOv8m baseline | Original only (1803) | ? | ? | ? | ? | ? | ? |
| **Exp B** — YOLOv8m + Synthetic | Original + Sintetis (3516) | 0.994 | ? | ? | ? | ? | ? |
| *Ref: MOPAD (Zheng et al.)* | *Real UAV data* | *—* | *55.28% (F1)* | *51.76% (F1)* | *88.92% (F1)* | *91.10% (F1)* | *77.06% (F1)* |

> **Catatan penting saat nulis paper:** Tulis secara eksplisit bahwa angka Zheng et al. adalah F1-score pada test region independen, sementara angka Exp A dan B adalah mAP50 pada val split internal. Ini bukan comparison langsung — Zheng et al. diposisikan sebagai referensi konteks, bukan kompetitor langsung.

---

## 5. Paper Structure

### Target: 6–8 halaman, format IEEE double-column

---

### Section 1 — Introduction (~0.5 halaman)
- Motivasi: monitoring kesehatan kelapa sawit penting untuk produktivitas dan lingkungan
- Gap: class imbalance adalah masalah utama yang belum diselesaikan secara optimal di domain ini
- Zheng et al. (2021) mengatasi dari sisi model (class-balanced loss) → kami propose sisi data (synthetic augmentation)
- Claim kontribusi: pipeline inpainting + YOLOv8m

### Section 2 — Related Work (~0.75 halaman)
Sub-sections:
- **2.1 Oil Palm Health Detection from UAV** → cite Zheng et al. sebagai prior work utama
- **2.2 Class Imbalance in Object Detection** → cite teknik loss-weighting, oversampling, dan synthetic augmentation secara umum
- **2.3 Synthetic Data via Generative Models** → cite beberapa paper yang pakai diffusion/GAN untuk augmentasi di domain pertanian/remote sensing

### Section 3 — Dataset & Imbalance Analysis (~0.75 halaman)
- Deskripsi dataset original (1803 gambar, distribusi 5 kelas — tabel distribusi box per kelas)
- Visualisasi distribusi yang sangat timpang (bar chart)
- Penjelasan mengapa kelas Dead/Mismanaged/Yellowish tidak bisa dilatih langsung

### Section 4 — Proposed Pipeline (~1.5 halaman)
Sub-sections:
- **4.1 Overview** — diagram alur keseluruhan pipeline (original data → mask generation → inpainting → dataset merging → training)
- **4.2 Synthetic Sample Generation**
  - Pemilihan gambar (ambil gambar dengan pohon Healthy terbanyak)
  - Masking (Gaussian blur soft-edge, max 15 box per gambar)
  - Inpainting via Stable Diffusion (Forge) — jelaskan prompt strategy per kelas
  - Re-labeling: box yang di-inpaint di-relabel ke target kelas (Dead/Mismanaged/Yellowish)
- **4.3 Dataset Merging & Split**
  - Original (1803) + Sintetis (1713) = 3516 gambar
  - 85/15 random split → train 2989 / val 527
  - Distribusi kelas sebelum dan sesudah (tabel perbandingan)
- **4.4 Model: YOLOv8m**
  - Arsitektur singkat, alasan pemilihan vs Faster R-CNN (speed, efficiency, one-stage)
  - Hyperparameter utama (tabel ringkas)

### Section 5 — Experiments & Results (~1.5 halaman)
- **5.1 Experimental Setup** — hardware, software, metrik evaluasi (mAP50, mAP50-95, Precision, Recall, F1)
- **5.2 Ablation: Baseline vs Proposed**
  - Tabel Exp A vs Exp B (lihat Section 4 PRD ini)
  - Analisis: kelas mana yang paling terbantu oleh synthetic aug
- **5.3 Comparison with Prior Work**
  - Tabel F1-score untuk referensi kontekstual dengan Zheng et al.
  - Disclaimer eksplisit soal perbedaan metrik dan test set

### Section 6 — Discussion (~0.75 halaman)
- Interpretasi kenapa Exp A vs B berbeda (atau tidak berbeda)
- Limitation: val split tidak sepenuhnya independen (tulis eksplisit — ini justru menunjukkan penelitian yang honest)
- External validation results (mAP50 0.0875) → domain gap analysis
- Kecurigaan shortcut learning dari artefak inpainting → rekomendasi GradCAM untuk future work

### Section 7 — Conclusion (~0.25 halaman)
- Ringkasan kontribusi
- Future work: (1) proper geographic split, (2) GradCAM verification, (3) real data collection untuk kelas minoritas

---

## 6. Checklist Pre-Writing

### Experiments
- [ ] **[PRIORITY 1]** Jalankan Exp A (YOLOv8m baseline, original data only)
- [ ] Ekstrak F1/Precision/Recall per kelas dari Exp B yang sudah ada
- [ ] Save confusion matrix dari Exp A dan Exp B

### Figures & Tables yang Dibutuhkan
- [ ] **Fig 1** — Pipeline diagram (Overview alur dari raw data ke hasil deteksi)
- [ ] **Fig 2** — Contoh visual synthetic images per kelas (original vs hasil inpainting)
- [ ] **Fig 3** — Distribusi kelas sebelum dan sesudah augmentasi (bar chart)
- [ ] **Fig 4** — Contoh hasil deteksi di val images (bounding box visualization)
- [ ] **Table 1** — Dataset distribution (before/after augmentation)
- [ ] **Table 2** — Hyperparameter training
- [ ] **Table 3** — Ablation results (Exp A vs Exp B)
- [ ] **Table 4** — Contextual comparison dengan Zheng et al.

### Writing
- [ ] Tunggu hasil Exp A selesai sebelum mulai nulis Section 5
- [ ] Section 2, 3, 4 bisa ditulis paralel sambil Exp A jalan
- [ ] Jangan klaim "outperforms MOPAD" di abstract atau conclusion — framing yang benar adalah "we propose an alternative data-side approach"

---

## 7. Risk Register

| Risk | Likelihood | Impact | Mitigasi |
|---|---|---|---|
| Exp A hasilnya lebih bagus dari Exp B | Medium | High | Kalau ini terjadi, novelty bisa di-reframe: "synthetic aug tidak selalu membantu, kami analisis mengapa" — tetap publishable |
| Exp A Dead/Mismanaged/Yellowish AP50 = 0 (model ga bisa detect sama sekali) | High | Low | Justru ini membuktikan pentingnya intervensi data augmentation — bagus untuk paper |
| Reviewer tanya kenapa val split bocor | High | Medium | Sudah di-acknowledge di paper di Section 6 — justru ini menunjukkan penelitian yang mature |
| Reviewer minta comparison langsung dengan Zheng et al. | Medium | Medium | Sudah ada disclaimer di Section 5.3 soal perbedaan metrik dan test set — defensible |

---

## 8. Timeline Rekomendasi

| Hari | Task |
|---|---|
| **Hari 1** | Setup dan jalankan Exp A (jalan ~2.5 jam) |
| **Hari 1-2** | Tulis Section 2, 3, 4 (tidak butuh hasil Exp A) |
| **Hari 2** | Exp A selesai → ekstrak semua metrik, buat tabel ablasi |
| **Hari 3** | Tulis Section 1, 5, 6, 7 |
| **Hari 4** | Buat semua figures, polish tabel |
| **Hari 5** | Review, proofread, format IEEE |

---

*PRD ini akan diupdate setelah hasil Exp A tersedia.*
