# Related Work — Detail dari Zheng et al. (2021) & Thapa et al. (2025)

Materi lengkap buat Section 2 (Related Work) dan Section 6 (Discussion). Sumber mentah ada di
`references/zheng_et_al_2021_fulltext.txt` dan `references/thapa_et_al_2025_fulltext.txt`.

---

## 1. Zheng et al. (2021) — "Growing status observation for oil palm trees using UAV images"

*ISPRS Journal of Photogrammetry and Remote Sensing 173 (2021) 95–121*

Sumber dataset original MOPAD (5 kelas: Dead, Healthy, Mismanaged, Smallish, Yellowish), 2 situs di
Indonesia:
- **Site 1**: South Kalimantan, 40,000×20,000 px, resolusi 10 cm, tinggi terbang 500 m
- **Site 2**: Papua, 2 gambar (Image A: 64,273×27,839 px; Image B: 85,957×31,976 px), resolusi 8 cm,
  tinggi terbang 425 m

Metode: Faster R-CNN + Refined Pyramid Feature (RPF) module + Class-Balanced Cross-Entropy Loss
(CBCEL) + Class-Balanced Smooth L1 Loss (CBSLL) — **imbalance diatasi dari sisi MODEL (loss
reweighting)**, bukan augmentasi data.

### Table 1 — Distribusi kelas Site 1 (dipakai sbg data eksternal kita, kolom "Training")

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Healthy | 72,219 | 13,529 | 31,739 |
| Dead | 266 | 59 | 382 |
| Mismanaged | 319 | 81 | 83 |
| Smallish | 11,185 | 14,051 | 13,074 |
| Yellowish | 3,005 | 768 | 2,411 |
| **Total** | **86,994** | **28,488** | **47,689** |

### Table 2 — Hasil MOPAD di test region Site 1 (split geografis, non-leaky)

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Healthy | 97.85% | 85.22% | 91.10% |
| Dead | 72.96% | 44.50% | 55.28% |
| Mismanaged | 50.57% | 53.01% | 51.76% |
| Smallish | 77.10% | 77.03% | 77.06% |
| Yellowish | 92.55% | 85.57% | 88.92% |
| **Overall** | 92.42% | 83.82% | **87.91%** |

Site 2 F1 overall: 99.04% (jauh lebih tinggi — mereka atribusikan ke kualitas gambar Site 2 yang
lebih baik & pola tanam lebih seragam).

### Section 7.1 — Transferability / cross-site transfer matrix (SANGAT RELEVAN)

Zheng et al. sendiri menguji: latih model di Site 1 → tes di Site 2 (dan sebaliknya), plus model
gabungan Site1&2. Hasil (F1 rata-rata 5 kelas):

| Dilatih di ↓ / Dites di → | Site 1 | Site 2 |
|---|---:|---:|
| **Site 1** | **72.83%** (sendiri) | 57.83% (cross) |
| **Site 2** | 59.50% (cross) | **70.57%** (sendiri) |
| **Site 1 & 2 gabungan** | 63.15% | 62.79% |

Kesimpulan mereka: *"the best detection results for both Site 1 and Site 2 are obtained from training
on their own"* — model gabungan/cross-site SELALU kalah dari model dedicated per situs. Mereka
eksplisit menyebut ini **domain shift issue** dan meletakkannya sebagai future work, TIDAK
menganggapnya sebagai masalah yang sudah terselesaikan:

> *"Due to the domain shift issue in which each domain has its own environment and features, it is
> challenging to apply the model without any transferable trick to another domain, resulting in an
> unavoidable deterioration of the model performance."*

**Kenapa ini penting buat penelitian kita**: penurunan cross-site mereka cuma ~13pp (72.83%→59.50%).
Penurunan kita (mAP50 internal→eksternal) jauh lebih ekstrem (~90%). Domain shift biasa (yang sudah
dibuktikan & diterima sebagai wajar oleh Zheng sendiri) tidak cukup menjelaskan besarnya kolaps kita —
mengindikasikan ada faktor tambahan (kemungkinan pipeline sintetis) yang memperparah.

---

## 2. Thapa et al. (2025) — "Classification of oil palm tree conditions from UAV imagery using the
YOLO object detector"

*Big Earth Data, 9:4, 860-886*

**Ini paper yang datanya PERSIS SAMA dengan `train/` (1803) + `val/` (500) kita** — dikonfirmasi lewat
kutipan langsung: *"the training and validation set contains 1803 and 500 RGB images, respectively"*
(Site 2, karena *"data from Site 1 is inaccessible... test set of Site 2 is not openly available"*).

### Temuan kunci #1 — Masalah label Grass/Mismanaged (independen, beda solusi dari kita)

> *"the 'Mismanaged' class is missing in the existing dataset, and 'Grass' is included as a separate
> class. Upon further inspection, it is observed that instances labeled as 'Grass' is misclassified
> and should have been labeled as 'Healthy' palms."*

Mereka **membuang** Mismanaged sepenuhnya (jadi cuma 4 kelas: Dead, Healthy, Small, Yellow), dan
memetakan Grass→Healthy. Kita (di data Site 1/COCO) menemukan pola serupa tapi Grass→Mismanaged
(cocok angka persis ke Table 1 Zheng). Dua peneliti independen, dua solusi berbeda, satu masalah yang
sama: **kualitas label kelas ini bermasalah di rilis publik dataset MOPAD**.

> *"Leaving the issue unaddressed could introduce bias into the model, negatively impacting its
> performance and reliability."*

### Temuan kunci #2 — Internal vs eksternal mereka, DAN konfirmasi random-shuffle split

Table 2 mereka (YOLOv8m, val 500 gambar — funset yang SAMA dgn `val/` kita):

| Class | Images | Instances | Precision | Recall | F1 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| All | 500 | 32,846 | 0.996 | 0.996 | 0.996 | 0.990 |
| Dead | 51 | 61 | 0.997 | 1.000 | 0.999 | 0.992 |
| Healthy | 482 | 24,979 | 0.996 | 0.997 | 0.997 | 0.995 |
| Small | 458 | 7,395 | 0.996 | 0.994 | 0.995 | 0.982 |
| Yellow | 234 | 411 | 0.994 | 0.995 | 0.994 | 0.991 |

> *"Both models are trained five times on the **randomly shuffled** MOPAD dataset to ensure the
> robustness and reliability of the results."*

Ini konfirmasi eksplisit: split mereka **random-shuffle, bukan geografis** — jadi angka 99% mereka
**berpotensi kena leakage yang sama** dengan yang kita curigai di eksperimen sendiri (tile bertetangga
dari orthomosaic yang sama). Cross-check yang jujur dengan hasil mereka harus pakai angka "unseen
data" mereka, bukan angka internal 99%.

### Temuan kunci #3 — Validasi "unseen data" (12 gambar, Thailand, drone & kamera beda)

Table 4 mereka:

| Class | Images | Instances | Precision | Recall | F1 | mAP |
|---|---:|---:|---:|---:|---:|---:|
| All | 12 | 733 | 0.809 | 0.716 | 0.760 | 0.779 |
| Healthy | 12 | 473 | 0.843 | 0.782 | 0.811 | 0.840 |
| Small | 8 | 97 | 0.829 | 0.784 | 0.806 | 0.811 |
| Yellow | 12 | 163 | 0.756 | 0.583 | 0.658 | 0.686 |

Penurunan dari internal (mAP 0.990) ke unseen (mAP 0.779) = **~21pp**, jauh lebih moderat dari kolaps
kita (~90%). Mereka **TIDAK pakai sintetis sama sekali** — cuma andalkan Varifocal Loss (VFL) bawaan
YOLOv8 buat imbalance:

> *"Despite the class imbalance, YOLOv8 with VFL handles it effectively, achieving marginally lower
> performance for the 'Dead', 'Small', and 'Yellow' classes relative to the 'Healthy' class."*

### Temuan kunci #4 — Mereka SENDIRI menyarankan synthetic/GAN augmentation (belum pernah dicoba)

Ini dasar novelty penelitian kita:

> *"A potential direction to address class imbalance could be the use of techniques such as few-shot
> learning and synthetic image generation... Generative Adversarial Networks (GANs) can generate
> synthetic images to expand the dataset, increasing samples for underrepresented classes."*

Mereka usulkan, tapi tidak pernah menjalankannya. Penelitian kita adalah eksekusi pertama dari saran
ini di domain deteksi kesehatan pohon sawit — dengan hasil yang justru berlawanan dari ekspektasi.

---

## 3. Ringkasan Perbandingan 3-Arah (untuk Section 6 Discussion)

| | Zheng et al. (cross-site, Section 7.1) | Thapa et al. (cross-country, unseen data) | Penelitian kita (cross-site + sintetis) |
|---|---:|---:|---:|
| Pendekatan imbalance | Class-balanced loss (model-side) | VFL bawaan YOLOv8 (model-side, native) | Synthetic inpainting (data-side) |
| Internal (same-domain) | 72.83% F1 | 99.6% F1 (curiga leaky, random-shuffle) | 0.994 mAP50 (curiga leaky + leakage kembaran) |
| Eksternal/cross-domain | 59.50% F1 (turun ~13pp) | 78% mAP (turun ~21pp) | 0.070 mAP50 (turun ~93%!) |

Pola yang konsisten di 2 studi rujukan: domain shift itu nyata tapi **moderat** (~13-21pp) ketika
diatasi lewat pendekatan model-side (loss reweighting). Penelitian kita menunjukkan pendekatan
data-side (synthetic augmentation) menghasilkan kolaps yang **jauh lebih ekstrem** — argumen kuat
bahwa masalahnya bukan cuma domain shift generik, tapi sesuatu yang spesifik ke pipeline sintetis itu
sendiri (shortcut learning terhadap artefak generator).
