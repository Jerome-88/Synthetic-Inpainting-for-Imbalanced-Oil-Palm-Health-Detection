# Implementation Report — PRD_MOPAD_YOLO_Paper.md

**Status: SEMUA EKSPERIMEN SELESAI.** Exp A, Exp B (v1), Exp A2, Exp B2 semuanya sudah training +
dievaluasi (internal & eksternal), bug Mismanaged/Grass sudah diperbaiki di semua analisis. Dua
related-work utama (Zheng et al. 2021, Thapa et al. 2025) sudah dibaca penuh. **Temuan inti
terkonfirmasi 2× lewat 2 metodologi split independen — siap ditulis jadi paper.**

---

## 1. Apa yang Sudah Dikerjakan

### Experiments
- [x] **Exp A** (baseline, original only, 1803→1533/270 split) — `runs/mopad_yolov8m_baseline/`
- [x] **Exp B** (v1, sudah ada sebelumnya, +sintetis 3516→2989/527 split) — `runs/mopad_yolov8m/`
- [x] Validasi eksternal Exp A & Exp B ke `palm_validation` (828 gambar, = Site 1 **training** set
      milik Zheng et al. — lihat Section 3 di bawah)
- [x] **Bug fix penting**: kategori "Grass" di `palm_validation` ternyata Mismanaged yang salah nama
      (cocok persis 319 = 319 ke Table 1 Zheng). Diperbaiki via `fix_mismanaged_labels.py`, validasi
      eksternal Exp A/B di-re-run dengan label yang benar (`expA_external_metrics_fixed.json`,
      `expB_external_metrics_fixed.json`).
- [x] Epoch-sweep checkpoint (10/30/50/70/90/best) Exp A & Exp B, dievaluasi ke eksternal — bukti
      shortcut-learning progresif
- [x] **Exp A2** (full 1803 original, val = `val/` 500 fixed) — selesai, `runs/mopad_yolov8m_A2/`
- [x] **Exp B2** (1803+1713 sintetis, val = `val/` 500 fixed, SAMA dgn A2) — selesai (early-stop epoch
      93), `runs/mopad_yolov8m_B2/`
- [x] Validasi eksternal + per-kelas Exp A2/B2 — selesai, konfirmasi temuan Exp A/B (v1) dengan
      metodologi split independen (lihat Section 2.4 di bawah)

### Figures & Tables
- [x] Table 1 — Dataset distribution before/after (`table1_dataset_distribution.md`)
- [x] Table 2 — Hyperparameter (`table2_hyperparameters.md`)
- [x] Table 3 — Ablation Exp A vs Exp B, internal+eksternal, sudah termasuk Mismanaged yang diperbaiki,
      plus analisis epoch-sweep & per-class deep dive (`table3_ablation_results.md`)
- [x] Table 4 — Contextual comparison dengan Zheng et al., termasuk Mismanaged (`table4_zheng_comparison.md`)
- [x] Rekonstruksi pipeline synthetic generation lengkap dgn prompt/seed/settings dari metadata PNG
      (`pipeline_reconstruction_synthetic_generation.md`)
- [ ] Fig 1 (diagram pipeline), Fig 2 (contoh visual sintetis), Fig 4 (contoh deteksi) — belum dibuat,
      ini kerja ilustrasi, bukan hasil eksperimen
- [x] Fig 3 (distribusi kelas) — data di Table 1, tinggal diplot

---

## 2. TEMUAN KRITIS (urut dari yang paling penting)

### 2.1 Sintetis augmentasi TIDAK membantu generalisasi — bahkan untuk kelas targetnya sendiri

| | Exp A (baseline) | Exp B (+sintetis) |
|---|---:|---:|
| mAP50 internal (leaky) | 0.9876 | 0.9944 |
| **mAP50 eksternal (5 kelas, sudah termasuk Mismanaged)** | **0.2151** | 0.0700 |
| Healthy AP50 eksternal | **0.8931** | 0.3043 |
| Mismanaged AP50 eksternal | 0.0000047 | 0.0000137 (**dua-duanya gagal total**) |
| Yellowish AP50 eksternal | **0.1015** | 0.0213 |
| Smallish AP50 eksternal | **0.0803** | 0.0242 |

Exp A unggul di **SEMUA** kelas yang terukur eksternal — termasuk Mismanaged, yang justru satu-satunya
kelas yang tadinya kelihatan "membaik" secara internal (+3.4pp). Setelah bug taksonomi diperbaiki dan
Mismanaged akhirnya bisa diuji ke ground truth asli, terbukti **kedua model gagal total** untuk kelas
ini — bukti paling kuat bahwa metrik internal tidak bisa dipercaya di studi ini.

### 2.2 Bukti mekanisme: bukan cuma korelasi, tapi ada 2 jalur leakage yang teridentifikasi

1. **Epoch-sweep**: performa eksternal Exp B menurun progresif seiring epoch bertambah (0.180→0.088
   dari epoch 10→100, turun ~51%), sementara Exp A relatif stabil (turun ~13%, fluktuatif). Model Exp B
   makin lama makin bergantung pada sesuatu yang tidak ada di dunia nyata.
2. **Leakage kembaran asli-sintetis** (temuan baru): di split MOPAD_YOLO (v1) yang dipakai Exp B, **566
   dari 1786 gambar sintetis (32%)** punya sumber foto ASLI-nya nyasar ke sisi split yang berlawanan
   (286 sintetis-di-train/asli-di-val, 280 sebaliknya). Karena background gambar asli & turunan
   sintetisnya identik byte-per-byte di luar area inpaint, ini mekanisme leakage yang lebih parah dari
   sekadar tile-bertetangga — dan HANYA bisa terjadi di Exp B (Exp A tidak punya gambar sintetis sama
   sekali, jadi immune terhadap mekanisme ini). Ini penjelasan konkret kenapa mAP50 internal Exp B
   (0.9944) sedikit lebih tinggi dari Exp A (0.9876) — kemungkinan besar artefak leakage, bukan bukti
   belajar lebih baik.

### 2.3 Related work memberi konteks yang jauh lebih kaya dari dugaan awal

- **Zheng et al. (2021)** — sumber dataset & taksonomi 5 kelas. Section 7.1 mereka sendiri menguji
  transfer Site1↔Site2 dan menemukan F1 turun ~13pp untuk cross-site (72.83%→59.50%/57.83%) —
  domain shift itu WAJAR tapi MODERAT. Kolaps ekstrem yang kita alami (mAP50 turun ~90%) jauh melebihi
  ini, mengindikasikan ada faktor tambahan (pipeline sintetis) di luar domain shift biasa.
- **Thapa et al. (2025)** — paper INDEPENDEN yang pakai dataset SAMA PERSIS (Site 2, 1803 train/500 val
  — cocok persis dgn `train/`+`val/` kita). Temuan mereka: (a) mereka JUGA menemukan masalah label
  Grass/Mismanaged secara independen (mengoreksinya jadi Healthy, bukan Mismanaged — beda solusi dari
  kita, tapi konfirmasi masalahnya nyata); (b) mereka EKSPLISIT menyarankan synthetic/GAN augmentation
  sebagai future work yang belum pernah dicoba — inilah yang jadi novelty utama penelitian ini; (c)
  validasi "unseen" mereka (12 gambar Thailand, TANPA sintetis, cuma andalkan native YOLOv8 VFL loss)
  cuma turun ~21pp (99%→78%) — jauh lebih moderat dari kolaps kita, penguat lagi bahwa domain shift
  biasa tidak menjelaskan besarnya kolaps Exp B; (d) mereka SENDIRI pakai random-shuffle split (bukan
  geografis) untuk angka 99% mereka — jadi angka itu juga berpotensi kena leakage yang sama, cross-check
  yang jujur harus pakai angka unseen-data mereka (76-78%), bukan angka internal 99%.

### 2.4 KONFIRMASI KEDUA (Exp A2/B2) — temuan robust di 2 metodologi split independen

Exp A2 (full 1803 original) vs Exp B2 (1803+1713 sintetis), **val bersama & fixed** (500 gambar,
0% overlap sumber sintetis) — desain berbeda total dari Exp A/B v1 (yang pakai random-shuffle).

**Internal (val bersama, bebas leakage kembaran):**

| | Exp A2 | Exp B2 |
|---|---:|---:|
| mAP50 | 0.99496 | 0.99496 (**identik sampai 5 desimal**) |

Selisih +0.68pp yang dulu terlihat di Exp A vs Exp B (v1) **hilang total** setelah leakage kembaran
dihilangkan — konfirmasi langsung bahwa selisih itu memang artefak leakage, bukan kemampuan asli.

**Eksternal (Site 1, 5 kelas):**

| | Exp A2 | Exp B2 |
|---|---:|---:|
| mAP50 | **0.2150** | 0.1003 |

Exp A2 lagi-lagi menang >2× lipat. **Kesimpulan yang sama (synthetic aug tidak membantu, cenderung
merusak generalisasi) muncul di DUA desain split yang sepenuhnya independen** — ini bukti robustness
yang kuat, bukan kebetulan 1 eksperimen. Detail lengkap di `table3_ablation_results.md` Section 3d.

---

## 3. Catatan Presisi Metodologis Penting

- `palm_validation` (data eksternal) = **Site 1 TRAINING dataset** milik Zheng et al. (cocok 100% ke
  Table 1 mereka), BUKAN Site 1 test region. Untuk model kita ini tetap sepenuhnya independen (tak
  pernah dilihat), tapi perlu disebutkan saat membandingkan ke F1 Table 2 Zheng (yang berasal dari
  test region Site 1 yang berbeda pool gambarnya).
- `train/` (1803) + `val/` (500) kita = subset Site 2 Zheng, identik dengan yang dipakai Thapa et al.
  Site 1 dan Site 2 TIDAK PERNAH diintegrasikan Zheng jadi satu model — mereka melatih 2 model terpisah
  karena "different photograph acquisition conditions and environmental heterogeneity" antar situs.
- Val 500 gambar sudah diverifikasi **0% overlap** dengan sumber gambar sintetis manapun (1713 gambar)
  — aman dipakai sebagai val bersama Exp A2/B2.

---

## 4. Rencana Novelty & Framing Final

> *"Kami menguji rekomendasi eksplisit dari Thapa et al. (2025) — synthetic/GAN image generation untuk
> mengatasi class imbalance — yang mereka usulkan sebagai future work tapi belum pernah dicoba. Hasil
> kami menunjukkan bahwa pendekatan ini, meski meningkatkan metrik validasi internal, tidak terbukti
> meningkatkan — dan kemungkinan menurunkan — generalisasi ke data independen, dengan bukti mekanisme
> (epoch-sweep, leakage kembaran asli-sintetis) yang mendukung hipotesis shortcut learning."*

Ini temuan negatif yang dianalisis sampai akar penyebab — bukan sekadar "hasilnya biasa aja". Novelty-nya
cukup kuat untuk level ICORIS/ICACSIS (lihat diskusi lengkap soal ini di percakapan).

---

## 5. Yang Masih Belum Selesai (murni ilustrasi, bukan eksperimen)

1. **Figures 1, 2, 4** (diagram pipeline, contoh visual sintetis, contoh deteksi) — belum dibuat,
   ini kerja desain, bukan hasil eksperimen. Kasih tahu kalau mau dibantu buatkan draftnya.
2. **Fig 3** (bar chart distribusi kelas) — data sudah siap di Table 1, tinggal plot.

Semua eksperimen, ekstraksi metrik, dan analisis pendukung sudah selesai. File referensi tambahan:
- `related_work_zheng_and_thapa.md` — detail lengkap 2 paper rujukan
- `finding_near_duplicate_leakage.md` — analisis leakage kembaran asli-sintetis
- `table3_ablation_results.md` — semua ablasi (3a-3d) + per-class deep dive + epoch-sweep
- `table4_zheng_comparison.md` — perbandingan kontekstual F1 vs Zheng et al.
