# Table 3 — Ablation Results: Exp A (Baseline) vs Exp B (Synthetic Aug)

Semua angka diekstrak langsung dari `model.val()` (Ultralytics 8.4.41), bukan estimasi manual.
Sumber JSON mentah: `expA_internal_metrics.json`, `expB_per_class_metrics.json`,
`expA_external_metrics.json`, `expC_per_class_metrics.json`.

---

## 3a. Internal Validation (val split masing-masing eksperimen)

**PERINGATAN METODOLOGIS** — val split ini di-generate dari random-shuffle tile-tile yang berasal dari
orthomosaic drone yang sama (pola nama `44000_16000_X_Y.jpg`), sehingga berpotensi ada tile bertetangga
(overlapping content) yang tersebar ke train dan val. Angka di bawah **kemungkinan besar inflated**
dan TIDAK merepresentasikan kemampuan generalisasi nyata. Ditampilkan untuk kelengkapan/transparansi saja.

| Experiment | Data Train | n train / n val | Avg mAP50 | Dead AP50 | Mismanaged AP50 | Yellowish AP50 | Healthy AP50 | Smallish AP50 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Exp A** — baseline (original only) | 1,803 (org) | 1533 / 270 | 0.9876 | 0.9950 | 0.9586 | 0.9946 | 0.9950 | 0.9949 |
| **Exp B** — + synthetic inpainting | 3,516 (org+syn) | 2989 / 527† | 0.9944 | 0.9945 | 0.9926 | 0.9949 | 0.9950 | 0.9950 |
| Δ (B − A) | | | **+0.0068** | −0.0005 | **+0.0340** | +0.0003 | 0.0000 | 0.0001 |

† val Exp B dievaluasi ulang di sesi ini terhadap `MOPAD_YOLO/val` — perhatikan folder ini sekarang berisi
702 gambar (bukan 527 seperti saat training asli berlangsung; lihat catatan drift di Table 1). Angka
0.9944 nyaris identik dengan mAP50 0.99418 yang tercatat `results.csv` epoch 100 saat training asli,
jadi drift folder ini tampaknya tidak mengubah kesimpulan.

**Interpretasi:** Pada metrik internal (yang leaky), Exp B unggul tipis (+0.68pp overall), dan
peningkatan yang jelas HANYA di kelas Mismanaged (+3.4pp). Dead, Healthy, Smallish, Yellowish
praktis tidak berbeda (Exp A sudah di ~0.995 tanpa data sintetis sama sekali). Ini adalah tanda
pertama bahwa mayoritas skor mendekati 1.0 di kedua eksperimen kemungkinan adalah artefak
val-split yang bocor, bukan bukti model benar-benar belajar mengenali kelas minoritas.

---

## 3b. External Validation (palm_validation — 828 gambar, sumber anotasi independen)

**Ini adalah perbandingan yang benar-benar apples-to-apples**: kedua model (Exp A dan Exp B) diuji ke
dataset yang SAMA SEKALI tidak terlibat dalam proses training/split kedua eksperimen. Perbandingan ini
mengisolasi kemampuan generalisasi nyata, bebas dari isu val-split leakage di atas.

**UPDATE (koreksi bug):** kategori `Mismanaged` SEBENARNYA ADA di ground truth eksternal ini, hanya
salah nama jadi `"Grass"` saat data dikonversi ke format COCO (319 instance — cocok persis dengan
Table 1 Zheng et al. untuk Site 1). Bug ini sudah diperbaiki (`fix_mismanaged_labels.py`), dan tabel
di bawah sekarang mencakup 5 kelas penuh, bukan 4. Lihat detail di catatan taksonomi.

| Experiment | Avg mAP50 (5 kelas) | Dead AP50 | Mismanaged AP50 | Yellowish AP50 | Healthy AP50 | Smallish AP50 |
|---|---:|---:|---:|---:|---:|---:|
| **Exp A** — baseline (original only) | **0.2151** | 0.00074 | **0.0000047** | 0.1015 | 0.8931 | 0.0803 |
| **Exp B** — + synthetic inpainting | 0.0700 | 0.00017 | **0.0000137** | 0.0213 | 0.3043 | 0.0242 |
| Δ (B − A) | **−0.1451** | −0.00057 | +0.0000090 | −0.0802 | **−0.5888** | −0.0561 |

**TEMUAN UTAMA:** Exp A (TANPA synthetic augmentation) mengungguli Exp B (DENGAN synthetic augmentation)
di SEMUA kelas yang bisa dibandingkan, dengan margin besar — termasuk pada kelas `Healthy` yang
sebenarnya tidak pernah menjadi target sintesis langsung. mAP50 eksternal Exp A (0.215) lebih dari
**3× lipat** mAP50 eksternal Exp B (0.070).

**TEMUAN PALING PENTING soal Mismanaged:** setelah bug taksonomi diperbaiki, terungkap bahwa
**KEDUA model gagal total mendeteksi Mismanaged asli** (AP50 keduanya di kisaran 0.000005–0.000014,
praktis nol). Ini krusial karena Mismanaged adalah SATU-SATUNYA kelas yang menunjukkan "perbaikan"
internal dari synthetic aug (+3.4pp AP50, lihat 3a) — tapi begitu diuji ke ground truth independen,
"perbaikan" itu terbukti ilusi total. Exp B bahkan tidak lebih baik dari Exp A untuk kelas ini
(AP50 0.0000137 vs 0.0000047 — dua-duanya sama-sama tidak berguna secara praktis). Ini bukti paling
kuat di seluruh studi ini bahwa metrik internal yang tinggi TIDAK bisa dipercaya sebagai indikator
kemampuan deteksi nyata.

Ini bertentangan langsung dengan asumsi awal ("synthetic aug pasti membantu generalisasi") dan
merupakan bukti kuat untuk hipotesis **shortcut learning**: model Exp B kemungkinan besar belajar
menghafal sidik-jari statistik proses inpainting (tekstur/noise/blending khas Stable Diffusion) sebagai
jalan pintas untuk memisahkan kelas selama training, alih-alih ciri visual asli pohon sakit. Karena
~49% dari total gambar training Exp B adalah sintetis, artefak ini kemungkinan "meracuni" representasi
fitur model secara keseluruhan — bahkan merusak deteksi kelas `Healthy` yang datanya 100% asli.

---

## Precision / Recall / F1 per kelas — External Validation (untuk Table 4 & perbandingan Zheng et al.)

| Class | Exp A: P | Exp A: R | Exp A: F1 | Exp B: P | Exp B: R | Exp B: F1 |
|---|---:|---:|---:|---:|---:|---:|
| Dead | 0.000 | 0.000 | 0.000 | 0.0006 | 0.2256 | 0.0012 |
| Healthy | 0.933 | 0.822 | 0.874 | 0.907 | 0.317 | 0.470 |
| **Mismanaged** | **0.000** | **0.000** | **0.000** | **0.0004** | **0.0313** | **0.0008** |
| Smallish | 0.312 | 0.141 | 0.194 | 0.294 | 0.056 | 0.094 |
| Yellowish | 0.188 | 0.188 | 0.188 | 0.019 | 0.533 | 0.036 |

Catatan: F1 Exp B "Dead" dan "Yellowish" terlihat punya recall tinggi (0.23 dan 0.53) tapi precision
sangat rendah (0.0006 dan 0.019) → F1 tetap mendekati nol. Artinya model banyak berteriak false-positive
untuk kelas ini di data nyata, bukan benar-benar mendeteksi dengan akurat. Pola yang sama, malah lebih
ekstrem, terjadi di Mismanaged: Exp A gagal total (P=R=F1=0), Exp B punya sedikit recall (3.1%) tapi
precision nyaris nol (0.04%) — bukan perbaikan yang berarti secara praktis.

---

## Per-Class Deep Dive — Apakah Sintetis Menang di Kelas Manapun?

Pertanyaan yang wajar: mungkin saja pipeline sintetis tidak menang overall, tapi tetap unggul untuk
kelas spesifik (mis. Smallish, Yellowish)? Jawaban dari data:

- **Smallish** — Exp B kalah di SEMUA metrik (P, R, F1, AP50). Ini konsisten dengan fakta bahwa
  `Smallish` **bukan** kelas target sintesis (hanya Dead/Mismanaged/Yellowish yang di-inpaint) —
  box Smallish di gambar sintetis cuma ikut terbawa dari gambar asal, tidak sengaja diperbanyak.
- **Yellowish & Dead** (dua dari tiga kelas target sintesis) — **recall Exp B justru lebih tinggi**
  (Yellowish 0.533 vs 0.188; Dead 0.226 vs 0.000) — model Exp B memang lebih "berani" menandai kelas
  ini. Tapi precision anjlok (Yellowish 0.019 vs 0.188; Dead 0.0006 vs 0.000), sehingga F1 dan AP50
  tetap kalah jauh dari baseline. Pola ini adalah efek samping klasik dari augmentasi kelas minoritas
  yang agresif: model bergeser jadi *trigger-happy* ke arah kelas tersebut, bukan belajar membedakan
  ciri visualnya secara akurat.
- **Mismanaged** — satu-satunya kelas dengan keunggulan Exp B yang terukur secara internal (+3.4pp
  AP50) — tapi setelah bug taksonomi (`Grass`→`Mismanaged`) diperbaiki dan kelas ini akhirnya bisa
  diuji ke ground truth eksternal, terungkap **KEDUA model gagal total** (AP50 ~0.000005–0.000014,
  F1 ~0). "Keunggulan" internal Exp B untuk kelas ini terbukti sepenuhnya ilusi val-leakage —
  bukan cuma "belum terverifikasi", tapi sudah terverifikasi TIDAK ADA.

**Kesimpulan:** tidak ada satupun kelas (dari 5) yang menunjukkan pipeline sintetis unggul secara
*kualitas deteksi keseluruhan* (F1/AP50) pada data independen. Yang berubah adalah *trade-off*
precision-recall untuk kelas target sintesis (recall naik, precision jatuh lebih dalam) — bukan
akurasi deteksi yang membaik. Untuk Mismanaged khususnya, tidak ada trade-off yang berarti —
dua-duanya sama-sama tidak berguna secara praktis.

---

## 3c. Apakah Ini Overfitting Biasa (Epoch Terlalu Banyak)?

Dicek langsung dengan sweep checkpoint per-epoch (`epoch10/30/50/70/90/best.pt`), dievaluasi ke
`palm_validation` (eksternal, independen) untuk KEDUA eksperimen:

| Epoch | Exp A mAP50 (eksternal) | Exp B mAP50 (eksternal) |
|---|---:|---:|
| 10 | 0.308 | 0.180 |
| 30 | 0.261 | 0.163 |
| 50 | 0.239 | 0.126 |
| 70 | 0.287 | 0.156 |
| 90 | 0.272 | 0.095 |
| 100 (best) | 0.269 | 0.088 |

**Bukan overfitting klasik** (train/val internal loss tidak divergen — val loss internal turun monoton
sampai epoch 100 di kedua eksperimen; `patience=20` tidak pernah terpicu). Tapi ADA pola nyata:
generalisasi ke data eksternal menurun seiring epoch bertambah, jauh lebih tajam di Exp B (turun ~51%
dari epoch 10 ke 100) dibanding Exp A (turun ~13%, dan itu pun fluktuatif/noise, bukan tren konsisten).

**Interpretasi:** ini bentuk "overfitting terhadap shortcut/artefak", bukan overfitting terhadap noise
acak. Model secara progresif makin bergantung pada pola statistik yang cuma ada di data
training/val-internal (diduga artefak Stable Diffusion di gambar sintetis) — performa internal naik
terus, tapi performa dunia nyata malah turun. Ini bukti kuantitatif TAMBAHAN untuk hipotesis shortcut
learning, dan sekaligus menunjukkan bahwa memperpendek training (early stopping lebih agresif) hanya
MERINGANKAN masalah, bukan menyelesaikannya — di epoch manapun, Exp B tetap kalah jauh dari Exp A,
dan tetap jauh dari klaim performa internal.

---

---

## 3d. KONFIRMASI KEDUA — Exp A2 vs Exp B2 (val bersama, bebas leakage kembaran, replikasi split Thapa et al.)

Ablasi kedua yang independen dari yang pertama: **Exp A2** (train = 1803 original penuh) vs
**Exp B2** (train = 1803 + 1713 sintetis), **val SAMA PERSIS untuk keduanya** (`val/`, 500 gambar,
0% overlap dengan sumber sintetis manapun — bebas dari mekanisme leakage kembaran di Section 3c/
`finding_near_duplicate_leakage.md`). Ini juga replikasi persis split 1803/500 milik Thapa et al.

### Internal (val bersama, bebas leakage kembaran)

| Experiment | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| **Exp A2** | 0.99496 | 0.98227 | 0.99710 | 0.99703 |
| **Exp B2** | 0.99496 | 0.98244 | 0.99597 | 0.99681 |
| Δ (B2 − A2) | **0.00000** | +0.00017 | −0.00113 | −0.00022 |

**Temuan penting:** setelah leakage kembaran dihilangkan, selisih mAP50 Exp A vs Exp B yang dulu
+0.68pp (Section 3a) **hilang total** — Exp A2 dan Exp B2 identik sampai 5 desimal (0.99496 =
0.99496). Ini konfirmasi langsung: keunggulan tipis Exp B di eksperimen pertama memang murni artefak
leakage kembaran asli-sintetis, bukan bukti model belajar lebih baik dari data sintetis.

### Eksternal (Site 1, 5 kelas penuh termasuk Mismanaged yang sudah diperbaiki)

| Experiment | Avg mAP50 (5 kelas) | Dead AP50 | Mismanaged AP50 | Yellowish AP50 | Healthy AP50 | Smallish AP50 |
|---|---:|---:|---:|---:|---:|---:|
| **Exp A2** | **0.2150** | 0.00009 | 0.00010 | 0.0903 | **0.8952** | 0.0895 |
| **Exp B2** | 0.1003 | 0.00002 | 0.0000004 | 0.0114 | 0.4651 | 0.0248 |
| Δ (B2 − A2) | **−0.1147** | −0.00007 | −0.00010 | −0.0789 | **−0.4301** | −0.0647 |

**Exp A2 (TANPA sintetis) kembali mengungguli Exp B2 (DENGAN sintetis) di SEMUA kelas** — mAP50
eksternal lebih dari **2× lipat** (0.215 vs 0.100). Bahkan Mismanaged (kelas paling banyak
diaugmentasi) tetap gagal total di kedua model, konsisten dengan Exp A/B (v1).

### Kenapa Ablasi Kedua Ini Penting

Exp A vs Exp B (v1, Section 3a-3c) memakai split random-shuffle murni. Exp A2 vs Exp B2 memakai
split yang sama sekali berbeda (replikasi Thapa et al., val fixed terpisah dari awal). **Kesimpulan
yang sama muncul di dua metodologi split yang independen** — synthetic augmentation tidak terbukti
membantu, dan konsisten merusak generalisasi ke data eksternal, di kedua desain eksperimen. Ini
memperkuat robustness temuan: bukan artefak kebetulan dari satu cara split tertentu.

| Ringkasan mAP50 eksternal | Baseline (tanpa sintetis) | +Sintetis | Rasio |
|---|---:|---:|---:|
| Ablasi 1 (random-shuffle split) | 0.269 (4 kelas)* / 0.215 (5 kelas) | 0.088 (4 kelas)* / 0.070 (5 kelas) | ~3.1× |
| Ablasi 2 (split ala-Thapa, val bersama) | 0.215 | 0.100 | ~2.1× |

*angka 4-kelas dari sebelum bug Mismanaged diperbaiki, dipertahankan untuk transparansi riwayat analisis.

---

## Taksonomi Catatan Penting (SUDAH DIPERBAIKI)

Kategori COCO sumber `palm_validation` (`coco/annotations/instances_train2017.json`) awalnya
tercatat sebagai: `Dead, Healthy, Grass, Small, Yellow` — sekilas terlihat seperti tidak ada kelas
setara "Mismanaged". Namun setelah dicocokkan dengan Table 1 Zheng et al. (2021) untuk Site 1,
ditemukan bahwa **kategori "Grass" (id=3, 319 instance) itu SEBENARNYA "Mismanaged"** yang salah
nama — jumlahnya cocok persis (319 = 319) dengan kolom Mismanaged Table 1 Zheng.

Script konversi original (`convert_coco_to_yolo` di `coba.ipynb`) secara keliru meng-*skip*
category_id=3 ("skip Grass dan yang lain"), sehingga Mismanaged tidak pernah ikut tervalidasi
sejak awal analisis. Bug ini sudah diperbaiki lewat `fix_mismanaged_labels.py` (memetakan
category_id 3 → class_id 2 Mismanaged), dan seluruh tabel di atas (3b, P/R/F1, per-class deep dive)
sudah memakai angka yang benar. Lihat `expA_external_metrics_fixed.json` dan
`expB_external_metrics_fixed.json` untuk data mentahnya.
