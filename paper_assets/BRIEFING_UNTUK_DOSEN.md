# Ringkasan Temuan — untuk Diskusi dengan Dosen Pembimbing

**Tujuan dokumen ini:** ringkasan cepat buat diskusi arah/framing paper SEBELUM mulai nulis draft
penuh. Detail teknis lengkap ada di `IMPLEMENTATION_REPORT.md` dan file lain di folder ini.

---

## 1. Pertanyaan Riset

Thapa et al. (2025, *Big Earth Data*) — paper yang pakai dataset sama persis dengan yang kita
gunakan (MOPAD dataset Site 2, 1803 gambar) — secara eksplisit mengusulkan **synthetic/GAN image
generation** sebagai cara mengatasi class imbalance, tapi **belum pernah mereka coba sendiri**.

**Pertanyaan riset kita: apakah synthetic data augmentation (via diffusion inpainting) benar-benar
membantu YOLOv8 mendeteksi kondisi kesehatan pohon sawit yang datanya timpang?**

## 2. Apa yang Sudah Dikerjakan

Dua pipa eksperimen **independen** (beda metodologi split, dijelaskan di Section 2.1), keduanya
membandingkan model **tanpa** data sintetis vs **dengan** data sintetis (hyperparameter identik),
lalu diuji ke data eksternal independen (Site 1 milik Zheng et al. — sumber dataset original,
828 gambar, tidak pernah dilihat kedua model).

### 2.1 Dua metodologi split — konkretnya apa bedanya

| | **Eksperimen 1** (v1) | **Eksperimen 2** (v2) |
|---|---|---|
| Cara split train/val | Random shuffle (seed=42) atas seluruh pool gambar | Val **fixed & terpisah** dari awal (500 gambar, replikasi persis split yang dipakai Thapa et al.), train = SEMUA sisa gambar (gak displit ulang) |
| Baseline (tanpa sintetis) | 1803 gambar → displit 85/15 jadi 1533 train / 270 val | 1803 gambar semua jadi train, val = 500 gambar fixed |
| +Sintetis | 1803+1713=3516 gambar → displit 85/15 jadi 2989 train / 527 val | 1803+1713=3516 gambar jadi train, val = 500 gambar fixed (SAMA persis dgn baseline) |
| Alasan dibuat 2 versi | v1 itu desain awal (ikuti kebiasaan umum: random split) | v2 dibuat setelah ketemu masalah: v1 punya risiko kebocoran spesifik (foto asli & turunan sintetisnya bisa kepisah ke sisi train/val berbeda — lihat detail di `finding_near_duplicate_leakage.md`). v2 pakai val yang sudah diverifikasi 0% bersinggungan dengan sumber gambar sintetis manapun, plus sekaligus jadi replikasi langsung ke baseline Thapa et al. |

**Kenapa 2 versi ini penting**: kesimpulan risetnya (sintetis tidak membantu, cenderung merusak
generalisasi) **muncul di kedua desain** — bukan hasil kebetulan dari 1 cara split tertentu.

## 3. TEMUAN UTAMA

> **Synthetic data augmentation TIDAK membantu — dan tampaknya justru MERUSAK kemampuan model
> menggeneralisasi ke data baru.**

| | Tanpa sintetis | Dengan sintetis |
|---|---:|---:|
| mAP50 eksternal — Eksperimen 1 | 0.2151 | 0.0700 |
| mAP50 eksternal — Eksperimen 2 | 0.2150 | 0.1003 |

**Catatan soal angka ini (penting, supaya gak disalahpahami sebagai multi-seed):** dua angka di
tiap kolom itu berasal dari **2 eksperimen dengan desain split berbeda** (dijelaskan di atas),
**BUKAN** dari pengulangan training dengan seed berbeda pada desain yang sama. Kami belum melakukan
pengulangan multi-seed (lihat Section 6 poin 2) — jadi variasi run-to-run dari randomness training
itu sendiri belum terukur.

Yang menarik: angka **tanpa sintetis nyaris identik** di 2 desain berbeda (0.2151 vs 0.2150) —
sangat stabil. Angka **dengan sintetis bervariasi lebih besar** (0.0700 vs 0.1003) tapi tetap
jauh di bawah baseline tanpa sintetis di kedua desain.

## 4. Soal Bug Label "Grass = Mismanaged" — apakah memengaruhi hasil?

**Ini sudah dicek eksplisit, dan jawabannya: bug ini SUDAH diperbaiki sebelum semua angka final di
atas dihitung, dan perbaikannya TIDAK mengubah hasil kelas lain sama sekali.**

Kronologi & bukti:
- Data eksternal (COCO format, dari Zheng et al. Site 1) awalnya salah nama kategori: id=3 tertulis
  "Grass", padahal jumlahnya cocok persis (319 instance) dengan kolom "Mismanaged" di Table 1 Zheng
  et al. — bukan kategori rumput/background sungguhan.
- Script konversi awal secara keliru men-*skip* kategori ini, sehingga **Mismanaged sama sekali
  tidak muncul di evaluasi awal** (bukan "dievaluasi dengan label salah", tapi "tidak dievaluasi
  sama sekali" — kelasnya absen dari ground truth).
- **Sebelum semua angka final dihitung**, bug ini diperbaiki (kategori "Grass" dipetakan ulang ke
  Mismanaged), dan seluruh evaluasi eksternal di-*rerun* dengan label yang benar.
- **Verifikasi**: dibandingkan angka AP50 kelas Dead/Healthy/Smallish/Yellowish sebelum vs sesudah
  perbaikan — hasilnya **identik sampai 6 angka desimal** di semua 4 kelas tersebut. Perbaikan bug
  ini murni **menambahkan** evaluasi untuk Mismanaged (yang sebelumnya tidak ada sama sekali),
  tanpa mengubah metrik kelas lain.
- Hasil Mismanaged setelah diperbaiki: **AP50 mendekati nol untuk KEDUA model** (dengan maupun tanpa
  sintetis) — kegagalan totalnya bukan karena label salah (labelnya sudah benar saat ini dievaluasi),
  tapi karena model memang tidak mendeteksi Mismanaged asli sama sekali.

## 5. Kenapa Ini Tetap Layak Jadi Paper (bukan "gagal")

- Menjawab pertanyaan terbuka yang eksplisit ditulis di literatur 2025 — belum pernah diuji siapapun
- Hasil terbukti robust (direplikasi di 2 desain split berbeda — lihat Section 2.1)
- Ada analisis akar penyebab: mekanisme leakage kembaran asli-sintetis, performa eksternal yang makin
  memburuk seiring epoch bertambah (indikasi shortcut learning), perbandingan ke prinsip desain
  augmentasi dari literatur (mengedit wilayah diagnostik vs non-diagnostik pada objek)
- **Bonus**: ditemukan & diperbaiki bug pelabelan data pada dataset yang sama-sama dipakai 2 paper
  published (Zheng et al. dan tidak langsung Thapa et al. — lihat Section 6 poin 4)

## 6. Usulan Framing Novelty

> *"Kami menguji rekomendasi eksplisit dari Thapa et al. (2025) — synthetic image generation untuk
> mengatasi class imbalance pada deteksi kesehatan pohon sawit — yang mereka usulkan sebagai future
> work tapi belum pernah diuji. Hasil kami menunjukkan pendekatan ini tidak terbukti meningkatkan,
> dan berpotensi menurunkan, generalisasi model ke data independen — dengan analisis mekanisme yang
> mendukung temuan tersebut."*

## 7. Yang Ingin Didiskusikan dengan Dosen

1. **Apakah framing "negative result dengan analisis mendalam" ini bisa diterima** untuk target venue
   (ICORIS/ICACSIS), atau perlu disesuaikan?
2. Apakah perlu tambahan eksperimen sebelum menulis — terutama **pengulangan multi-seed** (belum
   pernah dilakukan, lihat catatan Section 3) untuk memastikan hasil bukan kebetulan dari 1 kali run
   — atau data yang ada (2 desain split independen) sudah dianggap cukup untuk draft awal?

   **Konteks buat pertanyaan ini**: baseline (tanpa sintetis) hasilnya nyaris identik di 2 desain
   berbeda (0.2151 vs 0.2150, selisih <0.1%), tapi hasil +sintetis lebih bervariasi (0.0700 vs
   0.1003, selisih ~43%). Tanpa pengulangan seed, belum bisa dipastikan apakah variasi itu efek
   nyata dari data sintetis atau kebetulan randomness training. Meski begitu, gap ke baseline tetap
   besar di kedua kasus (baseline selalu >2x lipat lebih tinggi), jadi arah kesimpulan utama
   kemungkinan tidak berubah meski presisi angkanya belum terverifikasi lewat multi-seed.

   Opsi kalau tidak sempat menjalankan multi-seed — draft paragraf Limitation yang bisa dipakai:

   > *"Setiap konfigurasi eksperimen hanya dilatih satu kali (single seed), sehingga variasi
   > run-to-run akibat randomness training belum terukur secara langsung. Namun demikian, selisih
   > performa antara model dengan dan tanpa augmentasi sintetis (>2x lipat pada validasi eksternal,
   > konsisten pada dua desain split independen) jauh melampaui variasi yang lazim disebabkan oleh
   > randomness seed semata, sehingga kesimpulan arah temuan diyakini tetap valid. Pengulangan
   > multi-seed direkomendasikan sebagai penelitian lanjutan untuk mengukur presisi statistik dari
   > selisih ini."*
3. Struktur paper: ikuti urutan standar (Intro → Related Work → Dataset → Method → Results →
   Discussion → Conclusion), dengan Discussion jadi bagian yang paling substansial?
4. **Soal bug label "Grass = Mismanaged"**: apakah ini cukup disebut sebagai catatan/footnote di
   paper utama, atau layak dilaporkan sebagai kontribusi tersendiri (mis. dikirim sebagai errata/issue
   ke repository publik dataset MOPAD, atau disebut eksplisit sebagai temuan tambahan di Discussion)?
   Ini berpotensi jadi kontribusi kecil yang menarik karena mempengaruhi validitas evaluasi di publikasi
   lain yang memakai sumber data yang sama.

---

## Lampiran — AP50 Per Kelas, Validasi Eksternal (jaga-jaga kalau ditanya "kelas mana paling parah")

| Class | Exp A | Exp B | Exp A2 | Exp B2 |
|---|---:|---:|---:|---:|
| Dead | 0.0007 | 0.0002 | 0.0001 | 0.0000 |
| Healthy | 0.8931 | 0.3043 | 0.8952 | 0.4651 |
| Mismanaged | 0.0000 | 0.0000 | 0.0001 | 0.0000 |
| Smallish | 0.0803 | 0.0242 | 0.0895 | 0.0248 |
| Yellowish | 0.1015 | 0.0213 | 0.0903 | 0.0114 |

Mismanaged dan Dead konsisten paling buruk (nyaris nol) di keempat eksperimen — jauh lebih parah
dari Smallish/Yellowish yang setidaknya masih terdeteksi sebagian.
