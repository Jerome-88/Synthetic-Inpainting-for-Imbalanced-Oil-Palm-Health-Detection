# Temuan: Leakage "Kembaran Asli-Sintetis" pada Split Random-Shuffle

**Status: temuan orisinal dari penelitian ini** — belum pernah dibahas di Zheng et al. (2021) maupun
Thapa et al. (2025), karena mekanisme ini spesifik ke pipeline synthetic-inpainting-augmentation
(kedua paper rujukan tidak menggunakan data sintetis).

## Masalahnya

Pipeline sintetis kita (`tesi.ipynb` → `generate_isolated_batches`) membuat **turunan** dari sebagian
foto asli: tiap foto original yang dipakai sebagai sumber tetap ada apa adanya di dataset, DAN sebuah
foto baru (versi inpainting) juga ditambahkan sebagai entri terpisah. Background kedua foto ini
**identik byte-per-byte** di luar area yang di-inpaint (mask + soft-edge blur).

Ketika dataset digabung (original + sintetis) lalu displit train/val dengan **random shuffle murni**
(`mopad_pipeline.ipynb`, `merge_split()` — satu `rng.shuffle()` atas seluruh item tanpa memperhatikan
relasi asli-turunan), tidak ada mekanisme yang menjaga pasangan (foto asli, turunan sintetisnya) tetap
di sisi split yang sama. Akibatnya foto asli bisa masuk train sementara turunan sintetisnya masuk val,
atau sebaliknya.

## Bukti Empiris

Dicek langsung di `MOPAD_YOLO/train` vs `MOPAD_YOLO/val` (split yang dipakai Exp B v1):

| | Jumlah |
|---|---:|
| Total gambar sintetis di seluruh dataset | 1,786 |
| Sintetis di TRAIN, tapi foto ASLI sumbernya ada di VAL | 286 |
| Sintetis di VAL, tapi foto ASLI sumbernya ada di TRAIN | 280 |
| **Total kasus bocor** | **566 (31.7% dari seluruh gambar sintetis)** |

## Kenapa Ini Beda (dan Berpotensi Lebih Parah) dari Leakage Tile-Bertetangga

Leakage tile-bertetangga (spatial adjacency) yang dibahas di awal PRD itu soal KEMIRIPAN konten
(overlap parsial antar crop yang berdekatan). Leakage kembaran asli-sintetis ini soal **IDENTITAS**
konten — background di luar mask 100% sama, piksel demi piksel. Kalau model menghafal fitur
background yang unik dari satu foto (misal pola tanah, bayangan pohon tetangga, artefak kamera) saat
training, ia bisa "mengenali" foto itu lagi saat validasi — bukan karena berhasil generalisasi
mendeteksi pohon sakit, tapi karena mengenali konteks yang pernah dilihat.

## Implikasi

1. **Mekanisme ini HANYA mungkin terjadi di Exp B** (dan varian +sintetis lainnya) — Exp A tidak
   memiliki gambar sintetis sama sekali, sehingga sama sekali tidak mungkin mengalami leakage jenis
   ini. Ini memberi penjelasan konkret untuk pertanyaan "kenapa mAP50 internal Exp B (0.9944) sedikit
   lebih tinggi dari Exp A (0.9876)?" — kemungkinan besar sebagian (atau seluruh) selisih 0.68pp itu
   adalah artefak leakage ini, bukan bukti pipeline sintetis benar-benar membantu.
2. **Val split khusus untuk Exp B (v1) tidak bisa dipakai untuk klaim performa yang credible** —
   berlaku baik untuk overall metric maupun per-class metric.
3. **Solusi untuk Exp A2/B2**: pakai val eksternal-terhadap-training-pool yang FIXED (`val/`, 500
   gambar) yang sudah diverifikasi 0% overlap dengan sumber sintetis manapun — sehingga val ini bebas
   dari mekanisme leakage ini (meski mungkin masih rentan terhadap leakage tile-bertetangga biasa,
   karena berasal dari blok spasial yang sama dengan train — lihat catatan Section 3 di
   `IMPLEMENTATION_REPORT.md`).

## Cara Verifikasi (kalau perlu direplikasi/reviewer minta bukti)

Skrip verifikasi (dijalankan ad-hoc, logikanya):
1. Untuk tiap file `syn_<counter>-<stem>.ext` di `MOPAD_YOLO/train/images` dan `MOPAD_YOLO/val/images`,
   lepas prefix `syn_<counter>-` untuk mendapat `stem` foto asli sumbernya.
2. Cek apakah `stem` tersebut ada sebagai file non-sintetis (`<stem>.jpg`) di sisi split yang BERLAWANAN.
3. Hitung berapa banyak kasus match — itulah jumlah leakage.

Ini murni soal manajemen split, bukan soal kualitas data sintetisnya sendiri — bisa diperbaiki di masa
depan dengan cara memastikan pasangan (asli, sintetis) selalu ditempatkan di sisi split yang sama
(grouped split), alih-alih random shuffle murni atas seluruh item independen.
