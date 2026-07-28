# Table 4 — Contextual Comparison with Zheng et al. (2021)

**PENTING (wajib ditulis eksplisit di paper, sesuai PRD Section 4):** Zheng et al. melaporkan F1-score
pada *test region* yang terpisah secara geografis dari data training mereka (independent geographic
split). Kolom "F1 (independent test)" MOPAD-YOLO di bawah adalah F1 dari evaluasi kami di
`palm_validation` — dataset dari sumber anotator berbeda, sehingga levelnya sebanding secara **konsep**
(sama-sama "independent test"), namun **bukan test set yang sama** dan **bukan protokol split yang
identik**. Ini adalah perbandingan kontekstual, bukan head-to-head yang ketat.

| Class | Zheng et al. F1 (independent geographic test) | MOPAD-YOLO Exp A F1 (independent annotator test) | MOPAD-YOLO Exp B F1 (independent annotator test) |
|---|---:|---:|---:|
| Dead | 55.28% | 0.00% | 0.12% |
| Mismanaged | 51.76% | **0.00%** | **0.08%** |
| Yellowish | 88.92% | 18.83% | 3.62% |
| Healthy | 91.10% | 87.42% | 47.00% |
| Smallish | 77.06% | 19.39% | 9.43% |

**Catatan penting soal Mismanaged (update):** kategori ini awalnya dikira tidak punya ground truth
eksternal sama sekali (bug konversi COCO, "Grass" seharusnya "Mismanaged" — sudah diperbaiki, lihat
Table 3). Setelah diperbaiki, hasilnya justru jadi kontras paling tajam di seluruh tabel ini: Zheng
et al. mencapai F1 51.76% untuk kelas ini (yang mereka sendiri sebut sebagai salah satu kelas
tersulit), sementara KEDUA varian kami (Exp A maupun Exp B) gagal total (F1 ~0%) — walaupun Exp B
justru merupakan kelas yang PALING BANYAK mendapat augmentasi sintetis (Batch_2_Mismanaged, 573
gambar). Ini penegasan kuat bahwa pendekatan data-side (sintetis) tidak berhasil mendekati apa yang
dicapai pendekatan model-side (class-balanced loss) milik Zheng et al. untuk kelas yang sama persis.

**Framing yang benar untuk paper (bukan "kami mengalahkan MOPAD"):**
Pada uji generalisasi independen, KEDUA varian MOPAD-YOLO kami (baseline maupun +synthetic) berada
jauh di bawah performa yang dilaporkan Zheng et al. di SEMUA kelas minoritas, kecuali pada kelas
`Healthy` untuk Exp A yang mendekati (87.4% vs 91.1%). Ini konsisten dengan domain-gap yang sudah
diidentifikasi di Exp C, dan menunjukkan bahwa metode class-balanced loss (pendekatan Zheng et al.,
sisi model) tampaknya menghasilkan generalisasi kelas minoritas yang jauh lebih baik dibanding
pendekatan data-side sintetis-inpainting yang kami uji di sini — sebuah temuan negatif yang tetap
bernilai ilmiah tinggi untuk dilaporkan secara jujur.

**Catatan presisi tambahan:** data eksternal kami (`palm_validation`) cocok persis dengan kolom
**"Training dataset"** Table 1 Zheng et al. untuk Site 1 (bukan kolom "Test dataset" mereka). Jadi
F1 55.28%/51.76%/dst. yang mereka laporkan berasal dari region TEST Site 1 yang terpisah geografis,
sedangkan model kami dievaluasi ke region TRAINING Site 1 (yang bagi model kami tetap sepenuhnya
independen/tak pernah dilihat). Perbedaan pool gambar spesifik ini kecil kemungkinannya mengubah
kesimpulan, tapi tetap perlu disebutkan sebagai catatan presisi metodologis.
