# Table 1 — Dataset Distribution Before/After Synthetic Augmentation

Box-level instance counts, computed directly from label files (bukan hasil approksimasi).

Sumber:
- **Before**: `train/labels/` (1803 gambar asli, `scan_original()` — semua box dihitung, termasuk yang bukan kelas dominan gambar).
- **Synthetic**: `Output_Batches/Batch_0_Dead`, `Batch_2_Mismanaged`, `Batch_4_Yellowish` (`synth_labels/`, 1713 gambar, hasil inpainting) — dihitung langsung dari sumbernya, BUKAN dari folder `MOPAD_YOLO/` (lihat catatan drift di bawah).
- **After**: Before + Synthetic (= komposisi persis yang dipakai `mopad_pipeline.ipynb` saat membangun `MOPAD_YOLO/` — 1803 + 1713 = 3516 gambar, sesuai log pipeline: `Total : 3516 gambar (orig=1803, syn=1713)`).

| Class | Before (n boxes) | Before (%) | Synthetic added (n boxes) | After (n boxes) | After (%) | Δ multiplier |
|---|---:|---:|---:|---:|---:|---:|
| Dead | 234 | 0.20% | 8,292 | 8,526 | 3.65% | **36.4×** |
| Healthy | 89,958 | 75.12% | 65,760 | 155,718 | 66.72% | 1.7× |
| Mismanaged | 431 | 0.36% | 8,371 | 8,802 | 3.77% | **20.4×** |
| Smallish | 26,644 | 22.25% | 21,080 | 47,724 | 20.44% | 1.8× |
| Yellowish | 1,473 | 1.23% | 9,575 | 11,048 | 4.73% | **7.5×** |
| **Total boxes** | **119,740** | 100% | **113,078** | **232,818** | 100% | 1.9× |
| **Total images** | **1,803** | — | **1,713** | **3,516** | — | 1.95× |

**Observasi kunci:**
- Sebelum augmentasi, `Dead` dan `Mismanaged` masing-masing hanya 0.2–0.4% dari seluruh box — dan tidak pernah menjadi kelas dominan di satu gambar pun (lihat `tesi.ipynb`: 0 gambar dengan Mismanaged/Yellowish sebagai kelas mayoritas).
- Pipeline sintetis menaikkan proporsi tiga kelas minoritas dari total 1.8% → 12.2% dari seluruh box, dengan Dead naik 36× lipat secara absolut.
- `Healthy` dan `Smallish` juga ikut bertambah (bukan cuma kelas target) karena satu gambar sintetis tetap membawa box kelas lain yang tidak diubah (hanya box `Healthy` terpilih yang di-inpaint dan di-relabel; box lain di gambar yang sama tetap apa adanya).

**Catatan drift folder (transparansi metodologis):**
Folder kerja `MOPAD_YOLO/val/images` saat ini berisi 702 gambar, bukan 527 seperti yang dilaporkan `mopad_pipeline.ipynb` saat pipeline pertama kali dijalankan (dan yang dipakai `train.ipynb` untuk mencatat mAP50=0.994 di setiap epoch). Ada 175 gambar tambahan (102 bernama seperti file asli + 73 bernama `syn_*`) yang masuk ke folder `val/` belakangan (timestamp Juli 2026, jauh setelah training selesai April 2026) — kemungkinan besar dari eksplorasi/testing lanjutan, bukan bagian dari proses training resmi. Table 1 di atas dihitung dari sumber statis (`train/labels/` dan `Output_Batches/`) yang TIDAK terpengaruh drift ini, sehingga angkanya merepresentasikan komposisi dataset yang benar-benar dipakai saat training Exp B berlangsung.
