"""
Membuat notebook hasil_eksperimen.ipynb yang me-load dan menampilkan semua hasil eksperimen
(training curves, confusion matrix, tabel metrik) dari file yang sudah dihasilkan sebelumnya.
Notebook ini dieksekusi otomatis di akhir script supaya output-nya sudah tersimpan saat dibuka.

Catatan: tidak memakai pandas karena diblokir Application Control policy di mesin ini
(DLL load failed). Semua tabel dibaca/ditampilkan pakai csv + dict bawaan Python.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Hasil Eksperimen: MOPAD-YOLO Synthetic Augmentation Ablation

Notebook ini memuat dan menampilkan hasil dari empat run training (Exp A, Exp B, Exp A2, Exp B2)
beserta evaluasi internal dan eksternal. Semua angka dibaca langsung dari file hasil training
(`results.csv`, file JSON metrik, dan gambar confusion matrix) yang sudah dihasilkan sebelumnya
di folder `runs/`.""")

code("""import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import HTML, Image, display

BASE = Path("C:/research/yolo_format_2")
plt.rcParams["figure.dpi"] = 110


def show_table(headers, rows):
    html = "<table><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"
    for row in rows:
        html += "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    html += "</table>"
    display(HTML(html))


def read_results_csv(run_name):
    path = BASE / "runs" / run_name / "results.csv"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = [{k.strip(): v for k, v in row.items()} for row in reader]
    return rows""")

md("""## 1. Distribusi Kelas Sebelum dan Sesudah Augmentasi Sintetis

Sumber: `data/train/labels/` (original) dan `data/Output_Batches/*/synth_labels/` (sintetis).""")

code("""before = {"Dead": 234, "Healthy": 89958, "Mismanaged": 431, "Smallish": 26644, "Yellowish": 1473}
after_added = {"Dead": 8292, "Healthy": 65760, "Mismanaged": 8371, "Smallish": 21080, "Yellowish": 9575}
after = {k: before[k] + after_added[k] for k in before}

show_table(
    ["Class", "Before (original only)", "After (+synthetic)"],
    [[k, before[k], after[k]] for k in before],
)""")

code("""labels = list(before.keys())
x = range(len(labels))
w = 0.35

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar([i - w / 2 for i in x], [before[k] for k in labels], width=w, label="Before (original only)")
ax.bar([i + w / 2 for i in x], [after[k] for k in labels], width=w, label="After (+synthetic)")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Jumlah box")
ax.set_yscale("log")
ax.set_title("Distribusi box per kelas: sebelum vs sesudah augmentasi sintetis")
ax.legend()
plt.tight_layout()
plt.show()""")

md("""## 2. Training Curves — Eksperimen 1 (random-shuffle split)

Exp A: baseline, data original saja (1803 gambar, split 85/15).
Exp B: +sintetis (3516 gambar, split 85/15).""")

code("""rows_a = read_results_csv("mopad_yolov8m_baseline")
rows_b = read_results_csv("mopad_yolov8m")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot([int(r["epoch"]) for r in rows_a], [float(r["metrics/mAP50(B)"]) for r in rows_a], label="Exp A (baseline)")
axes[0].plot([int(r["epoch"]) for r in rows_b], [float(r["metrics/mAP50(B)"]) for r in rows_b], label="Exp B (+synthetic)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("mAP50 (internal val)")
axes[0].set_title("mAP50 internal per epoch")
axes[0].legend()

axes[1].plot([int(r["epoch"]) for r in rows_a], [float(r["val/box_loss"]) for r in rows_a], label="Exp A (baseline)")
axes[1].plot([int(r["epoch"]) for r in rows_b], [float(r["val/box_loss"]) for r in rows_b], label="Exp B (+synthetic)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("val/box_loss")
axes[1].set_title("Val box loss per epoch")
axes[1].legend()

plt.tight_layout()
plt.show()""")

md("""## 3. Training Curves — Eksperimen 2 (val fixed, replikasi split Thapa et al.)

Exp A2: training penuh 1803 gambar original, val = 500 gambar fixed.
Exp B2: training 1803+1713 sintetis = 3516 gambar, val SAMA dengan Exp A2.""")

code("""rows_a2 = read_results_csv("mopad_yolov8m_A2")
rows_b2 = read_results_csv("mopad_yolov8m_B2")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot([int(r["epoch"]) for r in rows_a2], [float(r["metrics/mAP50(B)"]) for r in rows_a2], label="Exp A2 (baseline)")
axes[0].plot([int(r["epoch"]) for r in rows_b2], [float(r["metrics/mAP50(B)"]) for r in rows_b2], label="Exp B2 (+synthetic)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("mAP50 (val fixed, 500 gambar)")
axes[0].set_title("mAP50 internal per epoch (val bersama)")
axes[0].legend()

axes[1].plot([int(r["epoch"]) for r in rows_a2], [float(r["val/box_loss"]) for r in rows_a2], label="Exp A2 (baseline)")
axes[1].plot([int(r["epoch"]) for r in rows_b2], [float(r["val/box_loss"]) for r in rows_b2], label="Exp B2 (+synthetic)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("val/box_loss")
axes[1].set_title("Val box loss per epoch")
axes[1].legend()

plt.tight_layout()
plt.show()

print("Exp B2 berhenti di epoch", rows_b2[-1]["epoch"], "(early stopping, patience=20)")""")

md("""## 4. Confusion Matrix (Normalized)

Diambil dari validasi internal masing-masing run.""")

code("""paths = {
    "Exp A": BASE / "runs/mopad_yolov8m_baseline/confusion_matrix_normalized.png",
    "Exp B": BASE / "runs/mopad_yolov8m/confusion_matrix_normalized.png",
    "Exp A2": BASE / "runs/mopad_yolov8m_A2/confusion_matrix_normalized.png",
    "Exp B2": BASE / "runs/mopad_yolov8m_B2/confusion_matrix_normalized.png",
}

for name, p in paths.items():
    print(name)
    if p.exists():
        display(Image(filename=str(p), width=420))
    else:
        print("  file tidak ditemukan:", p)""")

md("""## 5. Ringkasan Validasi Eksternal (Site 1, 828 gambar)

Angka dari file JSON hasil `extract_metrics.py`, dengan label Mismanaged yang sudah diperbaiki
(lihat `fix_mismanaged_labels.py`).""")

code("""def load_json(name):
    with open(BASE / "results" / "metrics" / f"{name}.json") as f:
        return json.load(f)

runs_external = {
    "Exp A": "expA_external",
    "Exp B": "expB_external",
    "Exp A2": "expA2_external",
    "Exp B2": "expB2_external",
}

class_names = ["Dead", "Healthy", "Mismanaged", "Smallish", "Yellowish"]
headers = ["Experiment", "mAP50", "mAP50-95"] + [f"{c} AP50" for c in class_names]
table_rows = []
ext_map50 = {}

for label, fname in runs_external.items():
    d = load_json(fname)
    ext_map50[label] = d["overall"]["map50"]
    row = [label, round(d["overall"]["map50"], 4), round(d["overall"]["map50_95"], 4)]
    for cname in class_names:
        cval = d["per_class"].get(cname)
        row.append(round(cval["ap50"], 6) if cval else "-")
    table_rows.append(row)

show_table(headers, table_rows)""")

code("""names = list(ext_map50.keys())
values = [ext_map50[n] for n in names]
colors = ["#4C72B0", "#DD8452", "#4C72B0", "#DD8452"]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(names, values, color=colors)
ax.set_ylabel("mAP50 (eksternal, Site 1)")
ax.set_title("mAP50 eksternal per eksperimen")
plt.tight_layout()
plt.show()""")

md("""## 6. Epoch-Sweep: Performa Eksternal Sepanjang Training

Checkpoint Exp A dan Exp B (v1) pada epoch 10/30/50/70/90/best, dievaluasi ke data eksternal
Site 1 (label Mismanaged sudah diperbaiki).""")

code("""with open(BASE / "results" / "metrics" / "epoch_sweep_external.json") as f:
    sweep = json.load(f)

fig, ax = plt.subplots(figsize=(7, 4.5))
for exp_name, epochs in sweep.items():
    xs = sorted(int(e) for e in epochs)
    ys = [epochs[str(e)]["map50"] for e in xs]
    ax.plot(xs, ys, marker="o", label=exp_name)

ax.set_xlabel("Epoch")
ax.set_ylabel("mAP50 (eksternal, Site 1)")
ax.set_title("Performa eksternal sepanjang training")
ax.legend()
plt.tight_layout()
plt.show()

all_epochs = sorted({int(e) for epochs in sweep.values() for e in epochs})
headers = ["Epoch"] + list(sweep.keys())
rows = [[e] + [round(sweep[name][str(e)]["map50"], 4) for name in sweep] for e in all_epochs]
show_table(headers, rows)""")

md("""## 7. Ringkasan Akhir

| | Internal (leaky) | Eksternal (Site 1, independen) |
|---|---:|---:|
| Exp A (baseline) | 0.9876 | 0.2151 |
| Exp B (+sintetis) | 0.9944 | 0.0700 |
| Exp A2 (baseline, val fixed) | 0.9950 | 0.2150 |
| Exp B2 (+sintetis, val fixed) | 0.9950 | 0.1003 |

Baseline tanpa data sintetis konsisten unggul di validasi eksternal pada kedua desain eksperimen,
meskipun performa internal antar keduanya nyaris tidak berbeda (atau sedikit lebih tinggi untuk
varian +sintetis pada Eksperimen 1, yang diduga disebabkan oleh leakage antara gambar asli dan
turunan sintetisnya -- lihat `docs/finding_near_duplicate_leakage.md`).""")

nb["cells"] = cells

out_path = "C:/research/yolo_format_2/notebooks/hasil_eksperimen.ipynb"

from nbclient import NotebookClient

client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "C:/research/yolo_format_2"}})
client.execute()

with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook dieksekusi dan ditulis ke {out_path}")
