"""
MOPAD-YOLO | Bounding Box Visualizer
Jerome Maxcellino Budianto - BINUS University

Cara pakai:
    python scripts/visualize_bbox.py --images_dir <folder_images> --labels_dir <folder_labels>

Contoh:
    python scripts/visualize_bbox.py --images_dir data/palm_validation/images/val --labels_dir data/palm_validation/labels/val

Navigasi:
    → / D       : Next image
    ← / A       : Previous image
    R           : Random image
    S           : Save screenshot ke folder 'data/bbox_output/'
    Q / ESC     : Quit
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
import random
import os

# ── Class config ──────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "Dead",
    1: "Healthy",
    2: "Mismanaged",
    3: "Smallish",
    4: "Yellowish",
}

# BGR colors per class
CLASS_COLORS = {
    0: (0,   0,   220),   # Dead       → merah
    1: (0,   200,  60),   # Healthy    → hijau
    2: (0,   165, 255),   # Mismanaged → oranye
    3: (255, 180,   0),   # Smallish   → biru muda
    4: (0,   220, 220),   # Yellowish  → kuning
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_labels(label_path: Path):
    """Return list of (class_id, cx, cy, w, h) in normalized coords."""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            boxes.append((cid, cx, cy, bw, bh))
    return boxes


def draw_boxes(img: np.ndarray, boxes: list) -> np.ndarray:
    """Draw bounding boxes + labels onto image."""
    h, w = img.shape[:2]
    overlay = img.copy()

    for (cid, cx, cy, bw, bh) in boxes:
        color = CLASS_COLORS.get(cid, (200, 200, 200))
        name  = CLASS_NAMES.get(cid, f"cls{cid}")

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        # Semi-transparent fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # Solid border
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label background
        label_text = name
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        lx1, ly1 = x1, max(y1 - th - baseline - 4, 0)
        lx2, ly2 = x1 + tw + 6, y1
        cv2.rectangle(img, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(img, label_text, (lx1 + 3, ly2 - baseline),
                    font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Blend overlay (transparency on fill)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    return img


def build_info_bar(img: np.ndarray, filename: str, boxes: list, idx: int, total: int) -> np.ndarray:
    """Append a dark info bar at the bottom of the image."""
    bar_h = 36
    bar   = np.zeros((bar_h, img.shape[1], 3), dtype=np.uint8)
    bar[:] = (30, 30, 30)

    # Count per class
    counts = {}
    for (cid, *_) in boxes:
        counts[cid] = counts.get(cid, 0) + 1
    count_str = "  |  ".join(f"{CLASS_NAMES.get(k,'?')}: {v}" for k, v in sorted(counts.items()))

    info = f"[{idx+1}/{total}]  {filename}   —   {count_str if count_str else 'No annotations'}"
    cv2.putText(bar, info, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def show_legend(img: np.ndarray) -> np.ndarray:
    """Overlay a small legend in the top-right corner."""
    padding = 8
    box_size = 14
    line_h   = 22
    font     = cv2.FONT_HERSHEY_SIMPLEX
    fscale   = 0.45
    thickness = 1

    entries  = [(v, CLASS_COLORS[k]) for k, v in sorted(CLASS_NAMES.items())]
    leg_w    = 130
    leg_h    = padding * 2 + line_h * len(entries)

    x_off = img.shape[1] - leg_w - 10
    y_off = 10

    # Background
    cv2.rectangle(img, (x_off - padding, y_off - padding),
                  (x_off + leg_w, y_off + leg_h), (30, 30, 30), -1)

    for i, (name, color) in enumerate(entries):
        y = y_off + i * line_h + padding
        cv2.rectangle(img, (x_off, y), (x_off + box_size, y + box_size), color, -1)
        cv2.putText(img, name, (x_off + box_size + 6, y + box_size - 2),
                    font, fscale, (230, 230, 230), thickness, cv2.LINE_AA)
    return img


# ── Main ──────────────────────────────────────────────────────────────────────
def main(images_dir: str, labels_dir: str, save_dir: str = "bbox_output"):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    save_path  = Path(save_dir)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in exts])

    if not image_files:
        print(f"❌ Tidak ada gambar di: {images_dir}")
        return

    print(f"✅ {len(image_files)} gambar ditemukan.")
    print("─" * 50)
    print("  → / D  : Next     ← / A  : Previous")
    print("  R      : Random   S      : Save screenshot")
    print("  Q/ESC  : Quit")
    print("─" * 50)

    idx = 0
    while True:
        img_path   = image_files[idx]
        label_path = labels_dir / (img_path.stem + ".txt")

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"⚠️  Tidak bisa baca: {img_path.name}")
            idx = (idx + 1) % len(image_files)
            continue

        boxes = load_labels(label_path)
        img   = draw_boxes(img, boxes)
        img   = show_legend(img)
        img   = build_info_bar(img, img_path.name, boxes, idx, len(image_files))

        # Resize for display (max 1280px wide)
        max_w = 1280
        if img.shape[1] > max_w:
            scale = max_w / img.shape[1]
            img   = cv2.resize(img, (max_w, int(img.shape[0] * scale)))

        cv2.imshow("MOPAD-YOLO | BBox Checker", img)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord('q'), 27):          # Q / ESC → quit
            break
        elif key in (ord('d'), 83, 3):     # D / → → next
            idx = (idx + 1) % len(image_files)
        elif key in (ord('a'), 81, 2):     # A / ← → prev
            idx = (idx - 1) % len(image_files)
        elif key == ord('r'):              # R → random
            idx = random.randint(0, len(image_files) - 1)
        elif key == ord('s'):              # S → save
            save_path.mkdir(exist_ok=True)
            out_file = save_path / img_path.name
            cv2.imwrite(str(out_file), img)
            print(f"💾 Saved → {out_file}")

    cv2.destroyAllWindows()
    print("👋 Selesai.")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MOPAD-YOLO BBox Visualizer")
    parser.add_argument("--images_dir", type=str,
                        default="data/palm_validation/images/val",
                        help="Folder gambar (jpg/png)")
    parser.add_argument("--labels_dir", type=str,
                        default="data/palm_validation/labels/val",
                        help="Folder label YOLO (.txt)")
    parser.add_argument("--save_dir",   type=str,
                        default="data/bbox_output",
                        help="Folder output screenshot (tekan S)")
    args = parser.parse_args()

    main(args.images_dir, args.labels_dir, args.save_dir)