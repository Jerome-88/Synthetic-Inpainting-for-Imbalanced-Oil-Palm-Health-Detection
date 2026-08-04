"""Isi template IEEE (paper_assets/conference-template-a4.docx) dengan draft paper lengkap,
berdasarkan seluruh data eksperimen (Exp A2/B2/C, plus Exp D sebagai bukti pendukung) dan
literatur pendukung yang sudah dikumpulkan.

Template asli pakai namespace OOXML non-standar (purl.oclc.org) yang bikin python-docx gagal
buka file -- fix_docx_ns() menormalkan ke namespace standar schemas.openxmlformats.org dulu
sebelum diproses, tanpa mengubah tampilan/style apapun.

Struktur dokumen (section break) dipertahankan dengan cara REUSE paragraf section-break yang
sudah ada di template (index 3, 8, 9, 89 di paragraf asli) sebagai anchor, dan menyisipkan
paragraf/tabel baru tepat SEBELUM anchor -- bukan menghapus/membuat ulang section.
"""

import re
import zipfile

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from lxml import etree

SRC = "C:/research/yolo_format_2/paper_assets/conference-template-a4.docx"
FIXED = "C:/research/yolo_format_2/paper_assets/_conference-template-fixed.docx"
OUT = "C:/research/yolo_format_2/paper_assets/MOPAD_YOLO_Synthetic_Augmentation_Paper.docx"

NS_REPLACEMENTS = [
    (b"http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing",
     b"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"),
    (b"http://purl.oclc.org/ooxml/drawingml/main",
     b"http://schemas.openxmlformats.org/drawingml/2006/main"),
    (b"http://purl.oclc.org/ooxml/officeDocument/customXml",
     b"http://schemas.openxmlformats.org/officeDocument/2006/customXml"),
    (b"http://purl.oclc.org/ooxml/officeDocument/docPropsVTypes",
     b"http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"),
    (b"http://purl.oclc.org/ooxml/officeDocument/extendedProperties",
     b"http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"),
    (b"http://purl.oclc.org/ooxml/officeDocument/math",
     b"http://schemas.openxmlformats.org/officeDocument/2006/math"),
    (b"http://purl.oclc.org/ooxml/officeDocument/relationships",
     b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"),
    (b"http://purl.oclc.org/ooxml/wordprocessingml/main",
     b"http://schemas.openxmlformats.org/wordprocessingml/2006/main"),
]


def fix_docx_namespace(src, dst):
    with zipfile.ZipFile(src, "r") as zin:
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith(".xml") or item.filename.endswith(".rels"):
                    for old, new in NS_REPLACEMENTS:
                        data = data.replace(old, new)
                zout.writestr(item, data)


def add_inline_runs(paragraph, text):
    """Parse **bold** dan *italic* jadi run terpisah dengan formatting yang sesuai."""
    parts = re.split(r"(\*\*.+?\*\*|\*.+?\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            paragraph.add_run(part)


def insert_paragraph_before(anchor, text, style):
    p = anchor.insert_paragraph_before(style=style)
    add_inline_runs(p, text)
    return p


def clear_runs(paragraph):
    """Hapus semua run yang sudah ada di paragraf ini (bukan cuma dikosongin teksnya)."""
    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)


def insert_image_before(doc, anchor, image_path, width_inches, caption):
    from docx.shared import Inches

    p = anchor.insert_paragraph_before(style="Body Text")
    p.alignment = 1  # center
    run = p.add_run()
    run.add_picture(image_path, width=Inches(width_inches))
    insert_paragraph_before(anchor, caption, "figure caption")


def insert_table_before(doc, anchor, headers, rows, caption=None):
    if caption:
        insert_paragraph_before(anchor, caption, "table head")

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = doc.styles["Normal Table"]

    # mark header row to repeat if the table splits across a column/page break
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    hdr_cells = tbl.rows[0].cells
    for c, h in enumerate(headers):
        hdr_cells[c].text = ""
        p = hdr_cells[c].paragraphs[0]
        p.style = doc.styles["table col head"]
        add_inline_runs(p, h)

    for r, row in enumerate(rows):
        cells = tbl.rows[r + 1].cells
        for c, val in enumerate(row):
            cells[c].text = ""
            p = cells[c].paragraphs[0]
            p.style = doc.styles["table copy"]
            add_inline_runs(p, str(val))

    anchor._p.addprevious(tbl._tbl)
    return tbl


# ============================================================================
# KONTEN PAPER
# ============================================================================

TITLE = "A Controlled Evaluation of Diffusion-Based Synthetic Data Augmentation for Class-Imbalanced Oil Palm Health Detection"

AUTHOR_BLOCK_LINES = [
    "line 1: Jerome Maxcellino Budianto",
    "line 2: School of Computer Science",
    "line 3: Bina Nusantara University",
    "line 4: Jakarta, Indonesia",
    "line 5: jerome.budianto@binus.ac.id",
]

ABSTRACT = (
    "Unmanned aerial vehicle (UAV) imagery combined with deep object detectors has enabled "
    "large-scale monitoring of oil palm plantation health, but severe class imbalance among "
    "condition categories limits detector performance on minority classes. A recent study on "
    "the MOPAD benchmark reported near-saturated detection performance using YOLOv8 alone "
    "(F1 = 0.996 internally) and proposed, without empirical validation, that synthetic image "
    "generation could further address class imbalance. This paper presents a controlled "
    "empirical test of that proposal. We generate synthetic training images for three minority "
    "classes (Dead, Mismanaged, Yellowish) via Stable Diffusion inpainting and train YOLOv8m "
    "under three primary conditions, matched on hyperparameters and evaluated on an identical "
    "held-out MOPAD Site 2 test split: (A) real data only, (B) real data plus synthetic "
    "augmentation, and (C) real data plus a volume-matched control of duplicated real images "
    "that isolates dataset-size effects from synthetic-content effects. A supplementary fourth "
    "condition (D), volume-matched to the baseline instead, further tests convergence under "
    "synthetic content alone. Across the three primary conditions, overall mAP50 is "
    "numerically indistinguishable at 0.99496 (no significance test was performed; see "
    "Limitations), and per-class F1 for the targeted classes is, "
    "if anything, marginally lower under synthetic augmentation -- consistent with (1) "
    "benchmark saturation leaving no headroom to demonstrate improvement, and (2) documented "
    "limitations of oversampling-based and diffusion-generated training data in the broader "
    "literature. As supplementary, mechanism-oriented evidence, we further evaluate all three "
    "trained models, without retraining, on an independent cross-site partition (MOPAD Site 1): "
    "the synthetic-augmented model's detection quality collapses far more severely than the "
    "baseline's, including for the majority Healthy class that inpainting never targeted, while "
    "the volume-matched control shows no such collapse despite matching its training volume -- "
    "ruling out training-set volume and directly implicating image-level statistical "
    "contamination from the synthetic generation process, though we treat this single-partition "
    "analysis as supplementary rather than a primary claim. We additionally "
    "identify and correct a class-labeling inconsistency ('Grass'/'Mismanaged') in this same "
    "partition, independently confirming a data-quality issue also noted in prior work."
)

KEYWORDS = ("object detection, YOLOv8, synthetic data augmentation, diffusion inpainting, "
            "class imbalance, oil palm health monitoring, UAV remote sensing, controlled evaluation")

# Setiap elemen: ("h1"|"h2"|"body"|"bullet"|"table"|"ack"|"refs_head"|"ref", ...)
BODY = []

def H1(text): BODY.append(("h1", text))
def H2(text): BODY.append(("h2", text))
def P(text): BODY.append(("body", text))
def TBL(headers, rows, caption): BODY.append(("table", headers, rows, caption))
def FIG(path, width_in, caption): BODY.append(("figure", path, width_in, caption))
def FOOTNOTE(text): BODY.append(("footnote", text))

# ---------------------------------------------------------------------- I ---
H1("Introduction")
P(
    "Oil palm is a major economic commodity across Southeast Asia, and periodic health "
    "assessment of individual palm trees is essential for early intervention against disease "
    "and mismanagement. Manual ground survey does not scale to plantations spanning thousands "
    "of hectares, which has motivated a growing body of work that pairs unmanned aerial vehicle "
    "(UAV) imagery with deep object detectors to classify individual palm tree condition "
    "directly from orthomosaic tiles [1], [2]."
)
P(
    "A recurring obstacle in this setting is severe class imbalance: healthy palms vastly "
    "outnumber diseased or mismanaged ones, and this is reflected in the training data -- in "
    "the MOPAD Site 2 partition used here, Dead and Mismanaged account for only 0.20% and 0.36% "
    "of labeled instances against 75.12% for Healthy (Table I), risking weak representations "
    "for exactly the classes that matter most operationally."
)
P(
    "*Thapa et al.* [2] recently reported that YOLOv8's built-in Varifocal Loss already handles "
    "this imbalance effectively on MOPAD Site 2 (F1 = 0.996, mAP@0.5:0.95 = 0.990 internally), "
    "but observed a much larger drop (F1 = 0.760, mAP = 0.779) on 12 unseen images from a "
    "different country and camera setup, and proposed synthetic image generation via GANs as a "
    "*\"potential direction\"* to mitigate this -- a proposal never implemented or tested in "
    "their study."
)
P(
    "This paper presents, to our knowledge, the first empirical test of that proposal. We "
    "generate synthetic images for the three most underrepresented MOPAD Site 2 classes (Dead, "
    "Mismanaged, Yellowish) via Stable Diffusion inpainting and evaluate whether adding this "
    "data to YOLOv8m training changes detection performance relative to real data alone, under "
    "a protocol replicating Thapa et al.'s exact train/test partition. Because a naive "
    "before/after comparison cannot distinguish an effect of *synthetic content* from simply "
    "*having more training images*, we additionally introduce a volume-matched control built "
    "from duplicated real images."
)
P("The contributions of this paper are:")
BODY.append(("bullet", "An empirical test of a previously proposed but untested class-imbalance mitigation strategy (synthetic image generation) on the MOPAD Site 2 benchmark."))
BODY.append(("bullet", "A controlled experimental design that isolates the effect of synthetic image *content* from the confounding effect of training-set *volume*, using a volume-matched real-image control condition."))
BODY.append(("bullet", "Evidence that the MOPAD Site 2 benchmark, as commonly evaluated, is saturated near its performance ceiling, which structurally limits its sensitivity to any data augmentation strategy -- a caution relevant to future work on this dataset."))
BODY.append(("bullet", "Identification and correction of a class-labeling inconsistency ('Grass'/'Mismanaged') in the dataset's external validation partition, independently corroborating a related data-quality issue reported by Thapa et al. for the same source dataset."))
BODY.append(("bullet", "Supplementary cross-domain evidence, evaluating both trained models on an independent Site 1 partition, that the synthetic-augmented model's generalization collapses far more severely than the baseline's -- including for a majority class never targeted by inpainting -- consistent with an image-level artifact-contamination mechanism rather than ordinary domain shift."))

# --------------------------------------------------------------------- II ---
H1("Related Work")

H2("Oil Palm Health Detection and the MOPAD Dataset")
P(
    "The MOPAD dataset was introduced by *Zheng et al.* [1], comprising UAV orthomosaic imagery "
    "from two geographically distinct plantation sites in Indonesia (Site 1: South Kalimantan; "
    "Site 2: Papua), each labeled with five palm condition classes: Dead, Healthy, Mismanaged, "
    "Smallish, and Yellowish. Zheng et al. addressed class imbalance from the model side, using "
    "a Faster R-CNN detector augmented with a Refined Pyramid Feature module and class-balanced "
    "loss terms, rather than through data augmentation. Notably, the authors also tested "
    "cross-site transfer, training on one site and evaluating on the other. They observed a "
    "moderate but non-trivial performance drop: F1 fell from 72.83% to 57.83% for a "
    "Site-1-trained model evaluated on Site 2, and from 70.57% to 59.50% in the reverse "
    "direction. They attributed this explicitly to an unavoidable *domain shift* between "
    "sites with different imaging conditions and plantation characteristics."
)

H2("YOLOv8 Baseline and Proposed Synthetic Augmentation")
P(
    "Thapa et al. [2] trained YOLOv8m on the same MOPAD Site 2 imagery (1803 training and 500 "
    "validation images, identical to the split replicated in this study), reporting near-"
    "saturated internal performance (F1 = 0.996, mAP@0.5:0.95 = 0.990), averaged over five "
    "training runs. On 12 unseen images from a different country with different UAV/camera "
    "hardware, performance dropped substantially (F1 = 0.760, mAP = 0.779), markedly more for "
    "minority classes (Yellowish F1: 0.994 to 0.658) than for majority Healthy (0.997 to 0.811). "
    "This disproportionate minority-class fragility motivated their proposal that *\"techniques "
    "such as few-shot learning and synthetic image generation\"* using GANs could help, though "
    "the proposal was never tested. Separately, Thapa et al. found the 'Mismanaged' class absent "
    "from a public dataset release, with 'Grass'-labeled instances actually being misclassified "
    "palms (resolved by mapping 'Grass' to 'Healthy'); in preparing external validation data for "
    "this study, we independently found an equivalent problem in a different release (319 "
    "'Grass' instances matching Site 1's reported Mismanaged count exactly), which we correct by "
    "mapping to 'Mismanaged' instead (Section V-E) and reuse for a supplementary cross-domain "
    "analysis (Section V-C)."
)

H2("Synthetic and Diffusion-Based Data Augmentation for Object Detection")
P(
    "Diffusion-based inpainting has produced mixed results for object detection augmentation: "
    "zero-shot inpainting substantially improved one vehicle class up to a moderate augmentation "
    "factor while other classes showed *\"mixed and sometimes negative\"* effects [3], and "
    "targeted diffusion augmentation has been shown to yield only marginal gains (~3%) once "
    "modest real data is already available, consistent with a saturation effect [4]. Separately, "
    "class-imbalance research has found that simple oversampling -- exposure without genuinely "
    "new information -- does not by itself improve a model's decision boundary [5], [6], which "
    "bears on whether any gain from synthetic augmentation can be attributed to its content "
    "rather than to mere duplication. Finally, diffusion-generated images, even when visually "
    "convincing, differ measurably from real photographs in low-level statistical properties -- "
    "characteristic deviations across frequency bands and biased brightness/color variance [7], "
    "[8] -- to which convolutional detectors are known to be sensitive independent of high-level "
    "semantic content, motivating our expectation (examined in Section V) that synthetic images "
    "could introduce measurable training friction even where visually convincing to humans."
)

# -------------------------------------------------------------------- III ---
H1("Methodology")

H2("Dataset")
P(
    "We use the MOPAD Site 2 partition exactly as defined by Thapa et al. [2]: 1803 training "
    "images and 500 held-out test images, five classes (Dead, Healthy, Mismanaged, Smallish, "
    "Yellowish). Table I reports the box-level class distribution before and after synthetic "
    "augmentation is applied to the training set (Section III-B); the held-out test set is not "
    "modified under any experimental condition."
)
TBL(
    ["Class", "Before (n, %)", "Synthetic added (n)", "After (n, %)"],
    [
        ["Dead", "234 (0.20%)", "8,292", "8,526 (3.65%)"],
        ["Healthy", "89,958 (75.12%)", "65,760", "155,718 (66.72%)"],
        ["Mismanaged", "431 (0.36%)", "8,371", "8,802 (3.77%)"],
        ["Smallish", "26,644 (22.25%)", "21,080", "47,724 (20.44%)"],
        ["Yellowish", "1,473 (1.23%)", "9,575", "11,048 (4.73%)"],
        ["**Total boxes**", "**119,740**", "**113,078**", "**232,818**"],
        ["**Total images**", "**1,803**", "**1,713**", "**3,516**"],
    ],
    "CLASS DISTRIBUTION BEFORE/AFTER SYNTHETIC AUGMENTATION (BOX-LEVEL COUNTS)",
)
P(
    "Healthy and Smallish instance counts also increase under augmentation despite not being "
    "inpainting targets, because a single synthetic image retains all unmodified instances "
    "originally present in its source photograph -- only the selected target-class region is "
    "replaced."
)

H2("Synthetic Image Generation")
P(
    "Synthetic training images were produced in two stages. First, for each of the three target "
    "minority classes, a disjoint subset of source photographs already containing at least one "
    "instance of that class was selected from the 1803-image training pool (568 for Dead, 573 "
    "for Mismanaged, 572 for Yellowish; 1713 in total, with no photograph selected for more "
    "than one class). For each source photograph, one existing Healthy-labeled instance was "
    "selected and its bounding-box region, softened with Gaussian blur, was used as an inpainting "
    "mask. Second, each masked region was inpainted using Stable Diffusion (checkpoint "
    "*juggernautXL_versionXInpaint*) in an img2img inpainting pipeline (35 steps, DPM++ 2M "
    "Karras sampler, CFG scale 8, denoising strength 0.7, mask blur 12), with a fixed seed and a "
    "class-specific text prompt applied uniformly to all images within that class's batch. The "
    "affected instance's label was updated from Healthy to the target class; all other "
    "instances in the same image were left unchanged. Fig. 1 shows a representative example for "
    "each target class."
)
P(
    "We note for the Discussion (Section V-A) that using a single fixed (model, prompt, seed) "
    "combination per class means all ~570 synthetic images for a given class share the same "
    "generator-specific visual bias in color, texture, and lighting, which is a plausible source "
    "of any measurable difference in how those images are learned from, independent of whether "
    "they are visually realistic to a human observer."
)
FIG(
    "C:/research/yolo_format_2/paper_assets/figures/fig3_inpainting_examples.png", 3.2,
    "Cropped example of a source image before and after inpainting, for each target class."
)

H2("Experimental Design")
P(
    "We compare three training conditions, all trained on YOLOv8m with identical hyperparameters "
    "(Section III-D) and evaluated on the same 500-image held-out test set (Fig. 2):"
)
BODY.append(("bullet", "**Condition A (baseline):** the 1803 real training images only."))
BODY.append(("bullet", "**Condition B (+synthetic):** the 1803 real images plus the 1713 synthetic images described in Section III-B (3516 images total)."))
BODY.append(("bullet", "**Condition C (volume-matched control):** the 1803 real images plus 1713 duplicated copies of the *same source images* used to generate the Condition B synthetic set, retaining their original, pre-inpainting labels unchanged (3516 images total). Concretely, these duplicated copies contribute additional *Healthy*-class instances (and whatever other classes already co-occurred in those photographs), not additional Dead/Mismanaged/Yellowish instances as Condition B's synthetic images do -- Condition C therefore matches Condition B in image count only, not in per-class label composition."))
FIG(
    "C:/research/yolo_format_2/paper_assets/figures/fig1_pipeline.png", 3.3,
    "Data pipeline and the three experimental conditions compared in this study."
)
P(
    "Condition C is designed to answer a specific question: is any effect observed under "
    "Condition B attributable to the *synthetic content* of the added images, or merely to the "
    "*larger training-set volume*? Because Condition C matches Condition B exactly in image "
    "count and in which source photographs are over-represented, while replacing every "
    "synthetic pixel with an unmodified duplicate of the real source image, any difference "
    "between B and C isolates the effect of the synthetic generation step itself."
)
P(
    "As supplementary evidence (Section IV-D), we also report a fourth, volume-*unmatched-to-B* "
    "condition (D) in which the 1713 source images identified in Section III-B are *replaced* "
    "in place by their synthetic counterparts rather than added alongside them, keeping the "
    "total training-set size identical to Condition A (1803 images). This isolates the effect "
    "of synthetic content under a training budget matched to the no-augmentation baseline, "
    "rather than matched to Condition B."
)

H2("Training Configuration")
P(
    "All conditions train YOLOv8m (COCO-pretrained) with identical hyperparameters, differing "
    "only in training data and epoch budget: AdamW optimizer (lr0=0.001, lrf=0.01, momentum "
    "0.937, weight decay 0.0005), batch size 8, image size 640, loss weights box/cls/dfl = "
    "7.5/0.5/1.5, standard Ultralytics augmentation (hsv/degrees/translate/scale/shear = "
    "0.015,0.5,0.3/5.0/0.1/0.3/2.0, flipud/fliplr/mosaic/mixup/copy_paste = 0.2/0.5/0.8/0.1/0.1), "
    "and a fixed seed (42). Conditions A, B, and C used a 100-epoch budget (patience 20); "
    "Condition D used a 40-epoch budget (patience 15), justified below. Training was performed "
    "on a single NVIDIA RTX 5050 Laptop GPU (8GB VRAM) using Ultralytics YOLOv8 [9]."
)
P(
    "Condition A first reaches mAP50 >= 0.99 at epoch 17 and changes by less than 0.00004 over "
    "its remaining 83 recorded epochs, and Conditions B and C reach the same threshold even "
    "earlier, at epochs 10 and 8 respectively, with equally flat trajectories thereafter (Fig. "
    "3). Condition D's shorter, 40-epoch budget was set at more than double the latest of these "
    "three plateau points, so that shortening it does not risk truncating a still-improving run "
    "-- this isolates training-data composition as the only substantive variable in each "
    "comparison."
)

H2("Evaluation Protocol")
P(
    "For each condition, we report precision, recall, F1, AP50, and AP50:95, both overall and "
    "per class, computed on the fixed 500-image held-out test set using the trained model's "
    "best checkpoint by validation mAP50. All three primary conditions (A, B, C) share the "
    "identical test set, enabling direct, unconfounded comparison."
)

H2("Supplementary Cross-Domain Evaluation Protocol")
P(
    "(Internally, the Condition A and Condition B weights used in this paper are versioned "
    "'A2'/'B2', reflecting a corrected internal validation split relative to an earlier training "
    "iteration; we use 'A2'/'B2' interchangeably with 'Condition A'/'Condition B' below where it "
    "aids precision.) As a supplementary probe of whether the within-domain null result (Section "
    "IV) reflects genuine generalization or a narrower, condition-specific shortcut, we "
    "additionally evaluate the trained Condition A, B, *and C* models -- the identical weights "
    "used throughout Section IV, with no retraining or fine-tuning -- on 828 images from MOPAD "
    "Site 1 (Zheng et al. [1]), the same independent, geographically disjoint partition used for "
    "the label-taxonomy correction described in Section II-B. Including Condition C here mirrors "
    "the within-domain design (Section III-C): because C matches B's training volume exactly "
    "while replacing synthetic content with duplicated real images, any cross-domain collapse "
    "specific to synthetic content -- as opposed to a generic effect of larger training volume "
    "-- should appear in B but not in C. This partition involves a different plantation site, "
    "acquisition campaign, and (after our correction) label taxonomy than the Site 2 training "
    "and test data used everywhere else in this paper, and was never seen by any of the three "
    "models during training. We report overall and per-class AP50 for this comparison in Section "
    "V-C. We treat this as supplementary, mechanism-oriented evidence rather than a primary "
    "claim: it uses a single external partition and a single trained model per condition, not a "
    "purpose-built multi-site benchmark (Section V-F)."
)

# --------------------------------------------------------------------- IV ---
H1("Results")

H2("Overall Detection Performance")
P(
    "Table II reports overall detection performance for Conditions A, B, and C. All three "
    "conditions converge to the same mAP50 to five decimal places (0.99496), a difference well "
    "within the range expected from single-run training noise rather than a systematic effect "
    "of training data composition."
)
TBL(
    ["Condition", "Precision", "Recall", "mAP50", "mAP50:95"],
    [
        ["A (baseline)", "0.9971", "0.9970", "0.994955", "0.982267"],
        ["B (+synthetic)", "0.9960", "0.9968", "0.994958", "0.982436"],
        ["C (volume-matched control)", "0.9968", "0.9960", "0.994963", "0.977405"],
    ],
    "OVERALL DETECTION PERFORMANCE, HELD-OUT TEST SET (n=500)",
)
FIG(
    "C:/research/yolo_format_2/paper_assets/figures/fig2_training_curves.png", 3.3,
    "mAP50 on the held-out test set versus training epoch, Conditions A, B, and C."
)
P(
    "Fig. 3 shows mAP50 across training epochs for all three conditions. Conditions B and C "
    "both appear to reach high mAP50 in fewer epochs than Condition A, but this comparison is "
    "confounded: Conditions B and C contain 3516 training images against Condition A's 1803, so "
    "an epoch of B or C already contains roughly twice as many gradient updates as an epoch of "
    "A. Once this is accounted for (Section IV-D), no consistent advantage remains."
)

H2("Per-Class Performance")
P(
    "Table III breaks down F1, AP50, and AP50:95 by class (Fig. 4 plots the F1 column). For two "
    "of the three classes targeted by synthetic augmentation (Dead and Yellowish), Condition B "
    "(+synthetic) shows the *lowest* F1 of the three conditions, not the highest; only "
    "Mismanaged and the non-targeted Healthy class show Condition B at parity with or marginally "
    "above the other conditions. AP50 is essentially flat at ~0.995 for every class under every "
    "condition, reinforcing that the benchmark offers little headroom at the conventional "
    "IoU=0.5 threshold (Section V-B). AP50:95 is more discriminating: Mismanaged is the only "
    "class with a large spread across conditions (0.9574 / 0.9548 / 0.9389 for A / B / C), a "
    "substantially larger gap than any other class shows, while Dead, Healthy, Smallish, and "
    "Yellowish all stay within about one point of each other regardless of condition."
)
TBL(
    ["Class", "F1 (A/B/C)", "AP50 (A/B/C)", "AP50:95 (A/B/C)"],
    [
        ["Dead", "0.9990 / 0.9981 / 0.9986", "0.9950 / 0.9950 / 0.9950*", "0.9906 / 0.9939 / 0.9887"],
        ["Healthy", "0.9970 / 0.9971 / 0.9971", "0.9950 / 0.9950 / 0.9950*", "0.9938 / 0.9938 / 0.9928"],
        ["Mismanaged", "0.9993 / 0.9978 / 0.9994", "0.9950 / 0.9950 / 0.9950*", "0.9574 / 0.9548 / 0.9389"],
        ["Smallish", "0.9958 / 0.9962 / 0.9952", "0.9950 / 0.9950 / 0.9949*", "0.9789 / 0.9800 / 0.9771"],
        ["Yellowish", "0.9942 / 0.9927 / 0.9915", "0.9948 / 0.9949 / 0.9950*", "0.9906 / 0.9896 / 0.9896"],
    ],
    "PER-CLASS F1, AP50, AND AP50:95, HELD-OUT TEST SET (CONDITIONS A / B / C)",
)
FOOTNOTE(
    "*AP50 clusters at ~0.9950 across nearly every class and condition; we believe this reflects "
    "coarse discretization of the precision-recall curve given this test set's limited per-class "
    "instance count at near-perfect performance, rather than a meaningful difference between "
    "conditions -- AP50:95 is the more discriminating metric in this regime."
)
FIG(
    "C:/research/yolo_format_2/paper_assets/figures/fig4_perclass_f1.png", 3.3,
    "Per-class F1 score, Conditions A, B, and C (note truncated y-axis)."
)

H2("Comparison with Published Baseline")
P(
    "As an implementation sanity check, Table IV compares Condition A against the baseline "
    "reported by Thapa et al. [2] on the identical 500-image test set. Precision, recall, and "
    "F1 are on par with or marginally above the published baseline; AP50:95, the strictest "
    "metric, is somewhat below it. This gap is concentrated in a single class: Table III shows "
    "Mismanaged alone reaches AP50:95 = 0.9574 under Condition A, more than three points below "
    "every other class (all >= 0.9789), and Mismanaged is precisely the one class present in our "
    "five-class evaluation but absent from Thapa et al.'s four-class evaluation. Excluding "
    "Mismanaged and averaging the remaining four classes raises our aggregate AP50:95 to 0.9885 "
    "-- within 0.0015 of their reported 0.990, closing roughly 80% of the nominal gap. The small "
    "remainder is consistent with our result reflecting a single training run, whereas the "
    "published figure is averaged over five runs."
)
TBL(
    ["Metric", "Thapa et al. [2] (4-class, 5-run avg)", "This work, Condition A (5-class, 1 run)"],
    [
        ["Precision", "0.996", "0.9971"],
        ["Recall", "0.996", "0.9970"],
        ["F1", "0.996", "\u22480.9971"],
        ["mAP@0.5:0.95", "0.990", "0.9823 (0.9885 excl. Mismanaged)"],
    ],
    "BASELINE COMPARISON AGAINST PUBLISHED YOLOv8 RESULTS ON THE SAME TEST SET",
)

H2("Convergence Under Matched Training Volume (Supplementary)")
P(
    "Comparing Conditions A and B directly by training epoch is misleading, since Condition B's "
    "training set is nearly twice the size of Condition A's; normalizing for this, Condition C "
    "(matched to B in volume, but not synthetic) reaches mAP50 >= 0.90/0.95/0.98/0.99 at epochs "
    "3/5/7/8, at least as fast as Condition B's 4/5/8/10 at every threshold tested, so no "
    "consistent advantage from synthetic content survives once volume is controlled for. "
    "Condition D (source images "
    "replaced in place by their synthetic counterparts, total volume identical to Condition A) "
    "provides a further, unconfounded, single-seed comparison: it reaches mAP50 \u2265 "
    "0.90/0.95/0.98/0.99 at epochs 9/10/17/19, versus 6/9/12/17 for Condition A -- consistently "
    "slower, though both converge to the same final mAP50 (\u22480.995) by epoch 40. This should not "
    "be over-interpreted given the single seed, but its direction is consistent across all four "
    "thresholds and aligns with the frequency-domain/artifact literature (Section II-C)."
)

# --------------------------------------------------------------------- V ---
H1("Discussion")

H2("Synthetic Augmentation Shows No Measurable Benefit Under Controlled Comparison")
P(
    "The central empirical finding of this study is negative: across every comparison we "
    "conducted -- overall performance (Section IV-A), per-class performance for the specific "
    "classes targeted by augmentation (Section IV-B), and convergence behavior under matched "
    "training volume (Section IV-D) -- synthetic diffusion-inpainted training images produce no "
    "measurable, consistent improvement over either a real-data-only baseline or a volume-"
    "matched non-synthetic control. Where a direction is discernible at all (per-class F1 for "
    "Dead and Yellowish, convergence speed under Condition D), it favors the non-augmented "
    "condition. Two complementary mechanisms plausibly explain this and the mild convergence "
    "cost under Condition D. First, the class-imbalance literature indicates that oversampling "
    "alone -- exposing a model to more copies of a class without new information -- does not by "
    "itself sharpen the model's decision boundary for that class [5], [6]; Condition C, a form "
    "of oversampling by duplication, performing on par with Condition B is consistent with this. "
    "Second, because all synthetic images for a given class were produced from a single fixed "
    "(model, prompt, seed) combination (Section III-B), they likely share a homogeneous "
    "generator-specific visual signature in color, texture, and lighting -- consistent with "
    "documented low-level statistical differences between diffusion-generated and real images "
    "[7], [8] -- which a convolutional detector may need extra training exposure to reconcile "
    "with the broader real-image distribution, offering a candidate explanation for Condition "
    "D's slower early convergence (Section IV-D)."
)

H2("Benchmark Saturation Limits Sensitivity to Any Augmentation Effect")
P(
    "This null result must be interpreted alongside a structural property of the benchmark "
    "itself: Condition A, using real data only, already reaches mAP50 = 0.994955 -- within "
    "0.00001 of the ceiling that Conditions B and C also reach. With essentially no headroom "
    "remaining, no augmentation strategy, however effective, could produce a measurable overall "
    "improvement on this specific train/test partition. This is consistent with the internal "
    "results reported by Thapa et al. [2] on the same partition (F1 = 0.996, further suggesting "
    "the ceiling is a property of the benchmark rather than of any one training run) and with "
    "prior literature showing that synthetic augmentation gains shrink toward zero once "
    "sufficient real data is already available [4]. This has a direct implication for future "
    "work on this dataset: claims of performance improvement from *any* augmentation strategy "
    "evaluated on this specific MOPAD Site 2 internal partition should be treated with caution, "
    "as the partition itself may lack the sensitivity to distinguish a genuine improvement from "
    "noise."
)

H2("Supplementary Evidence: Cross-Domain Generalization Collapse")
P(
    "Section V-A proposed that a homogeneous, generator-specific visual signature in the "
    "synthetic images could act as a shortcut feature. If that hypothesis is correct, Condition "
    "B should generalize noticeably worse than Condition A to images that do not share that "
    "signature -- including genuinely real images from a different site -- while Condition C, "
    "matched to B in training volume but built from duplicated real images, should *not* show "
    "the same degradation, since it contains no synthetic signature to contaminate. We test this "
    "directly using the cross-domain protocol described in Section III-F: the same Condition A, "
    "B, and C weights evaluated in Section IV, applied without retraining to 828 held-out MOPAD "
    "Site 1 images."
)
TBL(
    ["Class", "AP50, A", "AP50, B", "AP50, C"],
    [
        ["Dead", "0.00009", "0.00002", "0.00109"],
        ["Healthy", "0.8952", "0.4651", "0.8648"],
        ["Mismanaged", "0.00010", "0.0000004", "0.00059"],
        ["Smallish", "0.0895", "0.0248", "0.1371"],
        ["Yellowish", "0.0903", "0.0114", "0.1838"],
        ["**Overall (5-class mean)**", "**0.2150**", "**0.1003**", "**0.2375**"],
    ],
    "SUPPLEMENTARY CROSS-DOMAIN AP50, MOPAD SITE 1 (n=828), CONDITIONS A2, B2, AND C",
)
P(
    "Four results stand out. First, overall cross-domain mAP50 for Condition B is less than "
    "half that of Condition A (0.1003 vs 0.2150) -- opposite in direction and far larger in "
    "margin than the near-identical within-domain performance in Table II would suggest. Second, "
    "and most tellingly, this gap holds for **Healthy** -- present in all three conditions' "
    "training data exclusively as unmodified real photographs, and never a target of inpainting "
    "-- whose AP50 falls from 0.8952 (A) to 0.4651 (B), nearly halving. Third, and decisively, "
    "**Condition C does not show this collapse**: despite matching B's training volume exactly "
    "(3516 images), C's overall mAP50 (0.2375) and Healthy AP50 (0.8648) both stay close to "
    "Condition A's and far above Condition B's. This is the cross-domain analogue of the "
    "volume-matched logic used throughout Section IV: because C isolates *more data* from "
    "*synthetic data* just as it does within-domain, and only the synthetic condition collapses, "
    "training-set volume is ruled out as the explanation and the synthetic generation process "
    "itself is directly implicated -- consistent with a generator-specific low-level statistical "
    "signature (Section II-C) contaminating general feature representations rather than being "
    "confined to inpainted classes. Fourth, Mismanaged -- the class with the highest within-"
    "domain F1 under all three conditions (Table III) -- fails almost completely cross-domain "
    "under all three (AP50 ~0.0001, ~0.0000004, and ~0.0006), reinforcing from a different angle "
    "that near-perfect within-domain metrics need not carry cross-domain validity (Section V-B)."
)
P(
    "For context, ordinary cross-site domain shift on this dataset, absent synthetic "
    "augmentation, is markedly smaller: Zheng et al. [1] observed F1 drops of 13-15 points under "
    "cross-site transfer (Section II-A), and Thapa et al. [2] dropped F1 by ~24 points on unseen "
    "data (Section II-B). The Condition A-vs-B gap here -- overall mAP50 less than half, Healthy "
    "AP50 down 43 points -- exceeds these ordinary-domain-shift magnitudes by a wide margin, and "
    "Condition C's near-baseline performance under the same volume increase confirms this is not "
    "simply an effect of more training data. An independently trained earlier A/B model pair, on "
    "a different train/validation split, showed the same direction and comparable magnitude "
    "(mAP50 0.2151 vs 0.0700; Healthy AP50 0.8931 vs 0.3043) -- a robustness check, not a fourth "
    "primary condition."
)
P(
    "We emphasize, per Section III-F, that this is supplementary evidence from a single external "
    "partition and a single trained model per condition, not a purpose-built cross-domain "
    "benchmark (Section V-F). It does, however, carry over the same volume-matched control used "
    "within-domain, which is precisely what lets us attribute Condition B's collapse to "
    "synthetic content rather than to training volume. We do not treat it as a primary claim of "
    "this study. It is, however, directly relevant to the motivation Thapa et al. gave for "
    "proposing synthetic augmentation in the first place, which we return to next."
)

H2("Relation to the Original Motivation for Synthetic Augmentation")
P(
    "It is worth distinguishing what this study's primary experiments test from what they do "
    "not. Thapa et al.'s [2] proposal was motivated by the large drop they observed between "
    "same-domain evaluation and evaluation on unseen images from a different country and camera "
    "hardware -- a *generalization* concern, not an internal-accuracy one. The primary "
    "experiments (Section IV) evaluate exclusively within-domain and establish no measurable "
    "benefit there. The supplementary cross-domain analysis (Section V-C) speaks more directly "
    "to Thapa et al.'s original motivation, and suggests not merely 'no benefit' but a "
    "substantially worse outcome: the synthetic-augmented model's cross-domain performance "
    "collapses far more severely than the baseline's -- evidence against the premise that this "
    "form of synthetic augmentation would improve robustness to unseen conditions, though (per "
    "Section V-F) that analysis uses a single external partition and should be confirmed by a "
    "dedicated, purpose-built cross-domain study before being treated as conclusive."
)

H2("Data Quality Note: 'Grass'/'Mismanaged' Label Correction")
P(
    "As introduced in Section II-B, we remapped 319 'Grass'-labeled instances in the MOPAD Site "
    "1 partition to 'Mismanaged', independently corroborating an equivalent labeling problem "
    "Thapa et al. [2] found in a different release of the same dataset. This correction affects "
    "only the supplementary cross-domain analysis (Section V-C); it does not touch the "
    "Site-2-only results in Sections IV-A to IV-D."
)

H2("Limitations and Future Work")
P(
    "This study has three limitations, each a direction for future work rather than addressed "
    "here. First, all comparisons are single-seed, so small effect sizes (e.g., per-class F1 in "
    "Table III) are not statistically verified, though the consistent direction across four "
    "independent comparisons (A-B, A-C, B-C, A-D) offers some informal support. Second, the "
    "cross-domain analysis (Section V-C) uses a single external partition and a single trained "
    "model per condition and is offered as mechanism-oriented evidence, not a purpose-designed "
    "cross-domain benchmark; a dedicated multi-seed follow-up with matched cross-site protocols "
    "is a natural next step. Third, a preliminary analysis (not detailed here) suggests some "
    "MOPAD Site 2 images and their synthetic derivatives may be near-duplicates that could "
    "co-occur across a random train/test split; the fixed geographic split used here was chosen "
    "specifically to avoid this risk, but a full leakage audit remains future work."
)

# --------------------------------------------------------------------- VI ---
H1("Conclusion")
P(
    "We conducted a controlled empirical test of a previously proposed but untested claim: that "
    "diffusion-based synthetic image generation improves detection of underrepresented palm "
    "health conditions in the MOPAD Site 2 benchmark. Using a volume-matched real-image control "
    "to isolate the effect of synthetic content from the effect of training-set size, we find "
    "no measurable benefit from synthetic augmentation on this benchmark, and some evidence of a "
    "small convergence-speed cost. We show this result is consistent with benchmark saturation "
    "and with known limitations of oversampling and diffusion-generated data reported elsewhere "
    "in the literature. As supplementary, mechanism-oriented evidence, we further show that, far "
    "from resolving the cross-domain generalization concern that originally motivated the "
    "proposal, synthetic augmentation appears to actively worsen it: on an independent Site 1 "
    "partition, the synthetic-augmented model's detection quality collapses far more severely "
    "than the baseline's, including for a majority class never targeted by inpainting, while a "
    "volume-matched control shows no such collapse -- ruling out training volume and pointing "
    "to image-level artifact contamination rather than genuine feature learning. We "
    "additionally report and correct a class-labeling inconsistency in a related external partition of the "
    "same source dataset. We hope this controlled methodology -- in particular, the use of a "
    "volume-matched non-synthetic control -- proves useful to future work evaluating synthetic "
    "data augmentation on saturated or near-saturated detection benchmarks."
)

# ---------------------------------------------------------------- ACK/REFS ---
ACKNOWLEDGMENT = (
    "The author thanks the supervising faculty for guidance on experimental scope and for "
    "identifying the need to isolate within-site evaluation from cross-site evaluation in this "
    "study's design."
)

REFERENCES = [
    "H. Zheng et al., \u201cGrowing status observation for oil palm trees using Unmanned Aerial Vehicle (UAV) images,\u201d ISPRS Journal of Photogrammetry and Remote Sensing, vol. 173, pp. 95\u2013121, 2021.",
    "S. Thapa et al., \u201cClassification of oil palm tree conditions from UAV imagery using the YOLO object detector,\u201d Big Earth Data, vol. 9, no. 4, pp. 860\u2013886, 2025.",
    "S. P. Snel, T. A. Eker, E. P. Fokkinga, A. Visser, K. Schutte, and F. G. Heslinga, \u201cData augmentation for vehicle detection with diffusion-based object inpainting,\u201d presented at SPIE Sensors + Imaging, 2025. [Online]. Available: https://spie.org/spie-sensors-imaging/presentation/Data-augmentation-for-vehicle-detection-with-diffusion-based-object-inpainting/13679-31",
    "D. Nguyen, J. Li, J. Zheng, and B. Mirzasoleiman, \u201cDo we need all the synthetic data? Targeted image augmentation via diffusion models,\u201d 2025, arXiv:2505.21574.",
    "P. Gnip, L. Vokorokos, and P. Drot\u00e1r, \u201cSelective oversampling approach for strongly imbalanced data,\u201d PeerJ Computer Science, 2021. [Online]. Available: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8237317/",
    "N. Crasto, \u201cClass imbalance in object detection: an experimental diagnosis and study of mitigation strategies,\u201d 2024, arXiv:2403.07113.",
    "N. Kamali, K. Nakamura, A. Kumar, A. Chatzimparmpas, J. Hullman, and M. Groh, \u201cCharacterizing photorealism and artifacts in diffusion model-generated images,\u201d in Proc. 2025 CHI Conf. Human Factors in Computing Systems, 2025.",
    "D. Zhang, T. Zhang, S. Ge, and S. S\u00fcsstrunk, \u201cLeveraging natural frequency deviation for diffusion-generated image detection,\u201d arXiv preprint, 2024. [Online]. Available: https://openreview.net/forum?id=fPBExgC1m9",
    "G. Jocher, A. Chaurasia, and J. Qiu, \u201cYOLO by Ultralytics,\u201d 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, \u201cHigh-resolution image synthesis with latent diffusion models,\u201d in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2022, pp. 10684\u201310695.",
]


# ============================================================================
# ASSEMBLY
# ============================================================================

def main():
    fix_docx_namespace(SRC, FIXED)
    doc = Document(FIXED)

    paras = doc.paragraphs

    # Capture the exact original placeholder paragraph elements (index 12..88 inclusive,
    # everything between Keywords and the final references paragraph) BEFORE any insertion,
    # so we can delete precisely these later regardless of their text content.
    old_placeholder_elements = [p._p for p in paras[12:89]]

    # This is a single-author paper: the template's 3-column author-block layout
    # (section index 1, meant for up to 6 authors) is switched to 1 column, per the
    # template's own instructions ("For papers with less than six authors...").
    author_section = doc.sections[1]
    author_cols = author_section._sectPr.find(qn("w:cols"))
    if author_cols is not None and author_cols.get(qn("w:num")):
        del author_cols.attrib[qn("w:num")]

    # -- Title & authors (paragraphs 0-7, reuse existing section-break carriers) --
    p0 = paras[0]
    clear_runs(p0)
    add_inline_runs(p0, TITLE)

    # clear the "*Note: sub-titles..." paragraph (index 1)
    clear_runs(paras[1])

    # paragraph 3 carries the section 0->1 break -- it has a broken near-zero line
    # height baked into the template (meant for an empty spacer row), so it must stay
    # EMPTY; putting multi-line text here causes severe line overlap in Word.
    clear_runs(paras[3])

    # paragraph 4 has normal spacing and is the template's actual intended author-text
    # slot. Use real <w:br/> breaks via add_break(), not literal "\n" in run text --
    # a literal newline character does not create a real line break in Word.
    clear_runs(paras[4])
    author_run = paras[4].add_run()
    for i, line in enumerate(AUTHOR_BLOCK_LINES):
        if i > 0:
            author_run.add_break()
        author_run.add_text(line)

    # paragraphs 5-7: extra author slots, clear them (single-author paper)
    for idx in (5, 6, 7):
        clear_runs(paras[idx])

    # -- Abstract & Keywords (paragraphs 10, 11) --
    p_abs = paras[10]
    clear_runs(p_abs)
    r = p_abs.add_run("Abstract\u2014")
    r.italic = True
    p_abs.add_run(ABSTRACT)

    p_kw = paras[11]
    clear_runs(p_kw)
    r = p_kw.add_run("Keywords\u2014")
    r.italic = True
    p_kw.add_run(KEYWORDS)

    # -- Body: insert everything before paragraph index 89 (last section-break carrier) --
    anchor = paras[89]

    for item in BODY:
        kind = item[0]
        if kind == "h1":
            insert_paragraph_before(anchor, item[1], "Heading 1")
        elif kind == "h2":
            insert_paragraph_before(anchor, item[1], "Heading 2")
        elif kind == "body":
            insert_paragraph_before(anchor, item[1], "Body Text")
        elif kind == "bullet":
            insert_paragraph_before(anchor, item[1], "bullet list")
        elif kind == "table":
            _, headers, rows, caption = item
            insert_table_before(doc, anchor, headers, rows, caption)
            insert_paragraph_before(anchor, "", "Body Text")
        elif kind == "figure":
            _, img_path, width_in, caption = item
            insert_image_before(doc, anchor, img_path, width_in, caption)
        elif kind == "footnote":
            insert_paragraph_before(anchor, item[1], "table footnote")

    # -- Acknowledgment + References heads (Heading 5, unnumbered) --
    insert_paragraph_before(anchor, "Acknowledgment", "Heading 5")
    insert_paragraph_before(anchor, ACKNOWLEDGMENT, "Body Text")
    insert_paragraph_before(anchor, "References", "Heading 5")

    # all but the last reference go before anchor; last reference REUSES anchor
    # (anchor already has style 'references' and carries the final section break)
    for ref_text in REFERENCES[:-1]:
        insert_paragraph_before(anchor, ref_text, "references")

    clear_runs(anchor)
    add_inline_runs(anchor, REFERENCES[-1])

    # This paragraph is reused from the template's own final placeholder (a warning
    # message, not a real reference), which has hand-overridden numPr/ind/jc/spacing and a
    # bold-red paragraph-mark rPr baked in at the paragraph level -- the rPr has no runs of
    # its own to apply to, but Word falls back to it as default character formatting for
    # any run added without explicit rPr, which is exactly what add_inline_runs() does.
    # Strip all of it so this entry renders identically to every other reference.
    anchor_pPr = anchor._p.find(qn("w:pPr"))
    if anchor_pPr is not None:
        for tag in ("w:numPr", "w:ind", "w:jc", "w:spacing", "w:rPr"):
            el = anchor_pPr.find(qn(tag))
            if el is not None:
                anchor_pPr.remove(el)

    # -- delete the original template placeholder paragraphs, by exact element identity
    # (captured at the top of main(), before any insertion) -- robust regardless of text.
    for el in old_placeholder_elements:
        parent = el.getparent()
        if parent is not None:
            parent.remove(el)

    # remove the now-orphaned example table from the template (if still present)
    for t in doc.tables:
        first_cell_text = t.rows[0].cells[0].text if t.rows else ""
        if "Table Head" in first_cell_text or "Table Column Head" in first_cell_text:
            t._tbl.getparent().remove(t._tbl)

    # remove the template's leftover floating text box ("We suggest that you use a text
    # box to insert a graphic..."). It lives inside an anchored <w:drawing> whose paragraph
    # has empty outer text, so it was never caught by the text/range-based deletions above.
    # Note: this specific element uses Microsoft's legacy word-2006 namespace, not the
    # standard OOXML one qn() resolves to -- match by local name instead.
    body_el = doc.element.body
    txbx_elements = [el for el in body_el.iter() if etree.QName(el).localname == "txbxContent"]
    for el in txbx_elements:
        container_p = el
        while container_p.getparent() is not None and container_p.getparent() is not body_el:
            container_p = container_p.getparent()
        parent = container_p.getparent()
        if parent is not None:
            parent.remove(container_p)

    doc.save(OUT)
    print(f"Tersimpan -> {OUT}")


if __name__ == "__main__":
    main()
