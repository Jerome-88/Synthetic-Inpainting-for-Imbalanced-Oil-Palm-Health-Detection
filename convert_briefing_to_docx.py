"""
Konversi paper_assets/BRIEFING_UNTUK_DOSEN.md ke format Word (.docx).
Parser markdown sederhana khusus untuk struktur dokumen ini (heading, bold, tabel,
blockquote, bullet list, garis pemisah) -- bukan parser markdown umum.
"""

import re

from docx import Document
from docx.shared import Pt, RGBColor


def add_inline_bold(paragraph, text):
    """Pecah **bold** jadi run terpisah, sisanya teks biasa."""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            run = paragraph.add_run(part)


def parse_table(lines, start_idx):
    """Parse blok tabel markdown mulai dari start_idx, return (rows, next_idx)."""
    rows = []
    i = start_idx
    while i < len(lines) and lines[i].strip().startswith("|"):
        row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        rows.append(row)
        i += 1
    # baris ke-2 biasanya separator (---|---), buang
    if len(rows) > 1 and all(re.match(r"^:?-+:?$", c) for c in rows[1]):
        rows.pop(1)
    return rows, i


def convert(md_path, docx_path):
    with open(md_path, encoding="utf-8") as f:
        lines = f.read().split("\n")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def block_type(stripped_line):
        if stripped_line.startswith("#### "):
            return "h4"
        if stripped_line.startswith("### "):
            return "h3"
        if stripped_line.startswith("## "):
            return "h2"
        if stripped_line.startswith("# "):
            return "h1"
        if stripped_line.startswith("> "):
            return "quote"
        if re.match(r"^\d+\.\s", stripped_line):
            return "numlist"
        if stripped_line.startswith("- "):
            return "bullet"
        return "para"

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped == "" or stripped == "---":
            i += 1
            continue

        if stripped.startswith("| "):
            rows, i = parse_table(lines, i)
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Light Grid Accent 1"
                for r, row in enumerate(rows):
                    for c, cell_text in enumerate(row):
                        if c < len(table.columns):
                            cell = table.cell(r, c)
                            cell.text = ""
                            p = cell.paragraphs[0]
                            add_inline_bold(p, cell_text)
                            if r == 0:
                                for run in p.runs:
                                    run.bold = True
                doc.add_paragraph("")
            continue

        # Gabungkan baris berturut-turut yang termasuk blok logis yang sama
        # (paragraf yang sama di markdown sumber, cuma soft-wrap tiap ~90 char).
        # Untuk blockquote, "> " di tiap baris lanjutan juga harus dilepas.
        btype = block_type(stripped)
        if btype == "quote":
            block_lines = [stripped[2:]]
        else:
            block_lines = [stripped]

        j = i + 1
        while j < len(lines):
            next_stripped = lines[j].strip()
            if next_stripped == "" or next_stripped.startswith("|"):
                break
            next_type = block_type(next_stripped)
            if btype == "quote":
                if next_type != "quote":
                    break
                block_lines.append(next_stripped[2:])
            else:
                if btype != "para" or next_type != "para":
                    break
                block_lines.append(next_stripped)
            j += 1
        text_joined = " ".join(block_lines)
        i = j

        if btype == "h4":
            doc.add_heading(text_joined[5:], level=4)
        elif btype == "h3":
            doc.add_heading(text_joined[4:], level=3)
        elif btype == "h2":
            doc.add_heading(text_joined[3:], level=2)
        elif btype == "h1":
            doc.add_heading(text_joined[2:], level=1)
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(24)
            text = text_joined
            emphasis = "italic"
            if text.startswith("**") and text.endswith("**"):
                text = text[2:-2]
                emphasis = "bold"
            elif text.startswith("*") and text.endswith("*"):
                text = text[1:-1]
            add_inline_bold(p, text)
            for run in p.runs:
                if emphasis == "bold":
                    run.bold = True
                else:
                    run.italic = True
                run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
        elif btype == "numlist":
            text = re.sub(r"^\d+\.\s", "", text_joined)
            p = doc.add_paragraph(style="List Number")
            add_inline_bold(p, text)
        elif btype == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            add_inline_bold(p, text_joined[2:])
        else:
            p = doc.add_paragraph()
            add_inline_bold(p, text_joined)

    doc.save(docx_path)
    print(f"Tersimpan -> {docx_path}")


if __name__ == "__main__":
    convert(
        "C:/research/yolo_format_2/paper_assets/BRIEFING_UNTUK_DOSEN.md",
        "C:/research/yolo_format_2/paper_assets/BRIEFING_UNTUK_DOSEN.docx",
    )
