# -*- coding: utf-8 -*-
"""Extract text from the project docx files and the guideline PDF."""

import os


def extract_docx(path):
    import docx

    doc = docx.Document(path)
    lines = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)
    for table_idx, table in enumerate(doc.tables, 1):
        lines.append(f"[TABLE {table_idx}]")
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " / ") for cell in row.cells]
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_pdf(path):
    import pdfplumber

    parts = []
    with pdfplumber.open(path) as pdf:
        for page_idx, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            parts.append(f"\n===== PAGE {page_idx} =====\n{text}")
    return "\n".join(parts)


def main():
    root = os.getcwd()
    notes_dir = os.path.join("experiment", "notes")
    os.makedirs(notes_dir, exist_ok=True)

    targets = {
        "requirements": "要求.docx",
        "outline": "大纲.docx",
        "application": "大创项目申请书.docx",
    }
    for key, filename in targets.items():
        path = os.path.join(root, filename)
        if not os.path.exists(path):
            print(f"SKIP {filename}: not found")
            continue
        text = extract_docx(path)
        out_path = os.path.join(notes_dir, f"{key}_extract.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"OK {filename}: chars={len(text)} -> {out_path}")

    pdf_name = "指南（也可以去知网看）.pdf"
    pdf_path = os.path.join(root, pdf_name)
    if os.path.exists(pdf_path):
        text = extract_pdf(pdf_path)
        out_path = os.path.join(notes_dir, "guideline_extract.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"OK {pdf_name}: chars={len(text)} -> {out_path}")
    else:
        print(f"SKIP {pdf_name}: not found")


if __name__ == "__main__":
    main()
