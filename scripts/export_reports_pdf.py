"""Clean Markdown-to-PDF exporter for NACC reports using fpdf2 + DejaVu Unicode fonts."""

from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path
from typing import List, Tuple

import matplotlib
from fpdf import FPDF
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _prep_inline(text: str) -> str:
    """Clean inline markdown for fpdf2 multi_cell(markdown=True) without raw artifacts."""
    def _link_repl(m: re.Match[str]) -> str:
        label, target = m.group(1), m.group(2)
        marker = "FINAL%20YEAR%20PROJECT/"
        if marker in target:
            rel = urllib.parse.unquote(target.split(marker, 1)[1])
            if rel == label:
                return rel
            if label in rel:
                return rel
            return f"{label} ({rel})"
        return label

    # Replace markdown links [label](target) while preserving repo-relative file paths visibly
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_repl, text)
    # Remove inline backticks while preserving inner code/math expression cleanly
    text = text.replace("`", "")
    # Convert single-asterisk *italic* (not **) to __italic__ for fpdf2 markdown=True
    text = re.sub(r"(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)", r"__\1__", text)
    return text.strip()


class ReportPDF(FPDF):
    def __init__(self, doc_title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_title = doc_title
        self.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
        self.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
        self.add_font("DejaVu", "BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf"))
        self.add_font("DejaVuMono", "", str(FONT_DIR / "DejaVuSansMono.ttf"))
        self.set_margins(15, 16, 15)
        self.set_auto_page_break(auto=True, margin=16)
        self.alias_nb_pages()

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "I", 8)
        self.set_text_color(100, 110, 120)
        self.cell(0, 6, self.doc_title, align="L")
        self.ln(7)
        self.set_text_color(25, 25, 25)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(110, 115, 125)
        self.cell(0, 8, f"Page {self.page_no()} of {{nb}}", align="C")


def _parse_table_row(line: str) -> List[str]:
    parts = [c.strip() for c in line.strip().strip("|").split("|")]
    return parts


def _is_sep_row(cells: List[str]) -> bool:
    return all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells)


def _compute_col_widths(pdf: ReportPDF, rows: List[List[str]], total_w: float, font_size: float) -> List[float]:
    n_cols = len(rows[0])
    pref_w = [10.0] * n_cols
    hard_min = [10.0] * n_cols
    for r_idx, row in enumerate(rows):
        pdf.set_font("DejaVu", "B" if r_idx == 0 else "", font_size)
        for c_idx in range(min(n_cols, len(row))):
            clean = re.sub(r"[*_`]", "", _prep_inline(row[c_idx]))
            w_str = pdf.get_string_width(clean) + 3.5
            pref_w[c_idx] = max(pref_w[c_idx], min(68.0, w_str))
            longest_tok = max((pdf.get_string_width(w) for w in clean.split()), default=4.0) + 3.5
            hard_min[c_idx] = max(hard_min[c_idx], min(44.0, longest_tok))
    if sum(hard_min) >= total_w:
        scale = total_w / sum(hard_min)
        return [w * scale for w in hard_min]
    rem = total_w - sum(hard_min)
    extras = [max(0.0, pref_w[i] - hard_min[i]) for i in range(n_cols)]
    sum_ext = sum(extras) or 1.0
    return [hard_min[i] + rem * (extras[i] / sum_ext) for i in range(n_cols)]


def _render_table(pdf: ReportPDF, table_lines: List[str]) -> None:
    parsed = [_parse_table_row(l) for l in table_lines]
    if len(parsed) < 2:
        return
    header = parsed[0]
    body = [r for r in parsed[1:] if not _is_sep_row(r)]
    all_rows = [header] + body
    n_cols = len(header)
    total_w = pdf.w - pdf.l_margin - pdf.r_margin
    font_size = 7.8 if n_cols >= 5 else 8.4
    col_w = _compute_col_widths(pdf, all_rows, total_w, font_size)
    line_h = 4.2

    def draw_row(cells: List[str], is_header: bool, zebra: bool) -> None:
        pdf.set_font("DejaVu", "B" if is_header else "", font_size)
        cell_texts = [_prep_inline(cells[i] if i < len(cells) else "") for i in range(n_cols)]
        # Measure height across all columns via split_only
        max_lines = 1
        for i, txt in enumerate(cell_texts):
            wrapped = pdf.multi_cell(
                col_w[i] - 2.4,
                line_h,
                txt,
                markdown=True,
                dry_run=True,
                output="LINES",
            )
            max_lines = max(max_lines, len(wrapped) if wrapped else 1)
        row_h = max_lines * line_h + 2.6

        if pdf.get_y() + row_h > pdf.h - pdf.b_margin:
            pdf.add_page()
            if not is_header:
                draw_row(header, is_header=True, zebra=False)

        x0 = pdf.l_margin
        y0 = pdf.get_y()
        pdf.set_draw_color(205, 212, 220)

        for i, txt in enumerate(cell_texts):
            x_cur = x0 + sum(col_w[:i])
            if is_header:
                pdf.set_fill_color(30, 58, 95)
                pdf.set_text_color(255, 255, 255)
            elif zebra:
                pdf.set_fill_color(245, 248, 252)
                pdf.set_text_color(25, 25, 25)
            else:
                pdf.set_fill_color(255, 255, 255)
                pdf.set_text_color(25, 25, 25)
            pdf.rect(x_cur, y0, col_w[i], row_h, style="DF")
            pdf.set_font("DejaVu", "B" if is_header else "", font_size)
            pdf.set_xy(x_cur + 1.2, y0 + 1.3)
            pdf.multi_cell(col_w[i] - 2.4, line_h, txt, align="L", markdown=True)

        pdf.set_xy(x0, y0 + row_h)

    pdf.ln(1.5)
    draw_row(header, is_header=True, zebra=False)
    for idx, row in enumerate(body):
        draw_row(row, is_header=False, zebra=(idx % 2 == 1))
    pdf.set_text_color(25, 25, 25)
    pdf.ln(3.0)


def markdown_to_pdf(md_path: Path, pdf_path: Path) -> int:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    first_h1 = next((l[2:].strip() for l in lines if l.startswith("# ")), md_path.stem)
    pdf = ReportPDF(first_h1)
    pdf.add_page()
    pdf.set_text_color(25, 25, 25)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            pdf.ln(1.5)
            pdf.set_draw_color(210, 215, 222)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(3.0)
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            _render_table(pdf, tbl_lines)
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            title = _prep_inline(hm.group(2))
            sizes = {1: 15.5, 2: 12.2, 3: 10.6, 4: 9.8}
            if pdf.get_y() + 18 > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.ln(3.0 if lvl <= 2 else 2.0)
            pdf.set_font("DejaVu", "B", sizes[lvl])
            pdf.set_text_color(20, 45, 80) if lvl <= 2 else pdf.set_text_color(30, 35, 45)
            pdf.multi_cell(0, 6.2 if lvl == 1 else 5.4, title, markdown=True)
            if lvl <= 2:
                pdf.set_draw_color(30, 58, 95) if lvl == 1 else pdf.set_draw_color(200, 210, 222)
                pdf.line(pdf.l_margin, pdf.get_y() + 0.5, pdf.w - pdf.r_margin, pdf.get_y() + 0.5)
                pdf.ln(2.5)
            else:
                pdf.ln(1.0)
            pdf.set_text_color(25, 25, 25)
            i += 1
            continue

        # List items (supports indented nested bullets)
        lm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if lm:
            indent_spaces = len(lm.group(1))
            marker = "•" if lm.group(2) in ("-", "*") else lm.group(2)
            body_txt = _prep_inline(lm.group(3))
            x_off = pdf.l_margin + 3.0 + (4.5 if indent_spaces >= 2 else 0.0)
            pdf.set_font("DejaVu", "", 9.2)
            if pdf.get_y() + 7 > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.set_x(x_off)
            pdf.cell(6.0, 4.7, marker, align="L")
            pdf.multi_cell(pdf.w - pdf.r_margin - (x_off + 6.0), 4.7, body_txt, markdown=True)
            pdf.ln(1.0)
            i += 1
            continue

        # Paragraph (join consecutive plain text lines until blank/heading/list/table)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
            ):
                break
            para_lines.append(nxt)
            i += 1
        para = _prep_inline(" ".join(para_lines))
        pdf.set_font("DejaVu", "", 9.4)
        pdf.multi_cell(0, 4.9, para, markdown=True)
        pdf.ln(1.8)

    pdf.output(str(pdf_path))
    return len(PdfReader(str(pdf_path)).pages)


def main() -> None:
    targets = [
        ROOT / "reports" / "final_report.md",
        ROOT / "reports" / "gap_discovery_chapter.md",
        ROOT / "reports" / "conclusion.md",
        ROOT / "reports_v2" / "part_a_statistical_strengthening.md",
        ROOT / "reports_v2" / "part_b_extensions_revalidation.md",
        ROOT / "reports_v2" / "part_c_open_gaps.md",
        ROOT / "reports_v2" / "conclusion_v2.md",
        ROOT / "reports_v2" / "project_status_update.md",
    ]
    for md in targets:
        if not md.exists():
            continue
        out_pdf = md.with_suffix(".pdf")
        n_pages = markdown_to_pdf(md, out_pdf)
        reader = PdfReader(str(out_pdf))
        full_text = "\n".join(p.extract_text() or "" for p in reader.pages)
        has_file_uri = "file:///" in full_text
        has_dollar = "$" in full_text
        print(f"Exported {out_pdf.name:28s}: {n_pages:2d} pages | bytes={out_pdf.stat().st_size:7d} | file_uri={has_file_uri} | dollar={has_dollar}")


if __name__ == "__main__":
    main()
