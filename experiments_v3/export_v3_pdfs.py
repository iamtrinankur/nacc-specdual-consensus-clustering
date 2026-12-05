"""Export all Master Prompt 3 (`reports_v3/*.md` and `docs_v3/algorithm_card.md`) to PDFs cleanly."""

from __future__ import annotations

import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_reports_pdf import markdown_to_pdf  # noqa: E402


def export_all_v3_pdfs() -> None:
    targets = [
        ROOT / "reports_v3" / "final_report_v3.md",
        ROOT / "reports_v3" / "phase1_baselines.md",
        ROOT / "reports_v3" / "phase2_diagnosis.md",
        ROOT / "reports_v3" / "phase3_design.md",
        ROOT / "reports_v3" / "phase4_development.md",
        ROOT / "reports_v3" / "prereg.md",
        ROOT / "reports_v3" / "phase6_heldout.md",
        ROOT / "reports_v3" / "phase7_analysis.md",
        ROOT / "reports_v3" / "paper_outline.md",
        ROOT / "docs_v3" / "algorithm_card.md",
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
        print(
            f"Exported {out_pdf.name:28s}: {n_pages:2d} pages | "
            f"bytes={out_pdf.stat().st_size:7d} | file_uri={has_file_uri} | dollar={has_dollar}"
        )
        assert not has_file_uri, f"Forbidden file:/// URI artifact in {out_pdf.name}"
        assert not has_dollar, f"Forbidden raw $ artifact in {out_pdf.name}"


if __name__ == "__main__":
    export_all_v3_pdfs()
