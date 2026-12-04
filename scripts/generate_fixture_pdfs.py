"""Generate fixture PDFs for Phase 3 testing and demos.

Creates clearly-labelled DEMONSTRATION fixtures (not real tenders):

- ``data/raw/fixture_tender_original.pdf`` — 3-page original tender with
  repeated header/footer, clause numbers, dates and INR amounts.
- ``data/raw/fixture_tender_revised.pdf`` — same tender with amended
  deadline, EMD and eligibility clauses (for Phase 4 comparison tests).
- ``data/raw/fixture_corrigendum.pdf`` — standalone corrigendum.
- ``data/raw/fixture_scanned.pdf`` — image-only PDF (simulates a scan;
  pypdf extracts nothing → scanned detection triggers).

Run from the project root::

    python scripts/generate_fixture_pdfs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

HEADER = "Tamil Nadu Public Works Department — Tender Document (DEMONSTRATION FIXTURE)"
FOOTER = "Page {n} of 3 — Demonstration fixture only, not a real tender"

ORIGINAL_PAGES = [
    [
        "TENDER NOTICE — Supply of Submersible Pumps",
        "Tender Reference: TN/PWD/2025/0042",
        "",
        "Clause 1.1 Scope of Work",
        "The contractor shall supply 50 submersible pumps of 10 HP capacity",
        "conforming to IS 3043. The pumps should be of Kirloskar make or equivalent.",
        "",
        "Clause 1.2 Delivery",
        "Delivery should be completed within 45 days from the date of the purchase order.",
    ],
    [
        "Clause 2.1 Eligibility",
        "The bidder should have 3 years of experience in supply of submersible pumps.",
        "The average annual turnover should be not less than Rs. 10,00,000/-.",
        "",
        "Clause 2.2 Earnest Money Deposit",
        "The Earnest Money Deposit (EMD) is Rs. 50,000/- and should be paid",
        "by demand draft drawn in favour of the Executive Engineer, PWD.",
    ],
    [
        "Clause 3.1 Submission of Bids",
        "The last date for submission of bids is 15-01-2026 up to 15:00 hours.",
        "Bids will be opened on 16-01-2026 at 11:00 hours.",
        "",
        "Clause 3.2 Documents Required",
        "Bidders shall submit a copy of the GST registration certificate",
        "along with the bid. Submission of the ISO certificate is optional.",
    ],
]

REVISED_PAGES = [
    [
        "TENDER NOTICE — Supply of Submersible Pumps (REVISED)",
        "Tender Reference: TN/PWD/2025/0042",
        "",
        "Clause 1.1 Scope of Work",
        "The contractor shall supply 50 submersible pumps of 10 HP capacity",
        "conforming to IS 3043. The pumps should be of Kirloskar make or equivalent.",
        "",
        "Clause 1.2 Delivery",
        "Delivery should be completed within 45 days from the date of the purchase order.",
    ],
    [
        "Clause 2.1 Eligibility",
        "The bidder should have 5 years of experience in supply of submersible pumps.",
        "The average annual turnover should be not less than Rs. 20,00,000/-.",
        "",
        "Clause 2.2 Earnest Money Deposit",
        "The Earnest Money Deposit (EMD) is Rs. 1,00,000/- and should be paid",
        "by demand draft drawn in favour of the Executive Engineer, PWD.",
    ],
    [
        "Clause 3.1 Submission of Bids",
        "The last date for submission of bids is extended to 30-01-2026 up to 15:00 hours.",
        "Bids will be opened on 31-01-2026 at 11:00 hours.",
        "",
        "Clause 3.2 Documents Required",
        "Bidders shall submit a copy of the GST registration certificate",
        "along with the bid. Submission of the ISO certificate is mandatory.",
    ],
]

CORRIGENDUM_PAGES = [
    [
        "CORRIGENDUM No. 1 — Tender TN/PWD/2025/0042",
        "(DEMONSTRATION FIXTURE)",
        "",
        "Clause 3.1 is amended as follows:",
        "The last date for submission of bids is extended to 30-01-2026 up to 15:00 hours.",
        "",
        "Clause 2.2 is amended as follows:",
        "The Earnest Money Deposit (EMD) is revised to Rs. 1,00,000/-.",
    ],
]


def _write_text_pdf(path: Path, pages: list[list[str]], with_header_footer: bool) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    for i, lines in enumerate(pages, start=1):
        y = height - 60
        if with_header_footer:
            c.setFont("Helvetica-Bold", 9)
            c.drawString(50, height - 40, HEADER)
            c.setFont("Helvetica", 8)
            c.drawCentredString(width / 2, 40, FOOTER.format(n=i))
        c.setFont("Helvetica", 10)
        for line in lines:
            if y < 60:
                break
            c.drawString(50, y, line)
            y -= 15
        c.showPage()
    c.save()


def _write_scanned_pdf(path: Path) -> None:
    """Image-only PDF: text rendered to PNG via Pillow, embedded as image."""
    from PIL import Image, ImageDraw, ImageFont
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((60, 80), "SCANNED TENDER PAGE (DEMONSTRATION)", fill="black", font=font)
    draw.text((60, 140), "This page is an image. pypdf cannot extract text.", fill="black", font=font)
    tmp_png = path.with_suffix(".png")
    img.save(str(tmp_png))

    c = canvas.Canvas(str(path), pagesize=A4)
    c.drawImage(str(tmp_png), 0, 0, width=A4[0], height=A4[1])
    c.showPage()
    c.save()
    tmp_png.unlink(missing_ok=True)


def main() -> None:
    raw = config.DATA_RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    _write_text_pdf(raw / "fixture_tender_original.pdf", ORIGINAL_PAGES, True)
    _write_text_pdf(raw / "fixture_tender_revised.pdf", REVISED_PAGES, True)
    _write_text_pdf(raw / "fixture_corrigendum.pdf", CORRIGENDUM_PAGES, False)
    _write_scanned_pdf(raw / "fixture_scanned.pdf")
    print("Fixture PDFs written to", raw)
    for f in sorted(raw.glob("fixture_*.pdf")):
        print(f"  - {f.name} ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
