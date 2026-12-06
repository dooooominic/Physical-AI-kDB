"""Offline tests: no model server. They cover the parts our code (not the model) is responsible for."""

from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF

from kdbagent import extract as X
from kdbagent.ingest import base_name, merge_refs, slug


def table_pdf(path: Path) -> Path:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 8, "Table 1: LIBERO success rates (%).", new_x="LMARGIN", new_y="NEXT")
    rows = [("Model", "Spatial", "Long", "Average"), ("OpenVLA (ours)", "84.7", "53.7", "76.5"),
            ("OpenVLA-OFT (ours)", "97.6", "94.5", "97.1"), ("Octo", "78.9", "51.1", "75.1"),
            ("OpenVLA-OFT (ours)", "95.2", "93.2", "94.5")]
    for r in rows:
        for c in r:
            pdf.cell(45, 8, c)
        pdf.ln()
    pdf.cell(0, 8, "OpenVLA-OFT sets a new state of the art on the LIBERO benchmark.", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))
    return path


def test_value_is_found_by_row_and_column(tmp_path):
    p = table_pdf(tmp_path / "t.pdf")
    with pdfplumber.open(p) as doc:
        # 94.5 appears twice: under "Long" in one OFT row and under "Average" in the other
        long_, why = X.locate_value(doc, 1, "94.5", "OpenVLA-OFT (ours)", "Long")
        avg, _ = X.locate_value(doc, 1, "94.5", "OpenVLA-OFT (ours)", "Average")
        assert long_ and avg, why
        assert long_.bbox != avg.bbox and long_.bbox[0] < avg.bbox[0]
        missing, why = X.locate_value(doc, 1, "99.9", "Octo", "Long")
        assert missing is None and "not printed" in why


def test_quote_is_found_on_another_page_and_fragments_fail(tmp_path):
    p = table_pdf(tmp_path / "t.pdf")
    with pdfplumber.open(p) as doc:
        loc, _ = X.locate_quote(doc, 1, "OpenVLA-OFT sets a new state of the art on the LIBERO benchmark.")
        assert loc and loc.page == 1
        none, why = X.locate_quote(doc, 1, "OpenVLA-OFT is robust to every perturbation.")
        assert none is None and "word for word" in why


@pytest.mark.parametrize("raw,want", [("OpenVLA (fine-tuned)", "OpenVLA"), ("Octo (fine-tuned) [49]", "Octo"),
                                      ("OpenVLA-OFT (ours)", "OpenVLA-OFT"), ("RT-1 (Converged)", "RT-1"),
                                      ("LIBERO (aliases: LIBERO benchmark)", "LIBERO"), ("RT-2-X (55B)", "RT-2-X (55B)")])
def test_names_lose_decorations(raw, want):
    assert base_name(raw) == want


def test_slug_and_evidence_merge():
    assert slug("π0.5") == "pi0-5"
    a = {"sha256": "x", "page": 1, "bbox": [1, 2, 3, 4], "quote": "q"}
    b = {"sha256": "x", "page": 2, "bbox": [1, 2, 3, 4], "value": "9"}
    assert merge_refs([a], [a, b]) == [a, b]
