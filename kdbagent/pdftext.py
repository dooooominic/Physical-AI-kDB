"""Page text for the model, read column by column, so two-column papers and side-by-side tables
come out in reading order instead of interleaved line by line."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pdfplumber

X_TOL = 1.5


def _two_columns(page) -> bool:
    """True when almost no text line crosses the vertical middle of the page."""
    mid = page.width / 2
    words = page.extract_words(x_tolerance=X_TOL)
    if len(words) < 50:
        return False
    crossing = sum(1 for w in words if w["x0"] < mid - 2 and w["x1"] > mid + 2)
    return crossing / len(words) < 0.01


def page_text(page) -> str:
    if _two_columns(page):
        mid = page.width / 2
        left = page.crop((0, 0, mid, page.height)).extract_text(x_tolerance=X_TOL) or ""
        right = page.crop((mid, 0, page.width, page.height)).extract_text(x_tolerance=X_TOL) or ""
        return left + "\n[right column]\n" + right
    return page.extract_text(x_tolerance=X_TOL) or ""


@lru_cache(maxsize=64)
def pages(pdf: Path) -> tuple[str, ...]:
    with pdfplumber.open(pdf) as doc:
        return tuple(page_text(p) for p in doc.pages)
