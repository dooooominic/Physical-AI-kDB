"""The ontology terms the agents may use, read from the Term pages of the kDB."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from kdb_tools import bundle as B


@dataclass
class Term:
    iri: str
    rel: str  # ontology/<domain>/<kind>/<slug>.md
    pref_label: str
    alt_labels: list[str]
    broader: list[str]  # rels of broader terms

    @property
    def domain(self) -> str:
        return self.rel.split("/")[1]

    @property
    def kind(self) -> str:
        return self.rel.split("/")[2]

    @property
    def slug(self) -> str:
        return self.rel.rsplit("/", 1)[-1][:-3]

    def line(self) -> str:
        alts = f" (also: {', '.join(self.alt_labels)})" if self.alt_labels else ""
        return f"- {self.slug}: {self.pref_label}{alts}"


@dataclass
class Terms:
    by_slug: dict[str, Term] = field(default_factory=dict)
    by_iri: dict[str, Term] = field(default_factory=dict)
    by_rel: dict[str, Term] = field(default_factory=dict)

    def of(self, domains: set[str], kinds: set[str]) -> list[Term]:
        return [t for t in self.by_slug.values() if t.domain in domains and t.kind in kinds]

    def narrower_or_self(self, iri: str) -> set[str]:
        """The term and every term below it, following broader links down."""
        out, frontier = {iri}, [iri]
        while frontier:
            cur = self.by_iri.get(frontier.pop())
            if cur is None:
                continue
            for t in self.by_iri.values():
                if cur.rel.lstrip("/") in [b.lstrip("/") for b in t.broader] and t.iri not in out:
                    out.add(t.iri)
                    frontier.append(t.iri)
        return out

    def find(self, text: str) -> Term | None:
        """A term by slug, IRI, preferred label or alternative label (case-insensitive)."""
        if text in self.by_slug:
            return self.by_slug[text]
        if text in self.by_iri:
            return self.by_iri[text]
        low = text.strip().lower()
        for t in self.by_slug.values():
            if low == t.pref_label.lower() or low in [a.lower() for a in t.alt_labels]:
                return t
        return None


ROBOTICS = {"robotics", "vla-benchmarks"}
DATASETS = {"datasets", "vla-datasets"}


@lru_cache(maxsize=4)
def load(root: Path) -> Terms:
    out = Terms()
    for path in sorted((Path(root) / "ontology").rglob("*.md")):
        try:
            page = B.read_page(Path(root).resolve(), path.resolve())
        except Exception:
            continue
        fm = page.frontmatter or {}
        if fm.get("type") != "Term" or not fm.get("iri"):
            continue
        rel = str(path.relative_to(root))
        t = Term(fm["iri"], rel, fm.get("pref_label", fm.get("title", "")), list(fm.get("alt_labels") or []),
                 [str(b).lstrip("/") for b in fm.get("broader") or []])
        out.by_slug.setdefault(t.slug, t)
        out.by_iri[t.iri] = t
        out.by_rel[rel] = t
    return out
