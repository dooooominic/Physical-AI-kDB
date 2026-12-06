"""ingest <pdf>: read one paper and add what it says to the lake.

1. RegisterMedia the PDF.
2. Extraction agent (kdbagent.extract) reads the paper in chunks, in parallel; our code checks every
   quote and table value against the PDF and sends failures back once.
3. Our code (not the model) resolves names to existing rows, merges facts into rows, highlights
   every cited quote and value in kdb/annotated/<arxiv-id>.pdf, registers the annotated copy, and
   writes the rows with UpsertObjects (dry_run, then submit). Only rows this paper affects change.
4. Results that disagree with an earlier paper's result for the same model and conditions are
   judged by the model; a genuine disagreement becomes a `contested` row. Nothing is overwritten.
5. okf-validate and okf-ground run on the rows written.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
from kdb_tools import annotate
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from . import extract as X
from . import terms as TM

VLA = "https://kdb.aegean.ai/vla/classes/"
CLS = {k: VLA + k for k in ("paper", "model", "dataset", "trained-on", "result", "contested", "analysis", "computation")}
VERSIONS_FILE = Path(__file__).resolve().parent.parent / "scripts" / "papers.txt"
VLA_TERM = "vision-language-action-model"
GENERIC = {"pi", "ours", "ourmethod", "ourmodel", "baseline", "model", "policy", "vla", "dataset", "data"}


DECOR = re.compile(r"\s*[\(\[][^\)\]]*(ours|fine-?tun(?:ed|ing)|scratch|pre-?trained|zero-?shot|reproduced|reported|baseline|official|converged|polic(?:y|ies))[^\)\]]*[\)\]]", re.I)


def base_name(name: str) -> str:
    """The model name without decorations such as "(fine-tuned)" or "(ours)"."""
    out = re.sub(r"\s*\(aliases?:[^)]*\)", "", name).strip()
    out = DECOR.sub("", out).strip()
    out = re.sub(r"\s*\[\d+(,\s*\d+)*\]", "", out).strip()
    return out or name


def slug(name: str) -> str:
    s = name.replace("π", "pi").replace("Π", "pi")
    s = re.sub(r"[^0-9A-Za-z]+", "-", s).strip("-").lower()
    return s or hashlib.sha1(name.encode()).hexdigest()[:8]


def short_hash(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


@dataclass
class Paper:
    pdf: Path
    sha256: str

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem


@dataclass
class Ingested:
    paper: Paper
    rows: list[str]
    checked: Checked = field(default_factory=Checked)
    stats: dict = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def versions() -> dict[str, str]:
    out = {}
    if VERSIONS_FILE.exists():
        for line in VERSIONS_FILE.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


# ---------------------------------------------------------------- the lake as the agent sees it

class Registry:
    """Papers, models and datasets by IRI, and every normalized name to the IRI that owns it."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.kt = KdbTools(ctx.root, ctx=ctx)
        self.rows: dict[str, dict] = {}
        self.kind: dict[str, str] = {}
        self.owner: dict[str, str] = {}
        for k in ("paper", "model", "dataset"):
            for r in self.kt.query_objects(CLS[k], None, 1000):
                self.add(k, r)

    def add(self, kind: str, row: dict) -> None:
        self.rows[row["iri"]] = row
        self.kind[row["iri"]] = kind
        for n in [row.get("title")] + list(row.get("aliases") or []):
            if isinstance(n, str) and normalize_name(n):
                self.owner.setdefault(normalize_name(n), row["iri"])

    def resolve(self, kind: str, names: list[str]) -> str | None:
        for n in names:
            iri = self.owner.get(normalize_name(n))
            if iri and self.kind.get(iri) == kind:
                return iri
        return None

    def free(self, name: str, iri: str) -> bool:
        n = normalize_name(name)
        return bool(n) and n not in GENERIC and self.owner.get(n, iri) == iri

    def known_block(self, limit: int = 120) -> str:
        lines = []
        for iri, r in self.rows.items():
            k = self.kind[iri]
            if k == "paper":
                continue
            al = [a for a in (r.get("aliases") or [])][:6]
            lines.append(f"- {k}: {r.get('title')}" + (f"   | other names: {'; '.join(al)}" if al else ""))
        return "\n".join(sorted(lines)[:limit]) or "(none yet)"


def ref(paper: Paper, loc: X.Located, quote: str | None = None, value: str | None = None) -> dict:
    out = {"sha256": paper.sha256, "page": loc.page, "bbox": loc.bbox}
    if quote is not None:
        out["quote"] = quote
    if value is not None:
        out["value"] = value
    return out


def _key(r: dict) -> tuple:
    return (r.get("sha256"), r.get("page"), r.get("quote"), r.get("value"), tuple(round(x, 1) for x in r.get("bbox") or []))


def merge_refs(old: list[dict], new: list[dict]) -> list[dict]:
    seen = {_key(r) for r in old}
    out = list(old)
    for r in new:
        if _key(r) not in seen:
            seen.add(_key(r))
            out.append(r)
    return out


# ---------------------------------------------------------------- facts -> rows

@dataclass
class Plan:
    papers: dict[str, dict] = field(default_factory=dict)
    models: dict[str, dict] = field(default_factory=dict)
    datasets: dict[str, dict] = field(default_factory=dict)
    trained_on: dict[str, dict] = field(default_factory=dict)
    results: dict[str, dict] = field(default_factory=dict)
    contested: dict[str, dict] = field(default_factory=dict)
    marks: list[tuple] = field(default_factory=list)  # (page, text, comment, bbox)


def build_rows(ctx: Context, reg: Registry, T: TM.Terms, paper: Paper, title: str, chunks: list[X.ChunkResult]) -> Plan:
    plan = Plan()
    base = ctx.iri_base
    vers = versions()
    pid = f"{base}papers/{paper.arxiv_id}"
    prow = {"iri": pid, "title": title, "arxiv_id": paper.arxiv_id, "media": paper.sha256}
    if paper.arxiv_id in vers:
        prow["version"] = vers[paper.arxiv_id]
    old_paper = reg.rows.get(pid)
    if old_paper is None or any(old_paper.get(k) != v for k, v in prow.items()):
        if reg.owner.get(normalize_name(title), pid) != pid:
            prow["title"] = f"{title} (arXiv {paper.arxiv_id})"
        plan.papers[pid] = prow
    reg.add("paper", {**(old_paper or {}), **prow})

    def mark(r: dict, comment: str):
        plan.marks.append((r["page"], r.get("quote") or r.get("value"), comment, r["bbox"]))

    def entity(kind: str, name: str, aliases: list[str]) -> tuple[str, dict]:
        """The IRI for a model or dataset name, and its pending row (created if new)."""
        acc = plan.models if kind == "model" else plan.datasets
        name = base_name(name)
        aliases = [base_name(a) for a in aliases]
        iri = reg.resolve(kind, [name] + aliases)
        if iri is None:
            iri = f"{base}{'models' if kind == 'model' else 'datasets'}/{slug(name)}"
            title = name
            if reg.owner.get(normalize_name(name), iri) != iri:  # the name belongs to another kind of row
                title = f"{name} ({kind})"
            row = {"iri": iri, "title": title, "aliases": [], "evidence": []}
            reg.add(kind, row)
            acc.setdefault(iri, {"_new": True, **row})
        if iri not in acc:
            old = reg.rows[iri]
            acc[iri] = {"_new": False, "iri": iri, "title": old.get("title"),
                        "aliases": list(old.get("aliases") or []), "evidence": list(old.get("evidence") or []),
                        "_old": old}
        row = acc[iri]
        for a in [name] + aliases:
            if normalize_name(a) != normalize_name(row["title"]) and reg.free(a, iri) and \
                    all(normalize_name(a) != normalize_name(x) for x in row["aliases"]):
                row["aliases"].append(a.strip())
                reg.owner[normalize_name(a)] = iri
        return iri, row

    vla_iri = T.by_slug[VLA_TERM].iri if VLA_TERM in T.by_slug else None
    for ch in chunks:
        for v in ch.models:
            f = v.fact
            iri, row = entity("model", f.name, f.aliases)
            refs = [ref(paper, v.where, quote=f.quote)] + [ref(paper, loc, quote=q) for _, loc, q in v.extra]
            have = sum(1 for e in row["evidence"] if e.get("sha256") == paper.sha256)
            refs = [r for r in refs if not any(_key(r) == _key(e) for e in row["evidence"])][:max(0, 3 - have)]
            if not row.get("description") and not (row.get("_old") or {}).get("description"):
                row["description"] = f.description
            if f.is_vla and vla_iri and not (row.get("_old") or {}).get("model_class"):
                row["model_class"] = vla_iri
            row["evidence"] = merge_refs(row["evidence"], refs)
            for r in refs:
                mark(r, f"{row['title']}: {f.description[:120]}")
        for v in ch.datasets:
            f = v.fact
            iri, row = entity("dataset", f.name, f.aliases)
            r = ref(paper, v.where, quote=f.quote)
            if not row.get("description") and not (row.get("_old") or {}).get("description"):
                row["description"] = f.description
            old = row.get("_old") or {}
            if sum(1 for e in row["evidence"] if e.get("sha256") == paper.sha256) >= 3:
                r = None
            for col, slugs in (("collection", f.collection), ("embodiments", f.embodiments), ("tasks", f.tasks)):
                have = list(row.get(col) or old.get(col) or [])
                add = [T.by_slug[s].iri for s in slugs if s in T.by_slug and T.by_slug[s].iri not in have]
                if add:
                    row[col] = have + add
            if r is not None:
                row["evidence"] = merge_refs(row["evidence"], [r])
                mark(r, f"{row['title']}: {f.description[:120]}")

    # datasets need a collection; a new dataset without one cannot be written
    for iri, row in list(plan.datasets.items()):
        if row["_new"] and not row.get("collection"):
            del plan.datasets[iri]

    for ch in chunks:
        for v in ch.trained_on:
            f = v.fact
            m = reg.resolve("model", [f.model, base_name(f.model)])
            d = reg.resolve("dataset", [f.dataset])
            if m is None:
                m, _ = entity("model", f.model, [])
            if d is None or (d in plan.datasets and plan.datasets[d]["_new"] and not plan.datasets[d].get("collection")):
                continue
            if d not in plan.datasets and d not in reg.rows:
                continue
            role = T.by_slug[f.role].iri
            iri = f"{base}trained-on/{slug(reg.rows[m]['title'])}--{slug(reg.rows[d]['title'])}--{f.role}"
            r = ref(paper, v.where, quote=f.quote)
            old = plan.trained_on.get(iri) or reg.kt.get_object(iri) or {}
            plan.trained_on[iri] = {"iri": iri, "model": m, "dataset": d, "role": role,
                                    "evidence": merge_refs(list(old.get("evidence") or []), [r]),
                                    "_new": not old}
            mark(r, f"{reg.rows[m]['title']} trained on {reg.rows[d]['title']} ({f.role})")

    from . import pdftext
    texts = pdftext.pages(paper.pdf)

    def named_near(term: TM.Term, page: int) -> bool:
        """Some label of the term (or of a term it is narrower than) is printed on the page or the one before."""
        labels = {term.pref_label, *term.alt_labels}
        for b in term.broader:
            if (bt := T.by_rel.get(b)) is not None and bt.domain in TM.ROBOTICS:
                labels |= {bt.pref_label, *bt.alt_labels}
        text = " ".join(texts[p - 1] for p in (page - 1, page) if 1 <= p <= len(texts)).lower()
        squashed = re.sub(r"\s+", "", text)
        return any(len(l) > 2 and (l.lower() in text or re.sub(r"\s+", "", l.lower()) in squashed) for l in labels)

    for ch in chunks:
        for v in ch.results:
            f = v.fact
            if not named_near(T.by_slug[f.benchmark], v.where.page):
                ch.dropped.append(f"results: benchmark {f.benchmark} is not named on page {v.where.page}: {f.model} {f.value}")
                continue
            try:
                value = float(X._norm_value(f.value))
            except ValueError:
                continue
            m = reg.resolve("model", [f.model, base_name(f.model)])
            if m is None:
                m, _ = entity("model", f.model, [])
            r = ref(paper, v.where, value=X._norm_value(f.value))
            evidence = [r]
            trials, reported = None, False
            for kind, loc, q in v.extra:
                if kind == "trials":
                    tr = ref(paper, loc, quote=q)
                    evidence.append(tr)
                    trials, reported = f.trials, True
            iri = f"{base}results/{paper.arxiv_id}-p{v.where.page}-{short_hash(*[round(x) for x in v.where.bbox])}"
            if iri in plan.results:
                continue
            suite = T.by_slug[f.suite]
            mtitle = reg.rows[m]["title"]
            row = {"iri": iri, "title": f"{mtitle} on {suite.pref_label}: {f.metric} = {value:g}"
                                       + (f" ({f.setting})" if f.setting else "") + f" [arXiv {paper.arxiv_id}]",
                   "model": m, "task": T.by_slug[f.task].iri, "benchmark": T.by_slug[f.benchmark].iri,
                   "suite": suite.iri, "embodiment": T.by_slug[f.embodiment].iri,
                   "perturbation": T.by_slug[f.perturbation].iri if f.perturbation else None,
                   "trials": trials, "trials_reported": reported, "value": value, "metric": f.metric,
                   "evidence": evidence}
            if reg.kt.get_object(iri) is None:
                plan.results[iri] = row
                for e in evidence:
                    mark(e, row["title"][:200])
    evaluated = {r["model"] for r in plan.results.values()}
    for ch in chunks:
        for v in ch.findings:
            f = v.fact
            targets = [reg.resolve("model", [n, base_name(n)]) for n in f.models] if f.models else sorted(evaluated)
            r = ref(paper, v.where, quote=f.quote)
            for m in [t for t in targets if t]:
                if m not in plan.models:
                    old = reg.rows[m]
                    plan.models[m] = {"_new": False, "iri": m, "title": old.get("title"),
                                      "aliases": list(old.get("aliases") or []),
                                      "evidence": list(old.get("evidence") or []), "_old": old}
                row = plan.models[m]
                n_find = sum(1 for e in row["evidence"] if e.get("sha256") == paper.sha256 and e.get("_finding"))
                if n_find < 2 and not any(_key(r) == _key(e) for e in row["evidence"]):
                    row["evidence"] = row["evidence"] + [{**r, "_finding": True}]
                    mark(r, f"finding about {row['title']}: {f.statement[:120]}")
    for row in plan.models.values():  # the marker is ours only; it is not a MediaRef field
        row["evidence"] = [{k: v for k, v in e.items() if k != "_finding"} for e in row["evidence"]]
    return plan


def _clean(row: dict, old: dict | None) -> dict | None:
    """The patch for one row: only the columns that change, or None when nothing changes."""
    out = {k: v for k, v in row.items() if not k.startswith("_")}
    if old is None:
        return out
    patch = {"iri": out["iri"]}
    for k, v in out.items():
        if k == "iri":
            continue
        ov = old.get(k)
        if k == "evidence":
            if json.dumps(ov, sort_keys=True) != json.dumps(v, sort_keys=True):
                patch[k] = v
        elif ov != v:
            patch[k] = v
    return patch if len(patch) > 1 else None


# ---------------------------------------------------------------- contested results

class Dispute(BaseModel):
    pair: int = Field(description="the number of the pair")
    genuine: bool = Field(description="true only if both rows report the same model under the same setup and metric, so the numbers really disagree")
    reason: str


class Disputes(BaseModel):
    pairs: list[Dispute] = Field(default_factory=list)


JUDGE = ("You compare pairs of results reported by two different papers for the same model on the same benchmark "
         "suite and task. genuine=true ONLY when both numbers are meant to measure exactly the same thing — same "
         "model variant, same training recipe, same inputs, same task/column (e.g. both are the suite average, or "
         "both the same named SIMPLER task), same protocol and metric — so the newer paper's number contradicts "
         "the earlier one (typically: a newer paper re-runs or re-reports a model and gets a different number). "
         "genuine=false whenever the titles show or suggest a different variant, setting, task column, training "
         "data, number of demonstrations, or when one is a per-task number and the other an average. When in doubt, "
         "genuine=false.")


def candidate_disputes(reg: Registry, results: dict[str, dict]) -> list[tuple[dict, dict]]:
    out = []
    for new in results.values():
        where = {"model": new["model"], "suite": new["suite"], "embodiment": new["embodiment"], "task": new["task"]}
        for old in reg.kt.query_objects(CLS["result"], where, 200):
            if old["iri"] == new["iri"] or old.get("perturbation") != new.get("perturbation"):
                continue
            if old["iri"].rsplit("/", 1)[-1].split("-p")[0] == new["iri"].rsplit("/", 1)[-1].split("-p")[0]:
                continue  # same paper
            if normalize_name(old.get("metric") or "") != normalize_name(new.get("metric") or ""):
                continue
            tol = 0.15 if abs(new["value"]) < 10 else 1.0
            if abs((old.get("value") or 0) - new["value"]) >= tol:
                o_id = old["iri"].rsplit("/", 1)[-1].split("-p")[0]
                n_id = new["iri"].rsplit("/", 1)[-1].split("-p")[0]
                out.append((old, new) if o_id <= n_id else (new, old))
    return out


async def judge(model, settings, pairs: list[tuple[dict, dict]]) -> tuple[list[tuple[dict, dict, str]], dict]:
    if not pairs:
        return [], {}
    agent = Agent(model, output_type=Disputes, instructions=JUDGE, model_settings=settings or None)
    text = "\n".join(f"{i}. EARLIER: {o['title']} | value {o['value']}\n   NEWER: {n['title']} | value {n['value']}"
                     for i, (o, n) in enumerate(pairs[:60]))
    run = await agent.run(text)
    keep = [(pairs[d.pair][0], pairs[d.pair][1], d.reason) for d in run.output.pairs
            if d.genuine and 0 <= d.pair < len(pairs)]
    return keep, {"input_tokens": run.usage.input_tokens, "output_tokens": run.usage.output_tokens}


class TextDispute(BaseModel):
    model_row: str = Field(description="the iri of the model row")
    earlier: int = Field(description="index of the EARLIER statement")
    newer: int = Field(description="index of the NEWER statement")
    reason: str = Field(description="think first: what each statement claims, and whether they can both be true")
    relation: Literal["contradicts", "supersedes", "agrees", "unrelated"] = Field(description="decided after the reason")


class TextDisputes(BaseModel):
    disputes: list[TextDispute] = Field(default_factory=list)


TEXT_JUDGE = ("Examples. CONTRADICTS: earlier 'X follows language instructions well' vs newer 'X largely ignores the "
              "language instruction'; earlier 'X generalizes reliably out of the box' vs newer 'X is brittle under "
              "camera/robot-state perturbations'; earlier 'X achieves state-of-the-art robust performance on LIBERO' vs "
              "newer 'X drops to near failure under perturbations'. NOT: earlier 'X shows limited generalization' vs "
              "newer 'X is brittle' (they agree); earlier 'X is trained on OXE' vs newer 'X ignores language' (different "
              "properties).\n"
              "For each model you get statements from earlier papers (EARLIER) and statements from a newer paper "
              "(NEWER), each with an index. Be very strict. List only pairs where both statements are about the SAME "
              "property of the SAME model and the newer statement directly contradicts or "
              "supersedes the earlier one (e.g. earlier: the model generalizes/is robust/achieves X; newer: it fails "
              "under perturbations/ignores language/achieves much less). A newer statement that AGREES with, repeats or "
              "strengthens the earlier one is NOT a dispute (e.g. earlier 'X generalizes poorly', newer 'X is brittle' "
              "agree). Unrelated or compatible statements are not disputes. Return an empty list if there is none.")


async def text_disputes(model, settings, paper: Paper, rows: dict[str, dict], older: dict[str, str]) -> tuple[list[dict], dict]:
    """older maps a registered paper's sha256 to its arXiv id; only papers published earlier count as EARLIER."""
    blocks, valid = [], {}
    for iri, row in rows.items():
        if row.get("_new"):
            continue
        ev = row.get("evidence") or []
        old = [(i, e) for i, e in enumerate(ev) if e.get("quote") and e.get("sha256") != paper.sha256
               and older.get(e.get("sha256"), "9999") < paper.arxiv_id]
        new = [(i, e) for i, e in enumerate(ev) if e.get("quote") and e.get("sha256") == paper.sha256]
        if not old or not new:
            continue
        valid[iri] = ({i for i, _ in old}, {i for i, _ in new})
        blocks.append(f"MODEL {row['title']} (row {iri})\n" +
                      "\n".join(f"  EARLIER [{i}] {e['quote']}" for i, e in old[-40:]) + "\n" +
                      "\n".join(f"  NEWER [{i}] {e['quote']}" for i, e in new))
    if not blocks:
        return [], {}
    agent = Agent(model, output_type=TextDisputes, instructions=TEXT_JUDGE, model_settings=settings or None)
    sem = asyncio.Semaphore(6)

    async def one(block):  # one model per call, so long statement lists get full attention
        async with sem:
            return await agent.run(
                "Find at most TWO pairs: the EARLIER statements about this model's capability, performance, generalization "
                "or language following that the NEWER statements contradict (cannot both be true) or supersede (newer "
                "evidence shows the earlier capability claim does not hold under the newer, harder evaluation, e.g. "
                "earlier 'generalizes reliably' / 'state of the art' vs newer 'brittle under perturbations' / 'ignores "
                "language'). Use relation 'supersedes' for the latter. Statements that only describe architecture, data or "
                "training are 'unrelated'.\n\n" + block)
    runs = await asyncio.gather(*(one(b) for b in blocks))
    out, seen = [], set()
    for run in runs:
        for d in run.output.disputes:
            ok = valid.get(d.model_row)
            if d.relation in ("contradicts", "supersedes") and ok and d.earlier in ok[0] and d.newer in ok[1] \
                    and (d.model_row, d.earlier) not in seen:
                seen.add((d.model_row, d.earlier))
                out.append({"claim": f"{d.model_row}#evidence/{d.earlier}", "disputed_by": [f"{d.model_row}#evidence/{d.newer}"],
                            "evidence": [rows[d.model_row]["evidence"][d.newer]], "_reason": f"[{d.relation}] {d.reason}"})
    usage = {"input_tokens": sum(r.usage.input_tokens for r in runs), "output_tokens": sum(r.usage.output_tokens for r in runs)}
    return out, usage


# ---------------------------------------------------------------- highlights and writing

def highlight(ctx: Context, paper: Paper, marks: list[tuple]) -> set[tuple]:
    """Highlight every mark not yet highlighted in kdb/annotated/<id>.pdf; returns the marks that failed."""
    dst = ctx.root / "annotated" / paper.pdf.name
    existing: dict[int, list[list[float]]] = {}
    if dst.exists():
        with pdfplumber.open(dst) as doc:
            for i, p in enumerate(doc.pages):
                for a in p.annots or []:
                    existing.setdefault(i + 1, []).append([a["x0"], p.height - a["bottom"], a["x1"], p.height - a["top"]])
    todo, seen = [], set()
    for m in marks:
        key = (m[0], tuple(round(x, 1) for x in m[3]))
        if key in seen:
            continue
        seen.add(key)
        if any(_iou(m[3], h) > 0.8 for h in existing.get(m[0], [])):
            continue
        todo.append(m)
    import unicodedata
    todo = [(m[0], m[1], unicodedata.normalize("NFKD", m[2]).encode("ascii", "ignore").decode(), m[3]) for m in todo]
    failed = set()
    if todo:
        found = annotate.highlight(paper.pdf, dst, todo)
        failed = {(m[0], tuple(m[3])) for m, ok in zip(todo, found) if not ok}
    if dst.exists():
        RegisterMedia().submit(ctx, {"path": str(dst), "origin": f"kdb ingest highlights of {paper.arxiv_id}",
                                     "annotates": paper.sha256})
    return failed


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def upsert(ctx: Context, klass: str, rows: list[dict]) -> list[str]:
    if not rows:
        return []
    params = {"class_iri": CLS[klass], "rows": rows}
    act = UpsertObjects()
    plan = act.dry_run(ctx, params)
    act.submit(ctx, params, plan)
    table = {"paper": "papers", "model": "models", "dataset": "datasets", "trained-on": "trained_on",
             "result": "results", "contested": "contested"}[klass]
    return [f"{table}/{r['iri']}" for r in rows]


def drop_failed(rows: dict[str, dict], failed: set[tuple]) -> None:
    for row in rows.values():
        if "evidence" in row:
            row["evidence"] = [e for e in row["evidence"]
                               if (e.get("page"), tuple(e.get("bbox") or [])) not in failed]


def check(ctx: Context, rows: list[str]) -> Checked:
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


async def ingest_async(ctx: Context, pdf: Path, model, settings: dict, context: int, origin: str | None = None,
                       log=print) -> Ingested:
    paper = register(ctx, pdf, origin)
    T = TM.load(ctx.root)
    schema = X.make_schema(T)
    agent = X.make_agent(model, schema, settings)
    reg = Registry(ctx)
    log(f"reading {paper.arxiv_id} ...")
    chunks = await X.extract_paper(agent, paper.pdf, reg.known_block(), context)
    stats = {k: sum(getattr(c, k) for c in chunks) for k in ("input_tokens", "output_tokens", "requests")}
    dropped = [d for c in chunks for d in c.dropped]
    title = next((c.title for c in chunks if c.title), None) or paper.arxiv_id
    plan = build_rows(ctx, reg, T, paper, title.strip(), chunks)
    dropped = [d for c in chunks for d in c.dropped]

    pairs = candidate_disputes(reg, plan.results)
    genuine, jstats = await judge(model, settings, pairs)
    for k, v in jstats.items():
        stats[k] = stats.get(k, 0) + v
    for old, new, reason in genuine:
        iri = f"{ctx.iri_base}contested/{short_hash(old['iri'], new['iri'])}"
        plan.contested[iri] = {"iri": iri, "claim": f"{old['iri']}#evidence/0",
                               "disputed_by": [f"{new['iri']}#evidence/0"], "evidence": [new["evidence"][0]],
                               "_reason": reason}

    failed = highlight(ctx, paper, plan.marks)
    for rows in (plan.models, plan.datasets, plan.trained_on, plan.results):
        drop_failed(rows, failed)

    older = {r.get("media"): r.get("arxiv_id") for r in reg.rows.values() if reg.kind.get(r["iri"]) == "paper"}
    tdis, tstats = await text_disputes(model, settings, paper, plan.models, older)
    for k, v in tstats.items():
        stats[k] = stats.get(k, 0) + v
    for d in tdis:
        iri = f"{ctx.iri_base}contested/{short_hash(d['claim'], d['disputed_by'][0])}"
        plan.contested[iri] = {"iri": iri, **d}

    written: list[str] = []
    written += upsert(ctx, "paper", list(plan.papers.values()))
    for klass, rows in (("model", plan.models), ("dataset", plan.datasets)):
        patches = [p for r in rows.values() if (p := _clean(r, None if r["_new"] else r.get("_old"))) is not None]
        written += upsert(ctx, klass, patches)
    t_patches = []
    for r in plan.trained_on.values():
        if not r["evidence"]:
            continue
        old = None if r["_new"] else reg.kt.get_object(r["iri"])
        if (p := _clean(r, old)) is not None:
            t_patches.append(p)
    written += upsert(ctx, "trained-on", t_patches)
    written += upsert(ctx, "result", [_clean(r, None) for r in plan.results.values() if r["evidence"]])
    written += upsert(ctx, "contested", [_clean(r, None) for r in plan.contested.values()])
    stats["contested_detail"] = [{"iri": r["iri"], "claim": r["claim"], "disputed_by": r["disputed_by"],
                                  "reason": r.get("_reason", "")} for r in plan.contested.values()]
    stats.update({"models": len(plan.models), "datasets": len(plan.datasets), "trained_on": len(t_patches),
                  "results": len(plan.results), "contested": len(plan.contested), "dropped": len(dropped)})
    return Ingested(paper, written, check(ctx, written), stats, dropped)


def ingest(ctx: Context, pdf: Path, model, settings: dict, context: int, origin: str | None = None) -> Ingested:
    return asyncio.run(ingest_async(ctx, pdf, model, settings, context, origin))
