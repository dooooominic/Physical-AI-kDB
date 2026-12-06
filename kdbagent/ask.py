"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The ask agent has read-only tools: entity search, result search by ontology term (narrower terms
included), training links, contested claims, a row reader that shows each evidence entry, and
read-only SQL. Its answer is a list of claims, each naming a row and the indexes of that row's
evidence entries that support it; a validator sends back claims whose row or entry does not exist.
It cannot change the lake. When the rows do not contain the answer it must say so.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from . import terms as TM

VLA = "https://kdb.aegean.ai/vla/classes/"
TABLES = ["papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"]

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot learning papers using ONLY the rows of a
knowledge base (the lake): papers, models, datasets, trained_on links, results and contested claims.
You have no other knowledge source: never answer from memory.

How to work:
1. Find the entities: search_entities for model/dataset/paper names (names may vary: π0 = pi0 = pi_0).
2. Get facts: find_results for numbers (filter by model and benchmark/suite labels such as "LIBERO-Long",
   "CALVIN", "SIMPLER Visual Matching"; narrower suites are included), training_links for which data a
   model was trained on, contested for disputes, read_row to see a row's evidence entries (quotes/values
   with paper and page), sql for anything else (read-only SELECT).
   Use filters (model + suite + perturbation + paper) to keep result lists short.
3. Answer with claims. Each claim is one sentence in your words, names ONE row by its iri, and lists the
   indexes of that row's evidence entries that support it (read_row shows them, counted from 0). For a
   result row, evidence 0 is the table value. Mention the paper (arXiv id) and setting when numbers
   come from different papers or setups; never compare numbers measured under different conditions as if
   they were the same; mention contested rows if any apply.
4. If the rows do not contain what the question asks (the model, benchmark, number or fact is absent),
   set answerable=false, give no claims, and say in note what is missing. Do not guess, do not fill
   gaps with outside knowledge, do not answer a different question. Partial answers: answer the parts
   the rows support and say in note which parts are not in the knowledge base.
Be economical: few, targeted tool calls (usually 2-5); small limits. If search_entities does not find the
model/dataset/benchmark the question is about, stop and answer answerable=false right away.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable (or only partly), what is missing")


class Deps:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.kt = KdbTools(ctx.root, ctx=ctx)
        self.terms = TM.load(ctx.root)
        self.con = ctx.lake.con
        self.paper_of = {m: a for a, m in self.con.execute("SELECT arxiv_id, media FROM papers").fetchall()}
        self.names = {i: t for i, t in self.con.execute(
            "SELECT iri, title FROM models UNION ALL SELECT iri, title FROM datasets").fetchall()}

    def evidence_lines(self, ev) -> list[dict]:
        out = []
        for i, e in enumerate(ev or []):
            d = {"index": i, "paper": self.paper_of.get(e.get("sha256"), e.get("sha256", "")[:12]), "page": e.get("page")}
            if e.get("quote"):
                d["quote"] = e["quote"]
            if e.get("value") is not None:
                d["value"] = e["value"]
            out.append(d)
        return out

    def catalog(self) -> str:
        """A compact list of everything the lake has, so an unanswerable question is refused at once."""
        if getattr(self, "_catalog", None) is None:
            con = self.con
            models = [t for (t,) in con.execute("SELECT title FROM models ORDER BY title").fetchall()]
            data = [t for (t,) in con.execute("SELECT title FROM datasets ORDER BY title").fetchall()]
            papers = [f"{a} {t[:60]}" for a, t in con.execute("SELECT arxiv_id, title FROM papers ORDER BY arxiv_id").fetchall()]
            used = {r for (r,) in con.execute("SELECT DISTINCT suite FROM results UNION SELECT DISTINCT perturbation FROM results").fetchall() if r}
            suites = sorted(self.label(i) for i in used)
            counts = dict(con.execute("SELECT 'results', count(*) FROM results UNION ALL SELECT 'trained_on', count(*) FROM trained_on "
                                      "UNION ALL SELECT 'contested', count(*) FROM contested").fetchall())
            self._catalog = ("CATALOG OF THE KNOWLEDGE BASE (everything it covers):\n"
                             f"Papers: {'; '.join(papers)}\n"
                             f"Models: {', '.join(models)}\n"
                             f"Datasets: {', '.join(data)}\n"
                             f"Benchmarks/suites/perturbations with results: {', '.join(suites)}\n"
                             f"Row counts: {counts}. Results exist only for LIBERO, CALVIN and SIMPLER benchmarks.\n"
                             "If the question is about a model, dataset, benchmark, suite, perturbation or property absent from "
                             "this catalog (e.g. a perturbation with no results listed above), answer answerable=false "
                             "immediately without calling tools.")
        return self._catalog

    def label(self, iri):
        if iri is None:
            return None
        t = self.terms.by_iri.get(iri)
        return t.pref_label if t else self.names.get(iri, iri)


import threading

_DB = threading.Lock()  # one DuckDB connection: tools that run in parallel take turns


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            with _DB:
                return fn(*args, **kwargs)
        except (ToolInputError, ValueError) as e:
            raise ModelRetry(str(e)) from e
        except Exception as e:  # SQL errors and the like: let the model fix its call
            raise ModelRetry(f"{type(e).__name__}: {e}") from e
    return wrapped


def _json_list(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return []
    return v or []


def make_agent(model, settings: dict | None = None, retries: int = 3) -> Agent[Deps, Answer]:
    agent = Agent(model, deps_type=Deps, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.instructions
    def catalog(ctx: RunContext[Deps]) -> str:
        return ctx.deps.catalog()

    @agent.tool
    @_retry
    def search_entities(ctx: RunContext[Deps], query: str, kind: str | None = None, limit: int = 10) -> list[dict]:
        """Models, datasets and papers whose title, aliases or description match the query (case/spacing/π
        insensitive). kind: "model", "dataset" or "paper" to restrict."""
        q = normalize_name(query)
        words = [w for w in re.split(r"\W+", query.lower()) if len(w) > 2]
        out = []
        for table, k in (("models", "model"), ("datasets", "dataset"), ("papers", "paper")):
            if kind and kind != k:
                continue
            cols = "iri, title, aliases, description" if k != "paper" else "iri, title, NULL, arxiv_id"
            for iri, title, aliases, desc in ctx.deps.con.execute(f"SELECT {cols} FROM {table}").fetchall():
                names = [title] + list(aliases or [])
                exact = any(normalize_name(n) == q for n in names)
                part = q and any(q in normalize_name(n) or normalize_name(n) in q for n in names if normalize_name(n))
                text = " ".join(names + [desc or ""]).lower()
                hits = sum(w in text for w in words)
                if exact or part or hits >= max(1, len(words) // 2):
                    out.append((0 if exact else 1 if part else 2, -hits,
                                {"iri": iri, "kind": k, "title": title, "aliases": list(aliases or [])[:5],
                                 "description" if k != "paper" else "arxiv_id": desc}))
        out.sort(key=lambda x: (x[0], x[1]))
        return [x[2] for x in out[:limit]]

    @agent.tool
    @_retry
    def find_results(ctx: RunContext[Deps], model: str | None = None, benchmark_or_suite: str | None = None,
                     task: str | None = None, embodiment: str | None = None, perturbation: str | None = None,
                     metric_contains: str | None = None, paper_arxiv_id: str | None = None, limit: int = 15) -> list[dict]:
        """Result rows (numbers a paper reports). Filters: model (name or iri), benchmark_or_suite (label such as
        "LIBERO", "LIBERO-Long", "CALVIN ABC->D", "SIMPLER Visual Matching"; narrower suites included), task,
        embodiment, perturbation ("none" for clean results), metric text, paper arXiv id. Each row shows its
        evidence_0 (the table value); cite it as evidence [0] without calling read_row."""
        d = ctx.deps
        where, args = [], []
        if model:
            iri = model if model.startswith("http") else None
            if iri is None:
                q = normalize_name(model)
                for i, title, aliases in d.con.execute("SELECT iri, title, aliases FROM models").fetchall():
                    if any(normalize_name(n) == q for n in [title] + list(aliases or [])):
                        iri = i
                        break
            if iri is None:
                raise ToolInputError(f"no model is named {model!r}; use search_entities to find its name")
            where.append("model = ?")
            args.append(iri)
        for col, val in (("suite", benchmark_or_suite), ("task", task), ("embodiment", embodiment)):
            if val:
                t = d.terms.find(val)
                if t is None:
                    raise ToolInputError(f"{val!r} is not a known {col} term; known: " +
                                         ", ".join(x.pref_label for x in d.terms.by_slug.values()
                                                   if x.domain in TM.ROBOTICS)[:1500])
                iris = sorted(d.terms.narrower_or_self(t.iri))
                where.append(f"({col} IN ({','.join('?' * len(iris))})" +
                             (f" OR benchmark IN ({','.join('?' * len(iris))}))" if col == "suite" else ")"))
                args += iris + (iris if col == "suite" else [])
        if perturbation:
            if perturbation.lower() in ("none", "clean", "no"):
                where.append("perturbation IS NULL")
            else:
                t = d.terms.find(perturbation)
                if t is None:
                    raise ToolInputError(f"{perturbation!r} is not a perturbation term")
                iris = sorted(d.terms.narrower_or_self(t.iri))
                where.append(f"perturbation IN ({','.join('?' * len(iris))})")
                args += iris
        if metric_contains:
            where.append("lower(metric) LIKE ?")
            args.append(f"%{metric_contains.lower()}%")
        if paper_arxiv_id:
            where.append("iri LIKE ?")
            args.append(f"%/results/{paper_arxiv_id}-%")
        sql = "SELECT iri, title, value, metric, trials, suite, perturbation, evidence FROM results"
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = d.con.execute(sql + f" ORDER BY title LIMIT {min(int(limit), 80)}", args).fetchall()
        out = []
        for i, t, v, m, tr, s, p, ev in rows:
            e0 = (_json_list(ev) or [{}])[0]
            out.append({"iri": i, "title": t, "value": v, "trials": tr, "perturbation": d.label(p),
                        "evidence_0": f"{d.paper_of.get(e0.get('sha256'))} p.{e0.get('page')} value {e0.get('value')}"})
        return out

    @agent.tool
    @_retry
    def training_links(ctx: RunContext[Deps], model: str | None = None, dataset: str | None = None) -> list[dict]:
        """trained_on rows: which dataset a model was trained on, in which role (pretraining, fine-tuning, ...).
        Give a model or dataset name or iri."""
        d = ctx.deps
        rows = d.con.execute("SELECT iri, model, dataset, role, evidence FROM trained_on").fetchall()
        out = []
        for iri, m, ds, role, ev in rows:
            mt, dt = d.names.get(m, m), d.names.get(ds, ds)
            if model and normalize_name(model) not in (normalize_name(mt), normalize_name(m)) and \
                    normalize_name(model) not in normalize_name(mt):
                continue
            if dataset and normalize_name(dataset) not in normalize_name(dt) and dataset != ds:
                continue
            out.append({"iri": iri, "model": mt, "dataset": dt, "role": d.label(role),
                        "evidence": d.evidence_lines(_json_list(ev))[:3]})
        return out[:40]

    @agent.tool
    @_retry
    def contested(ctx: RunContext[Deps], about: str | None = None) -> list[dict]:
        """Contested rows: an earlier statement (claim) that later statements dispute. about: optional text
        or row iri to filter on."""
        d = ctx.deps
        out = []
        for iri, claim, by in d.con.execute("SELECT iri, claim, disputed_by FROM contested").fetchall():
            rows = [claim.split("#")[0]] + [b.split("#")[0] for b in by or []]
            titles = [d.con.execute("SELECT title FROM results WHERE iri = ?", [r]).fetchone() for r in rows]
            titles = [t[0] if t else r for t, r in zip(titles, rows)]
            if about and not any(about.lower() in (x or "").lower() for x in titles + rows):
                continue
            out.append({"iri": iri, "claim": claim, "claim_row": titles[0], "disputed_by": list(by or []),
                        "disputing_rows": titles[1:]})
        return out[:30]

    @agent.tool
    @_retry
    def read_row(ctx: RunContext[Deps], iri: str) -> dict:
        """One row with its evidence entries (index, paper, page, quote or value). Cite these indexes."""
        row = ctx.deps.kt.get_object(iri)
        if row is None:
            raise ToolInputError(f"there is no row {iri}")
        out = {k: v for k, v in row.items() if k not in ("evidence", "team", "type") and v not in (None, [], "")}
        for k in ("model", "dataset"):
            if k in out:
                out[k + "_name"] = ctx.deps.label(out[k])
        for k in ("task", "benchmark", "suite", "embodiment", "perturbation", "role", "model_class"):
            if k in out:
                out[k] = ctx.deps.label(out[k])
        if "collection" in out:
            out["collection"] = [ctx.deps.label(x) for x in out["collection"]]
        ev = ctx.deps.evidence_lines(row.get("evidence"))
        out["evidence"] = ev[:25]
        if len(ev) > 25:
            out["evidence_note"] = f"{len(ev) - 25} more entries omitted"
        return out

    @agent.tool
    @_retry
    def sql(ctx: RunContext[Deps], query: str) -> list[dict]:
        """Read-only SQL (DuckDB) over the tables papers, models, datasets, trained_on, results, contested,
        analyses. Columns: models(iri,title,aliases,description,model_class), datasets(iri,title,aliases,
        description,collection), trained_on(iri,model,dataset,role), results(iri,title,model,task,benchmark,
        suite,embodiment,perturbation,trials,value,metric), papers(iri,title,arxiv_id,version). Term columns
        hold IRIs ending in the term slug (e.g. '%libero-long'). At most 50 rows; avoid selecting evidence."""
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", q) or re.search(
                r"(?i)\b(insert|update|delete|drop|create|alter|attach|copy|pragma|install|load|call|set)\b", q):
            raise ToolInputError("only a single read-only SELECT is allowed")
        cur = ctx.deps.con.execute(f"SELECT * FROM ({q}) LIMIT 50")
        names = [c[0] for c in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in rows:
            for k, v in r.items():
                if isinstance(v, str) and len(v) > 400:
                    r[k] = v[:400] + "…"
        return json.loads(json.dumps(rows, default=str))

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[Deps], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answerable question needs claims that cite rows; otherwise set answerable=false")
        for c in answer.claims:
            row = ctx.deps.kt.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = row.get("evidence") or []
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        if not answer.answerable:
            answer.claims = []
        return answer

    return agent


def citations(deps: Deps, answer: Answer) -> list[dict]:
    """Each cited evidence entry with its paper, page, bbox and quote or value."""
    out = []
    for n, c in enumerate(answer.claims):
        row = deps.kt.get_object(c.object) or {}
        ev = row.get("evidence") or []
        for i in c.evidence:
            e = ev[i]
            out.append({"claim": n, "row": c.object, "index": i, "paper": deps.paper_of.get(e["sha256"]),
                        "sha256": e["sha256"], "page": e.get("page"), "bbox": e.get("bbox"),
                        "quote": e.get("quote"), "value": e.get("value")})
    return out


def render(answer: Answer, cites: list[dict]) -> str:
    if not answer.answerable:
        return "The knowledge base does not contain the answer." + (f"\n({answer.note})" if answer.note else "")
    lines = []
    for n, c in enumerate(answer.claims):
        lines.append(f"{n + 1}. {c.text}")
        for x in [x for x in cites if x["claim"] == n]:
            what = f'"{x["quote"]}"' if x.get("quote") else f'table value {x["value"]}'
            lines.append(f"     [{x['paper']} p.{x['page']}] {what}")
        lines.append(f"     row: {c.object}")
    if answer.note:
        lines.append(f"Note: {answer.note}")
    return "\n".join(lines)


def show(root: Path, cites: list[dict], out_dir: Path) -> list[Path]:
    """A PNG of each cited region, cut from the annotated copy so the highlight shows, with a red box."""
    import pdfplumber

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for n, x in enumerate(cites):
        pdf = root / "annotated" / f"{x['paper']}.pdf"
        if not pdf.exists():
            pdf = root / "papers" / f"{x['paper']}.pdf"
        with pdfplumber.open(pdf) as doc:
            page = doc.pages[x["page"] - 1]
            x0, y0, x1, y1 = x["bbox"]
            top, bottom = page.height - y1, page.height - y0
            region = (max(0, x0 - 160), max(0, top - 70), min(page.width, x1 + 160), min(page.height, bottom + 70))
            img = page.crop(region).to_image(resolution=160)
            img.draw_rect((x0, top, x1, bottom), stroke="red", stroke_width=2, fill=(255, 224, 102, 60))
            path = out_dir / f"cite-{n + 1}-{x['paper']}-p{x['page']}.png"
            img.save(path)
            paths.append(path)
    return paths
