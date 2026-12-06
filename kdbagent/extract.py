"""The extraction agent: reads a few pages of a paper and returns typed facts with evidence.

Every quote and table value the model returns is checked against the PDF by our code (not trusted):
a quote must be on its page word for word, and a table value must sit on the row and under the
column the model names. Items that fail are sent back to the model once with the reason; what still
fails is dropped.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import pdfplumber
from kdb_tools import guard
from kdb_tools.locate import find_quote, inside, norm
from pydantic import BaseModel, Field, create_model
from pydantic_ai import Agent

from . import pdftext
from . import terms as TM

INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot learning and extract
structured facts for a knowledge base. Precision matters more than recall: every fact must be
supported by the text on the pages you are given.

QUOTES. Every `quote` is ONE sentence (or a self-contained clause of one) copied character for
character from the page you name in `page`. Do not fix typos, do not join text from two columns,
do not include text from two different pages, do not paraphrase. Keep quotes short (under ~40 words);
a shorter exact clause is better than a long sentence. Do not quote table cells as sentences.

MODELS. A model is a named policy or network (e.g. OpenVLA, Octo, RT-2, pi0, Diffusion Policy).
- `name`: its canonical name, as the paper's authors or its original paper call it. Resolve
  "Ours"/"our method"/"our model" to the name the paper gives its method. Strip decorations such as
  "(ours)", "(fine-tuned)", "(scratch)", citation numbers, and size/variant suffixes that are just
  settings; keep genuinely different models separate (OpenVLA vs OpenVLA-OFT, pi0 vs pi0-FAST).
- If the model is in the KNOWN ENTITIES list, use exactly that known name.
- `aliases`: other spellings of the same model used in the paper (e.g. "π0", "pi_0", "Pi-Zero").
- `introduced_here`: true only if this paper introduces the model.
- Include models that appear only in results tables, too (with a quote from running text that
  mentions them if one exists on these pages; otherwise skip them in `models`, they will still get a row from results).
- `claims`: at most 2 key capability or finding statements the paper makes about the model
  (e.g. "X achieves state-of-the-art success on LIBERO", "X is robust to ..."), each with a quote.

DATASETS. A dataset is named robot or vision-language data (Open X-Embodiment, BridgeData V2, DROID,
LIBERO-90 demonstrations, ...). `collection` must list how it was collected, from the allowed terms.

TRAINED_ON. One item per (model, dataset, role) the pages state, with a quote that states it.
`role` from the allowed role terms (pretraining, fine-tuning, co-training and their narrower terms).

RESULTS (only when asked for results). Extract every numeric result in tables (or text) measured on the LIBERO, CALVIN or SIMPLER
(SimplerEnv) benchmarks — ONLY when the paper explicitly names that benchmark for the table. Never map
other simulated tasks (e.g. Franka Kitchen, Push-T, RoboMimic, ALOHA sim, Meta-World, bimanual
transfer cube) or real-robot experiments onto these benchmarks: skip them. One item per table cell:
- `model`: canonical model name (as above). `setting`: a few words that distinguish rows of the same
  model (inputs, training data, variant), e.g. "third-person image only, filtered data".
- `benchmark`: the top benchmark term (libero, calvin, simpler, libero-plus).
- `suite`: the most specific suite term (libero-spatial, libero-object, libero-goal, libero-long,
  libero-90; for an "Average" over LIBERO suites use libero; calvin-zero-shot for ABC→D,
  calvin-multi-environment for ABCD→D, calvin-single-environment for D→D; simpler-visual-matching or
  simpler-variant-aggregation; if the split/protocol is not stated use the benchmark term itself).
- `task`: pick-and-place, long-horizon-manipulation, articulated-object-manipulation, stacking, ...
  For a whole LIBERO suite average use: libero-object→pick-and-place, libero-long→long-horizon-manipulation,
  others→manipulation. CALVIN→long-horizon-manipulation. SIMPLER per-task columns: pick coke can /
  put spoon / put carrot / eggplant→pick-and-place, open/close drawer→articulated-object-manipulation,
  stack block→stacking, move near→pushing; averages→manipulation.
- `embodiment`: LIBERO and CALVIN→franka-panda; SIMPLER Google Robot→google-robot; SIMPLER WidowX/Bridge→widowx-250.
- `perturbation`: only if the cell was measured under a perturbation (camera, lighting, ...); else null.
- `metric`: e.g. "success rate (%)", "average length" (CALVIN avg. len), "task 5 success rate (%)".
- `value`: the number exactly as printed in the cell (e.g. "94.5", "4.08", "0.735"); no ± part, no %.
- `row_label`: the text at the start of that table row exactly as printed (enough to find it).
- `column_label`: the column header exactly as printed directly above the value (e.g. "Long", "Spatial", "Avg. Len").
- `trials`: number of evaluation trials/episodes behind the number if the paper states it, with
  `trials_quote` (a sentence stating it) and `trials_page`; otherwise null.

- Results tables with perturbation columns (e.g. LIBERO-Plus: Original, Camera, Robot, Language, Light,
  Background, Noise, Layout): the "Original"/clean column is unperturbed LIBERO performance → benchmark
  libero, suite libero (or the specific LIBERO suite if the table is per suite), perturbation null. Every
  perturbation column → benchmark libero-plus, suite libero-plus (or the specific LIBERO suite), perturbation
  = that dimension's term. A "Total"/"All" column over all perturbations → perturbation "perturbation".
- Skip rows/cells that are differences or drops (↓, Δ, "drop", "gain"), ranks, standard deviations,
  latency/throughput/parameter counts.

FINDINGS. At most 4 central empirical findings or conclusions of the paper on these pages that make a
claim about the capabilities, robustness or behaviour of VLA models (e.g. "current VLAs exhibit brittle
generalization under camera changes", "model X ignores the language instruction"), with the models
they concern. Only real conclusions, not method descriptions.

`paper_title`: the paper's title if page 1 is among your pages, else null.
Return empty lists when the pages contain nothing relevant (e.g. references, appendix proofs).
"""


def _lit(values: list[str]):
    return Literal.__getitem__(tuple(values)) if len(values) > 1 else Literal[values[0]]


@dataclass
class Schema:
    out: type[BaseModel]
    terms: TM.Terms


def make_schema(T: TM.Terms) -> Schema:
    bench = _lit(sorted(t.slug for t in T.of(TM.ROBOTICS, {"benchmarks"})))
    task = _lit(sorted(t.slug for t in T.of(TM.ROBOTICS, {"tasks"})))
    robot = _lit(sorted(t.slug for t in T.of(TM.ROBOTICS, {"embodiments"})))
    pert = _lit(sorted(t.slug for t in T.of(TM.ROBOTICS, {"perturbations"})))
    coll = _lit(sorted(t.slug for t in T.of(TM.DATASETS, {"collection"})))
    role = _lit(sorted(t.slug for t in T.of(TM.DATASETS, {"roles"})))

    class ClaimFact(BaseModel):
        statement: str = Field(description="the claim in your own words, one sentence")
        quote: str
        page: int

    class ModelFact(BaseModel):
        name: str
        aliases: list[str] = Field(default_factory=list)
        introduced_here: bool = False
        is_vla: bool = Field(description="true if it is a vision-language-action model")
        description: str = Field(description="one sentence in your own words that the quote supports")
        quote: str
        page: int
        claims: list[ClaimFact] = Field(default_factory=list, max_length=2)

    class DatasetFact(BaseModel):
        name: str
        aliases: list[str] = Field(default_factory=list)
        introduced_here: bool = False
        description: str
        collection: list[coll] = Field(min_length=1)  # type: ignore[valid-type]
        embodiments: list[robot] = Field(default_factory=list)  # type: ignore[valid-type]
        tasks: list[task] = Field(default_factory=list)  # type: ignore[valid-type]
        quote: str
        page: int

    class TrainedOnFact(BaseModel):
        model: str
        dataset: str
        role: role  # type: ignore[valid-type]
        quote: str
        page: int

    class ResultFact(BaseModel):
        model: str
        setting: str = ""
        benchmark: bench  # type: ignore[valid-type]
        suite: bench  # type: ignore[valid-type]
        task: task  # type: ignore[valid-type]
        embodiment: robot  # type: ignore[valid-type]
        perturbation: Optional[pert] = None  # type: ignore[valid-type]
        metric: str
        value: str
        page: int
        row_label: str
        column_label: str
        trials: Optional[int] = None
        trials_quote: Optional[str] = None
        trials_page: Optional[int] = None

    class FindingFact(BaseModel):
        statement: str = Field(description="the finding in your own words, one sentence")
        models: list[str] = Field(default_factory=list, description="names of the models it is about; empty = all models the paper evaluates")
        quote: str
        page: int

    class ChunkOut(BaseModel):
        paper_title: Optional[str] = None
        findings: list[FindingFact] = Field(default_factory=list, max_length=4)
        models: list[ModelFact] = Field(default_factory=list)
        datasets: list[DatasetFact] = Field(default_factory=list)
        trained_on: list[TrainedOnFact] = Field(default_factory=list)
        results: list[ResultFact] = Field(default_factory=list)

    return Schema(ChunkOut, T)


def terms_block(T: TM.Terms) -> str:
    parts = []
    for title, doms, kinds in (("benchmark / suite terms", TM.ROBOTICS, {"benchmarks"}),
                               ("task terms", TM.ROBOTICS, {"tasks"}),
                               ("embodiment terms", TM.ROBOTICS, {"embodiments"}),
                               ("perturbation terms", TM.ROBOTICS, {"perturbations"}),
                               ("dataset collection terms", TM.DATASETS, {"collection"}),
                               ("training role terms", TM.DATASETS, {"roles"})):
        parts.append(f"{title}:\n" + "\n".join(t.line() for t in T.of(doms, kinds)))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- locating evidence in the PDF

VALUE_STRIP = "()%*†‡§¶,;:[]{}"


def _clean_token(s: str) -> str:
    s = s.replace("−", "-").replace("–", "-")
    return s.strip(VALUE_STRIP).rstrip(".")


def _norm_value(v: str) -> str:
    v = _clean_token(str(v).strip().split("±")[0].strip())
    return v


def _vc(b):
    return (b[1] + b[3]) / 2


def _hc(b):
    return (b[0] + b[2]) / 2


@dataclass
class Located:
    page: int
    bbox: list[float]


def locate_quote(doc, page: int, text: str) -> tuple[Located | None, str]:
    n = len(doc.pages)
    if 1 <= page <= n:
        boxes = find_quote(doc.pages[page - 1], text)
        if boxes:
            return Located(page, boxes[0]), ""
    for p in range(1, n + 1):
        if p != page and (boxes := find_quote(doc.pages[p - 1], text)):
            return Located(p, boxes[0]), ""
    return None, f"the quote is not word for word on page {page} (or anywhere in the paper): {text!r}"


def _label_boxes(page, label: str) -> list[list[float]]:
    label = re.sub(r"\[\d+(,\s*\d+)*\]", "", label).strip()
    tries = [label]
    words = label.split()
    for k in (6, 4, 3, 2, 1):
        if len(words) > k:
            tries.append(" ".join(words[:k]))
    if len(label) > 20:
        tries.append(label[:20])
    for t in tries:
        if len(norm(t)) < 2:
            continue
        boxes = find_quote(page, t, allow_gaps=True)
        if boxes:
            return boxes
    return []


def value_candidates(page, value: str) -> list[list[float]]:
    """Exact boxes of the value where it stands as a whole token on the page."""
    want = _norm_value(value)
    if not want:
        return []
    spans = find_quote(page, want)
    out = []
    H = page.height
    for w in page.extract_words(x_tolerance=1.5, keep_blank_chars=False):
        toks = re.split(r"[±/]", w["text"])
        if any(_clean_token(t) == want for t in toks):
            wb = [w["x0"], H - w["bottom"], w["x1"], H - w["top"]]
            out += [s for s in spans if inside(s, wb, 1.0) and s not in out]
    return out


def locate_value(doc, page: int, value: str, row_label: str, column_label: str) -> tuple[Located | None, str]:
    if not 1 <= page <= len(doc.pages):
        return None, f"page {page} does not exist"
    p = doc.pages[page - 1]
    cands = value_candidates(p, value)
    if not cands:
        return None, f"the value {value!r} is not printed on page {page}"
    rows = _label_boxes(p, row_label)
    aligned = [c for c in cands if any(abs(_vc(c) - _vc(r)) <= 3.5 and c[0] > r[0] for r in rows)]
    if rows and not aligned:
        return None, f"no {value!r} on the same line as the row {row_label!r} on page {page}"
    pool = aligned or cands
    cols = _label_boxes(p, column_label) if column_label else []
    if cols:
        def score(c):
            above = [h for h in cols if h[1] >= c[3] - 1]
            if not above:
                return 1e9
            return min(abs(_hc(h) - _hc(c)) + 0.05 * (h[1] - c[3]) for h in above)
        best = min(pool, key=score)
        if score(best) < 60:
            return Located(page, best), ""
        if len(pool) == 1:
            return Located(page, pool[0]), ""
        return None, f"cannot tell which {value!r} is under column {column_label!r} in row {row_label!r}"
    if len(pool) == 1:
        return Located(page, pool[0]), ""
    return None, (f"{value!r} appears {len(pool)} times on page {page}; give row_label and column_label exactly as printed")


# ---------------------------------------------------------------- running the agent on a chunk

@dataclass
class Verified:
    """A fact with the evidence our code located for it."""
    fact: BaseModel
    where: Located
    extra: list[tuple[str, Located, str]] = field(default_factory=list)  # (kind, located, text) for claims/trials


@dataclass
class ChunkResult:
    pages: list[int]
    title: str | None = None
    models: list[Verified] = field(default_factory=list)
    datasets: list[Verified] = field(default_factory=list)
    trained_on: list[Verified] = field(default_factory=list)
    results: list[Verified] = field(default_factory=list)
    findings: list[Verified] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


def verify(doc, out) -> tuple[dict[str, list[Verified]], list[tuple[str, BaseModel, str]]]:
    """Locate the evidence of every fact. Returns the verified facts and the failures with reasons."""
    good: dict[str, list[Verified]] = {"models": [], "datasets": [], "trained_on": [], "results": []}
    bad = []
    good["findings"] = []
    for kind in ("models", "datasets", "trained_on", "findings"):
        for f in getattr(out, kind):
            if len(f.quote.split()) < 5:
                bad.append((kind, f, f"the quote {f.quote!r} is a fragment; quote a whole sentence or clause (5+ words) that states the fact"))
                continue
            loc, why = locate_quote(doc, f.page, f.quote)
            if loc is None:
                bad.append((kind, f, why))
                continue
            v = Verified(f, loc)
            for c in getattr(f, "claims", []) or []:
                if len(c.quote.split()) < 5:
                    continue
                cl, _ = locate_quote(doc, c.page, c.quote)
                if cl is not None:
                    v.extra.append(("claim", cl, c.quote))
            good[kind].append(v)
    for f in out.results:
        loc, why = locate_value(doc, f.page, f.value, f.row_label, f.column_label)
        if loc is None:
            bad.append(("results", f, why))
            continue
        v = Verified(f, loc)
        if f.trials and f.trials_quote:
            tl, _ = locate_quote(doc, f.trials_page or f.page, f.trials_quote)
            if tl is not None:
                v.extra.append(("trials", tl, f.trials_quote))
        good["results"].append(v)
    return good, bad


RESULTS_TASK = ("TASK: extract EVERY result cell on this page that belongs to a LIBERO, CALVIN, SIMPLER or "
                "LIBERO-Plus table — exhaustively, one item per cell, every row and every column, including "
                "baselines and averages. Do not stop early. Return them in `results`; leave models, datasets, "
                "trained_on and findings empty. If the page has no such table, return empty lists.")

CHUNK_TASK = ("TASK: extract models, datasets, trained_on facts and findings from these pages. Leave `results` EMPTY: a "
              "separate pass reads the result tables page by page.")

BENCH_WORDS = re.compile(r"LIBERO|CALVIN|SIMPLER|Simpler|Visual Matching|Variant Aggregation|ABC|Google Robot|WidowX", re.I)
NUMBER = re.compile(r"(?<![\w.])\d{1,3}\.\d{1,2}(?![\w.])")


def result_pages(texts) -> list[int]:
    """Pages that name a benchmark and print many decimal numbers: the result tables."""
    out = []
    for n, t in enumerate(texts, start=1):
        if BENCH_WORDS.search(t) and len(NUMBER.findall(t)) >= 10:
            out.append(n)
    return out


def make_agent(model, schema: Schema, settings: dict | None = None) -> Agent:
    settings = {**(settings or {}), "max_tokens": 32000}  # dense result tables need long outputs
    return Agent(model, output_type=schema.out, instructions=INSTRUCTIONS + "\n\n" + terms_block(schema.terms),
                 retries=3, model_settings=settings)


def chunk_prompt(texts: tuple[str, ...], pages: list[int], known: str, arxiv_id: str, task: str = "") -> str:
    body = "\n".join(f"=== page {n} ===\n{texts[n - 1]}" for n in pages)
    return (f"{task}\n\nPaper arXiv {arxiv_id}. KNOWN ENTITIES already in the knowledge base (reuse these exact names "
            f"for the same entity):\n{known}\n\nPAGES {pages[0]}-{pages[-1]}:\n{body}")


async def run_chunk(agent: Agent, pdf: Path, texts, pages: list[int], known: str, context: int,
                    sem: asyncio.Semaphore, task: str = CHUNK_TASK) -> ChunkResult:
    prompt = chunk_prompt(texts, pages, known, pdf.stem, task)
    guard.check(prompt, context)
    res = ChunkResult(pages)
    async with sem:
        run = await agent.run(prompt)
        res.input_tokens += run.usage.input_tokens
        res.output_tokens += run.usage.output_tokens
        res.requests += run.usage.requests
        est = guard.estimate(prompt)
        if run.usage.input_tokens and run.usage.input_tokens < 0.5 * est:
            res.dropped.append(f"warning: server saw {run.usage.input_tokens} input tokens, we sent ~{est}: truncated?")
        with pdfplumber.open(pdf) as doc:
            good, bad = verify(doc, run.output)
        title = run.output.paper_title
        if bad:
            lines = [f"- {kind}: {f.model_dump_json(exclude_none=True)}\n  PROBLEM: {why}" for kind, f, why in bad]
            fix = ("Our checker could not find the evidence for these items in the PDF:\n" + "\n".join(lines) +
                   "\n\nReturn ONLY corrected versions of these items (fix the quote to be exact text from the page, "
                   "or fix page/value/row_label/column_label so the value can be located). Leave out items you cannot "
                   "fix. Leave paper_title null.")
            try:
                run2 = await agent.run(fix, message_history=run.all_messages())
                res.input_tokens += run2.usage.input_tokens
                res.output_tokens += run2.usage.output_tokens
                res.requests += run2.usage.requests
                with pdfplumber.open(pdf) as doc:
                    good2, bad2 = verify(doc, run2.output)
                for k in good:
                    good[k] += good2[k]
                res.dropped += [f"{k}: {why}" for k, _, why in bad2]
            except Exception as e:  # a failed repair just drops the items
                res.dropped += [f"{k}: {why} (repair failed: {e})" for k, _, why in bad]
    res.title = title
    res.models, res.datasets, res.trained_on, res.results = good["models"], good["datasets"], good["trained_on"], good["results"]
    res.findings = good.get("findings", [])
    return res


async def extract_paper(agent: Agent, pdf: Path, known: str, context: int, pages_per_chunk: int = 5,
                        parallel: int = 6) -> list[ChunkResult]:
    texts = pdftext.pages(pdf)
    n = len(texts)
    # skip the reference list: stop at the page where "References" starts if it is in the second half,
    # but keep appendix pages after it (they often hold result tables)
    chunks = [list(range(s, min(s + pages_per_chunk, n + 1))) for s in range(1, n + 1, pages_per_chunk)]
    sem = asyncio.Semaphore(parallel)
    jobs = [run_chunk(agent, pdf, texts, c, known, context, sem, CHUNK_TASK) for c in chunks]
    jobs += [run_chunk(agent, pdf, texts, [p], known, context, sem, RESULTS_TASK) for p in result_pages(texts)]
    out = list(await asyncio.gather(*jobs))
    for r in out[:len(chunks)]:  # the chunk pass reads facts only; results come from the page pass
        r.results = []
    return out
