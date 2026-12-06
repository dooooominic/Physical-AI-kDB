# Physical AI kDB — team `kz2206`

A Pydantic AI agent that compiles 30 vision-language-action (VLA) papers into a grounded Knowledge DB
(kDB types in `kdb/`, instances in the DuckLake lake in `lake/`), built on the course
[starter](https://github.com/pantelis/physical-ai-kdb). Every row cites the exact sentence or table
value, page and bbox it rests on, highlighted in `kdb/annotated/<arxiv-id>.pdf`; `okf-validate` and
`okf-ground` pass on the whole kDB.

## Setup

```bash
uv sync
export OPENROUTER_API_KEY=...          # never written to a file; kdb.toml names the variable
scripts/download_papers.sh             # the 31 PDFs at the exact arXiv versions -> kdb/papers/
```

`kdb.toml` points at OpenRouter (`anthropic/claude-haiku-5.5`, a paid model with a credit limit on the
key). Any OpenAI-compatible server works by changing `base_url`, `model` and `context`.

How the kDB was built (already done in this repository):

```bash
uv run kdb lake init --team kz2206
uv run okf-seed kdb                                         # seed ontologies
uv run okf-seed kdb --spec ontology_ext/vla-benchmarks.yaml # our extension (CALVIN splits, SIMPLER protocols)
scripts/ingest_all.sh                                       # 30 papers, one `kdb ingest` each, kDB committed after each
uv run okf-validate kdb && uv run okf-ground kdb
```

## Commands

| Command | What it does |
|---|---|
| `kdb ingest <pdf>` | Registers the PDF (`RegisterMedia`), extracts facts, writes rows (`UpsertObjects`), highlights every quote/value, registers the annotated copy, checks the rows it wrote, commits `kdb/`. |
| `kdb ask "<question>"` | Answers from the lake only; every sentence cites a row and evidence entries (paper, page, quote or table value). Says so when the lake has no answer. |
| `kdb ask --show "<q>"` | Also renders each cited region from the annotated PDF (highlight + red box) to `show/q<N>/*.png` and opens them. |
| `kdb ask --save "<q>"` | Files the answer as an `analyses` row (question, answer, `drew_on`, evidence); it is kept only if `okf-validate` and `okf-ground` pass on it, otherwise the action is reverted. |
| `kdb history [--paper <arxiv-id>]` | Past questions, answers, citations, model, tokens, kDB commit and lake snapshot (SQLite `history.sqlite`, which also stores the full conversation). |
| `kdb export "<folder>"` | Exports the lake (catalog, data, media, `manifest.json`). Check with `uv run okf-restore <folder> restored`. |

## Design

**Ingest agent** (`kdbagent/extract.py`, `kdbagent/ingest.py`)

- Page text is read column by column (`kdbagent/pdftext.py`), so two-column papers and side-by-side
  tables are not interleaved. Papers are read 5 pages per call, chunks in parallel; every prompt's size
  is checked with `kdb_tools.guard` and the server's `input_tokens` is compared with the estimate.
- The output is typed (Pydantic): models, datasets, trained_on links, results. Ontology terms
  (benchmark, suite, task, embodiment, perturbation, collection, role) are `Literal` enums built
  from the Term pages, so the model cannot invent a term.
- Our code verifies every item: quotes with `kdb_tools.locate.find_quote` (wrong page → the right
  page is found); table values by geometry — the value must be a whole token on the same line as the
  printed row label and under the printed column header, which resolves repeated labels such as
  three "OpenVLA-OFT (ours)" rows. A result is kept only if its benchmark is named on that page.
  Failures go back to the model once with the reason; what still fails is dropped.
- Our code, not the model, resolves names (normalized title/alias match; decorations such as
  "(fine-tuned)" or "(ours)" stripped), merges facts into one row per entity, appends evidence
  (lists sent whole), writes deterministic IRIs (re-ingesting matches existing rows), highlights,
  registers the annotated copy and submits `UpsertObjects` (dry run, then submit). Unchanged rows are
  not written.
- Contested results: a new result for the same model, suite, embodiment, perturbation and metric that
  differs from an earlier paper's result is judged by the model (same setup or not); a genuine
  disagreement becomes a `contested` row (`claim` = earlier `…#evidence/0`, `disputed_by` = newer).
  Nothing is overwritten.

**Ask agent** (`kdbagent/ask.py`): read-only tools — `search_entities`, `find_results` (by ontology
term, narrower terms included, by model, paper, metric, perturbation), `training_links`, `contested`,
`read_row` (indexed evidence) and read-only `sql`. The output is a list of claims citing row IRIs and
evidence indexes; a validator rejects claims citing missing rows/entries. Unanswerable →
`answerable=false`, printed as a refusal.

**Ontology extension** (`ontology_ext/vla-benchmarks.yaml`, extra credit): CALVIN splits (D→D,
ABCD→D, ABC→D) and SIMPLER protocols (Visual Matching, Variant Aggregation), each narrower than the
seed benchmark term and defined by a highlighted quote, so results from different splits are never
compared.

## Submissions

- **Submission 1** — kDB git tag `submission-1`; lake export `exports/submission-1/kz2206-<snapshot>`.
  No row cites LIBERO-Plus (2510.13626); its PDF is in `kdb/papers/` because the seed ontology quotes it.
- **Submission 2** — one `uv run kdb ingest kdb/papers/2510.13626.pdf`; kDB tag `submission-2`; new
  export; findings report `reports/findings-2510.13626.md` (drafted by `scripts/findings.py` from
  `okf-diff --snapshots`, `okf-diff --git` and the ingest report).

Verify an export: `uv run okf-restore <export> restored && uv run okf-validate kdb --lake-config restored/kdb.toml && uv run okf-ground kdb --lake-config restored/kdb.toml`.

## Demo cheat sheet

```bash
export OPENROUTER_API_KEY=...
uv run kdb ask "What datasets was Octo pretrained on?"
uv run kdb ask --show "Compare OpenVLA-OFT and pi0 on LIBERO-Long."            # multi-paper, opens highlights
uv run kdb ask "How robust is OpenVLA-OFT to camera viewpoint changes?"         # after Submission 2
uv run kdb ask "What GPU does RT-3 need?"                                       # unanswerable -> refusal
uv run kdb ask --save "Which models report CALVIN ABC->D average length?"      # analyses row, validated
uv run okf-validate kdb && uv run okf-ground kdb
uv run kdb history
uv run kdb history --paper 2502.19645
```

Tests run offline: `uv run pytest`.
