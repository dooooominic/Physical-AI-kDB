# Reading a paper longer than the context window

A converted paper runs 25k–35k tokens (LIBERO-Plus with its appendix is ~60k), so the ingest agent never
sees a whole paper at once. This note describes what it keeps between chunks and how it detects a
contradiction with a row it can no longer see.

## What each call sees

- **Fact pass:** 5 pages per call, read column by column so two-column text and side-by-side tables are
  not interleaved. Chunks run in parallel.
- **Table pass:** one call per page that names a benchmark and prints ≥10 decimal numbers. The call is
  asked for every cell on that page, so a long results appendix is read page by page and never truncated.
- Every prompt is size-checked before it is sent (`kdb_tools.guard`), and the server's reported
  `input_tokens` is compared with our estimate to catch silent truncation.

## What is kept between chunks

The model keeps nothing between calls; our code keeps the state:

1. **The entity registry** — every model, dataset and paper row already in the lake, with titles and
   aliases. Each call gets the compact list of known names ("KNOWN ENTITIES") and is told to reuse them.
   After extraction, our code resolves each name by normalized title/alias match (π0 = pi0 = pi_0,
   decorations like "(fine-tuned)" removed). So two chunks that both mention OpenVLA write to one row,
   and a later paper's mention lands on the row an earlier paper created.
2. **The ontology** — the Term pages become `Literal` enums in the output schema, so every chunk uses
   the same condition vocabulary.
3. **Deterministic IRIs** — results are keyed by paper, page and the bbox of the cell, links by
   (model, dataset, role). Re-reading the same cell from two chunks, or re-ingesting a paper, gives the
   same IRI, so nothing is duplicated.
4. **Verified evidence only** — every quote and value is located in the PDF by our code before it is
   kept; the evidence (page + bbox) is the state, not the model's memory of it.

## Detecting a contradiction with a row the agent cannot see

The agent does not need to *remember* earlier rows; the lake is queried for them after extraction:

- **Numbers:** for each new result, our code queries the lake for results with the same model, suite,
  embodiment, perturbation and metric from other papers. Pairs that differ (≥1 point, or ≥0.15 for
  CALVIN average length) go to a judge call with both rows' titles (which carry the setting), and only
  pairs it calls the same setup become `contested` rows. The older paper's statement is the `claim`.
- **Statements:** for every model the new paper touches, the earlier papers' quoted statements in that
  model's evidence (up to 40) are put next to the new paper's statements and findings, and a judge call
  lists pairs where the new one contradicts or supersedes the old (agreement is excluded).

Because both checks read from the lake, they work however far back the earlier row was written, and
`contested` rows point to exact evidence entries (`<row IRI>#evidence/<i>`) so both sources stay
visible. Nothing is overwritten.
