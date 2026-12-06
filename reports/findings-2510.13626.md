# Findings: one `ingest` of LIBERO-Plus (arXiv 2510.13626v3) — team kz2206

**Before:** kDB tag `submission-1`, lake snapshot 288. **After:** kDB tag `submission-2`, lake snapshot 296.
Command: `uv run kdb ingest kdb/papers/2510.13626.pdf` (one run, one kDB commit `ingest 2510.13626 (lake snapshot 296)`).
`okf-validate` and `okf-ground`: 0 errors, 0 warnings before and after. Full listings:
`reports/okf-diff-snapshots-288-296.txt` (every row, with its action id) and `reports/okf-diff-git-submission-1-HEAD.txt`.

## 1. Pages and files that changed (okf-diff --git)

| Change | Why |
|---|---|
| `annotated/2510.13626.pdf` changed | New highlights, one per quote and table value the new rows cite, added to the copy that already held the seed-ontology highlights. |
| 114 pages unchanged | The paper added no Term, Class or Property: its perturbation dimensions are already seed terms. No page was rewritten (no `generated` stamp changed). |

## 2. Rows that changed (okf-diff --snapshots 288 296), all from the logged actions of this ingest

| Table | Rows | Why |
|---|---|---|
| `kdb.media` | +2 | The PDF (`661de08e…`) and its annotated copy (`cd9dc65f…`, `annotates` = the PDF) — `RegisterMedia`. |
| `papers` | +1 | `papers/2510.13626`: title, arXiv id, version v3, media hash. |
| `results` | +405 | Every cell of Table 1 (p.3, 80 rows), Table 2 (p.9, 88) and the per-suite appendix table (p.31–32, 237): 10 models × {Original, Camera, Robot, Language, Light, Background, Noise, Layout, Total}. "Original" cells are clean LIBERO results (`perturbation` empty, benchmark/suite LIBERO); perturbation cells use benchmark/suite LIBERO-Plus and the seed perturbation term; "Total" uses the parent term `perturbation`. Drop rows (↓) are not results. |
| `models` | +6 new | OpenVLA-OFT_w, OpenVLA-OFT_m, WorldVLA, RIPT-VLA (evaluated in the paper); **`Ours`** and **`<UNKNOWN>`** are extraction errors (see §5). |
| `models` | 9 updated | Evidence appended (lists sent whole; earlier entries untouched): OpenVLA (+5), OpenVLA-OFT (+5), NORA (+5), UniVLA (+5), π0 (+4), π0-FAST (+3), FAST (+1), CogACT (+1), Prismatic-7B (+1). The new entries are the paper's descriptions of each model and its findings (brittle generalization; language largely ignored). |
| `datasets` | 2 updated | LIBERO (+2 evidence: the benchmark the perturbations are built on), Open X-Embodiment Dataset (+1: OpenVLA's pretraining data). |
| `trained_on` | +1, 3 updated | New: OpenVLA-OFT_m → LIBERO (fine-tuning). Evidence added: OpenVLA → OXE (pretraining), NORA → OXE (pretraining), OpenVLA-OFT → LIBERO (fine-tuning). |
| `contested` | +5 | See §3. |

No row was deleted and no existing column value other than appended evidence changed.

## 3. Claims the new paper contradicts or supersedes (the 5 `contested` rows)

Each row keeps both sources; `claim` is the earlier statement and `disputed_by` the LIBERO-Plus statement
(p.3, Finding 1: "Across all perturbation factors, current VLAs exhibit brittle generalization."), which LIBERO-Plus
backs with Table 1, e.g. camera-viewpoint success falling to 1.1% (OpenVLA), 59.7% (OpenVLA-OFT), 4.0% (NORA), 4.3% (UniVLA), 66.4% (π0-FAST).

| Row | Earlier claim (source) | Relation |
|---|---|---|
| `contested/8dcbe7f9c5` | OpenVLA-OFT "sets a new state of the art on the LIBERO simulation benchmark" (2502.19645 p.1) | superseded: state of the art on clean LIBERO, but 97.1% → 37.2% under robot-initial-state perturbation |
| `contested/7b31004cce` | OpenVLA "achieves state-of-the-art performance" (2505.19789 p.4) | superseded: 76.5% clean → 1.1% under camera change |
| `contested/9106b37d23` | NORA "outperforms existing large-scale VLA models, achieving better task performance" (2504.19854 p.1) | superseded: 87.9% clean → 4.0% camera, 17.6% noise |
| `contested/dd04094b60` | UniVLA "exhibits superior performance across all benchmarked tasks" (2505.06111 p.6) | superseded: 95.2% clean → 4.3% camera, 25.3% noise |
| `contested/b1eb0de214` | π0-FAST "match[es] the performance of diffusion VLAs" (2501.09747 p.1) | superseded: 85.5% clean → 24.8% robot-state |

**Numbers checked but not contested.** The "Original" column agrees with the earlier papers for every model already in
the kDB (OpenVLA 76.5, OpenVLA-OFT 97.1, π0 94.2, π0-FAST 85.5, UniVLA 95.2, NORA 87.9 = NORA-LONG in 2504.19854), so
no numeric `contested` row was written for them.

**Not recorded as a row (judge did not confirm):** LIBERO-Plus's language finding ("models tend to ignore language
instructions completely", p.3–4; OpenVLA-OFT unchanged on LIBERO-Object without valid language) also goes against
earlier statements about language following (e.g. π0/FAST, 2501.09747). It is in the kDB as evidence on the model rows,
so `ask` cites it, but no `contested` row was written for it.

## 4. What did not change

The other 30 papers' rows, the 18 earlier `contested` rows, every ontology page, and every other annotated PDF are unchanged.

## 5. Known defects of this ingest (left as written, because the submission is one ingest)

- `models/ours` ("Ours", 8 Table 1 results) is LIBERO-Plus's own fine-tuned model, which the paper never names; `models/unknown` ("<UNKNOWN>") has no evidence and no rows point at it. Both should be merged or removed in a follow-up.
- 4 extracted quotes were dropped because they are not on the page word for word (subscripts such as π₀ break the match).
