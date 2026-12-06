"""The question history: a SQLite file beside the kDB (history.sqlite next to kdb.toml).

Each entry records the question, the answer, its citations, the model, token counts, the kDB git
commit and the lake snapshot it was answered from, and the full conversation with the model, so a
later ingest can show which answers depended on rows that changed.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL,
  question TEXT NOT NULL,
  answerable INTEGER NOT NULL,
  answer TEXT NOT NULL,          -- the rendered answer
  answer_json TEXT NOT NULL,     -- the structured Answer
  citations TEXT NOT NULL,       -- JSON list: row, paper, page, bbox, quote/value
  papers TEXT NOT NULL,          -- space-separated arXiv ids cited, for history --paper
  model TEXT,
  input_tokens INTEGER, output_tokens INTEGER, requests INTEGER,
  kdb_commit TEXT, lake_snapshot INTEGER,
  conversation TEXT,             -- every message exchanged with the model, as JSON
  saved_iri TEXT                 -- the analyses row, when ask --save filed it
)"""


def db(config: Path) -> sqlite3.Connection:
    con = sqlite3.connect(Path(config).absolute().parent / "history.sqlite")
    con.execute(SCHEMA)
    return con


def kdb_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def record(config: Path, root: Path, *, question, answer, rendered, cites, model, usage, snapshot, conversation,
           saved_iri=None) -> int:
    con = db(config)
    papers = " ".join(sorted({c["paper"] for c in cites if c.get("paper")}))
    cur = con.execute(
        "INSERT INTO history (at, question, answerable, answer, answer_json, citations, papers, model, input_tokens,"
        " output_tokens, requests, kdb_commit, lake_snapshot, conversation, saved_iri) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, int(answer.answerable), rendered,
         answer.model_dump_json(), json.dumps(cites), papers, model, usage.input_tokens, usage.output_tokens,
         usage.requests, kdb_commit(root), snapshot, conversation, saved_iri))
    con.commit()
    return cur.lastrowid


def listing(config: Path, paper: str | None = None, full: bool = False) -> str:
    con = db(config)
    sql = "SELECT id, at, question, answer, citations, model, input_tokens, output_tokens, kdb_commit, lake_snapshot, saved_iri FROM history"
    args = []
    if paper:
        sql += " WHERE (' ' || papers || ' ') LIKE ?"
        args.append(f"% {paper} %")
    rows = con.execute(sql + " ORDER BY id", args).fetchall()
    if not rows:
        return "no questions yet" + (f" that cite {paper}" if paper else "")
    out = []
    for i, at, q, ans, cites, model, tin, tout, commit, snap, saved in rows:
        cites = json.loads(cites)
        out.append(f"#{i} {at}  [{model}; {tin} in / {tout} out tokens; kDB {(commit or '?')[:8]}, lake snapshot {snap}]")
        out.append(f"Q: {q}")
        out.append("A: " + ans.replace("\n", "\n   "))
        if not full:
            out.append("   citations: " + (", ".join(sorted({f"{c['paper']} p.{c['page']}" for c in cites})) or "none"))
        if saved:
            out.append(f"   saved as {saved}")
        out.append("")
    return "\n".join(out)
