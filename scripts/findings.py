"""Draft the Submission 2 findings report from the actual changes.

usage: uv run python scripts/findings.py <snapshot-before> <snapshot-after> <git-rev-before> [arxiv-id]

It runs okf-diff on the lake snapshots and on the kDB git history, reads reports/ingest-<id>.json,
and writes reports/findings-<id>.md: every changed row with its action, every changed page/file,
and every contested row with both sources and the judge's reason.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args) -> str:
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout


def main() -> None:
    before, after, rev = sys.argv[1], sys.argv[2], sys.argv[3]
    arxiv = sys.argv[4] if len(sys.argv) > 4 else "2510.13626"
    lake_diff = run("uv", "run", "okf-diff", "kdb", "--lake-config", "kdb.toml", "--snapshots", before, after)
    git_diff = run("uv", "run", "okf-diff", "kdb", "--git", rev, "HEAD")
    files = run("git", "-C", "kdb", "diff", "--stat", rev, "HEAD")
    rep = json.loads((ROOT / "reports" / f"ingest-{arxiv}.json").read_text())

    sys.path.insert(0, str(ROOT))
    from kdbagent import lake as KL
    ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
    con = ctx.lake.con
    papers = {m: a for a, m in con.execute("SELECT arxiv_id, media FROM papers").fetchall()}

    def describe(ref: str) -> str:
        iri, _, idx = ref.partition("#evidence/")
        for table in ("results", "models", "datasets", "trained_on"):
            row = con.execute(f"SELECT * FROM {table} WHERE iri = ?", [iri]).fetchone()
            if row:
                cols = [d[0] for d in con.description]
                r = dict(zip(cols, row))
                ev = json.loads(r["evidence"])[int(idx)]
                what = f'"{ev["quote"]}"' if ev.get("quote") else f"table value {ev.get('value')}"
                return f"{r.get('title') or iri} — arXiv {papers.get(ev['sha256'])} p.{ev['page']}: {what}"
        return ref

    out = [f"# Findings: ingest of arXiv {arxiv} (LIBERO-Plus)", "",
           f"Lake snapshots {before} → {after}; kDB git {rev[:8]} → HEAD.", "",
           "## Summary", "",
           f"- Rows written: {len(rep['rows_written'])} ({json.dumps({k: v for k, v in rep['stats'].items() if k in ('models', 'datasets', 'trained_on', 'results', 'contested')})})",
           f"- Unverified items dropped by the evidence checker: {len(rep['dropped'])}", "",
           "## Contested rows (claims the new paper contradicts)", ""]
    for c in rep["contested"]:
        out += [f"- `{c['iri']}`",
                f"  - earlier claim: {describe(c['claim'])}",
                *[f"  - disputed by: {describe(d)}" for d in c["disputed_by"]],
                f"  - why: {c['reason']}"]
    if not rep["contested"]:
        out.append("- none")
    out += ["", "## Changed rows (okf-diff --snapshots)", "", "```", lake_diff.strip(), "```", "",
            "## Changed pages and files (okf-diff --git, git diff --stat)", "", "```", git_diff.strip(), "",
            files.strip(), "```"]
    path = ROOT / "reports" / f"findings-{arxiv}.md"
    path.write_text("\n".join(out) + "\n")
    print(path)


if __name__ == "__main__":
    main()
