"""Merge duplicate model/dataset rows into their canonical row, through logged actions.

usage: uv run python scripts/merge_entities.py "<duplicate title>=<canonical title>" ... [--alias]
With --alias the duplicate's title is kept as an alias of the canonical row. Rows that point at the
duplicate (results.model, trained_on.model/dataset) are moved to the canonical row; trained_on rows are
re-keyed (new IRI, evidence merged) and the old ones deleted; the duplicate's evidence is merged in.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kdb_tools.actions import REGISTRY
from kdbagent import lake as KL
from kdbagent.ingest import CLS, merge_refs, slug

ROOT = Path(__file__).resolve().parent.parent
ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb")
con = ctx.lake.con
Up, Del = REGISTRY["UpsertObjects"](), REGISTRY["DeleteObjects"]()


def submit(act, params):
    act.submit(ctx, params, act.dry_run(ctx, params))


def row(table, title):
    cur = con.execute(f"SELECT * FROM {table} WHERE title = ?", [title])
    r = cur.fetchone()
    return dict(zip([d[0] for d in cur.description], r)) if r else None


keep_alias = "--alias" in sys.argv
for pair in [a for a in sys.argv[1:] if "=" in a]:
    dup_t, can_t = pair.split("=", 1)
    for table, klass in (("models", "model"), ("datasets", "dataset")):
        dup, can = row(table, dup_t), row(table, can_t)
        if dup and can:
            break
    else:
        print("skip (not found):", pair)
        continue
    import json
    ev = merge_refs(json.loads(can["evidence"] or "[]"), json.loads(dup["evidence"] or "[]"))
    patch = {"iri": can["iri"], "evidence": ev}
    if keep_alias:
        patch["aliases"] = list(can["aliases"] or []) + [dup_t] + [a for a in (dup["aliases"] or []) if a not in (can["aliases"] or [])]
    if klass == "dataset":
        patch["collection"] = list(dict.fromkeys(list(can["collection"] or []) + list(dup["collection"] or [])))
    # results
    if klass == "model":
        rs = [r[0] for r in con.execute("SELECT iri FROM results WHERE model = ?", [dup["iri"]]).fetchall()]
        if rs:
            submit(Up, {"class_iri": CLS["result"], "rows": [{"iri": i, "model": can["iri"]} for i in rs]})
    # trained_on
    col = "model" if klass == "model" else "dataset"
    cur = con.execute(f"SELECT iri, model, dataset, role, evidence FROM trained_on WHERE {col} = ?", [dup["iri"]])
    olds = cur.fetchall()
    for iri, m, d, role, tev in olds:
        m2, d2 = (can["iri"], d) if klass == "model" else (m, can["iri"])
        mt = con.execute("SELECT title FROM models WHERE iri=?", [m2]).fetchone()[0]
        dt = con.execute("SELECT title FROM datasets WHERE iri=?", [d2]).fetchone()[0]
        new_iri = f"{ctx.iri_base}trained-on/{slug(mt)}--{slug(dt)}--{role.rsplit('/', 1)[-1]}"
        ex = con.execute("SELECT evidence FROM trained_on WHERE iri=?", [new_iri]).fetchone()
        merged = merge_refs(json.loads(ex[0]) if ex else [], json.loads(tev))
        submit(Up, {"class_iri": CLS["trained-on"], "rows": [{"iri": new_iri, "model": m2, "dataset": d2, "role": role, "evidence": merged}]})
    if olds:
        submit(Del, {"class_iri": CLS["trained-on"], "iris": [o[0] for o in olds],
                     "reason": f"re-keyed: {dup_t} is the same entity as {can_t}"})
    # contested rows citing the duplicate's evidence would break; there are none for these rows
    submit(Del, {"class_iri": CLS[klass], "iris": [dup["iri"]], "reason": f"duplicate of {can_t} (one entity, one row)"})
    submit(Up, {"class_iri": CLS[klass], "rows": [patch]})
    print("merged", dup_t, "->", can_t)
ctx.lake.close()
