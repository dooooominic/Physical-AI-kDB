"""Rebuild contested result rows over the whole lake with the same strict rule `ingest` uses.

For each result, earlier papers' results with the same model, suite, task, embodiment, perturbation and
metric that differ by >= 1 point (>= 0.15 below 10) are judged by the model; genuine disagreements become
contested rows (claim = the older paper's value, disputed_by = the newer one's)."""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kdb_tools import config
from kdbagent import lake as KL
from kdbagent.ingest import CLS, Registry, candidate_disputes, judge, short_hash, upsert

ROOT = Path(__file__).resolve().parent.parent
cfg = config.load(ROOT / "kdb.toml")
ctx = KL.open_context(ROOT / "kdb.toml", ROOT / "kdb", model=cfg.model)
reg = Registry(ctx)
results = {r["iri"]: r for r in reg.kt.query_objects(CLS["result"], None, 1000)}
results.update({r["iri"]: r for r in reg.kt.query_objects(CLS["result"], {"perturbation": ""}, 1000)})
con = ctx.lake.con
cols = [d[0] for d in con.execute("SELECT * FROM results LIMIT 0").description]
import json
allrows = {}
for row in con.execute("SELECT * FROM results").fetchall():
    r = dict(zip(cols, row)); r["evidence"] = json.loads(r["evidence"]); allrows[r["iri"]] = r
pairs, seen = [], set()
for r in allrows.values():
    for old, new in candidate_disputes(reg, {r["iri"]: r}):
        key = (old["iri"], new["iri"])
        if key not in seen:
            seen.add(key); pairs.append((old, new))
print(len(pairs), "candidate pairs")
model, settings = config.model_from(cfg), config.settings_from(cfg)
rows = {}
async def go():
    for i in range(0, len(pairs), 40):
        keep, _ = await judge(model, settings, pairs[i:i + 40])
        for old, new, reason in keep:
            iri = f"{ctx.iri_base}contested/{short_hash(old['iri'], new['iri'])}"
            ev = new["evidence"][0] if isinstance(new["evidence"], list) else json.loads(new["evidence"])[0]
            rows[iri] = {"iri": iri, "claim": f"{old['iri']}#evidence/0", "disputed_by": [f"{new['iri']}#evidence/0"],
                         "evidence": [ev]}
            print("contested:", old["title"][:90], "<-", new["title"][:90], "|", reason[:120])
asyncio.run(go())
print(len(upsert(ctx, "contested", list(rows.values()))), "contested rows written")
ctx.lake.close()
