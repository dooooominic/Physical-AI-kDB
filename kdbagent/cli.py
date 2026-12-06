"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError

from . import ask, ingest
from . import lake as KL


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--verbose", action="store_true", help="list the items dropped because their evidence was not found")
    i.add_argument("--no-commit", action="store_true", help="do not commit the kDB after the ingest")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("--paper", help="only questions whose answers cite this arXiv id")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "history":
            from . import history
            print(history.listing(toml, args.paper))
            return 0
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0


def _ask(toml: Path, root: Path, args) -> int:
    import subprocess
    from . import history
    cfg = config.load(toml)
    guard.check(args.question, cfg.context)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        deps = ask.Deps(ctx)
        agent = ask.make_agent(config.model_from(cfg), config.settings_from(cfg))
        from pydantic_ai.usage import UsageLimits
        from pydantic_ai.exceptions import UsageLimitExceeded
        try:
            run = agent.run_sync(args.question, deps=deps,
                                 usage_limits=UsageLimits(request_limit=10, input_tokens_limit=100_000))
        except UsageLimitExceeded:
            from pydantic_ai.usage import RunUsage
            out = ask.Answer(answerable=False, note="no grounded answer was found within the per-question budget")
            text = ask.render(out, [])
            print(text)
            history.record(toml, root, question=args.question, answer=out, rendered=text, cites=[], model=cfg.model,
                           usage=RunUsage(), snapshot=ctx.lake.snapshot(), conversation="[]")
            return 0
        out = run.output
        cites = ask.citations(deps, out)
        text = ask.render(out, cites)
        print(text)
        saved = None
        if args.save:
            saved = save_analysis(ctx, args.question, out, cites)
        snap = ctx.lake.snapshot()
        hid = history.record(toml, root, question=args.question, answer=out, rendered=text, cites=cites,
                             model=cfg.model, usage=run.usage, snapshot=snap,
                             conversation=run.all_messages_json().decode(), saved_iri=saved)
        print(f"\n[history #{hid}; {run.usage.input_tokens} in / {run.usage.output_tokens} out tokens; lake snapshot {snap}]")
        if args.show and cites:
            paths = ask.show(root, cites, toml.absolute().parent / "show" / f"q{hid}")
            for p_ in paths:
                print(f"highlight: {p_}")
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            for p_ in paths:
                subprocess.run([opener, str(p_)], check=False, capture_output=True)
    finally:
        ctx.lake.close()
    return 0


def save_analysis(ctx, question: str, out, cites: list[dict]) -> str | None:
    """File the answer back as an analyses row, then check it with okf-validate and okf-ground. If either
    reports an error, the action is reverted and nothing is saved."""
    import hashlib
    from kdb_tools.actions.objects import UpsertObjects
    from kdb_tools.actions import REGISTRY
    from kdb_tools.tools import KdbTools
    if not out.answerable or not cites:
        print("not saved: the knowledge base does not contain the answer, so there is nothing grounded to save")
        return None
    iri = f"{ctx.iri_base}analyses/{hashlib.sha1(question.strip().lower().encode()).hexdigest()[:12]}"
    evidence, seen = [], set()
    for c in cites:
        e = {k: c[k] for k in ("sha256", "page", "bbox") if c.get(k) is not None}
        if c.get("quote"):
            e["quote"] = c["quote"]
        if c.get("value") is not None:
            e["value"] = c["value"]
        key = json.dumps(e, sort_keys=True)
        if key not in seen:
            seen.add(key)
            evidence.append(e)
    drew_on = list(dict.fromkeys(c.object for c in out.claims))
    row = {"iri": iri, "title": question.strip()[:150], "question": question.strip(),
           "answer": " ".join(c.text for c in out.claims), "drew_on": drew_on, "evidence": evidence}
    params = {"class_iri": "https://kdb.aegean.ai/vla/classes/analysis", "rows": [row]}
    act = UpsertObjects()
    aid = act.submit(ctx, params, act.dry_run(ctx, params))
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"analyses/{iri}"])
    if checked.errors:
        if aid:
            REGISTRY["RevertAction"]().submit(ctx, {"action_id": aid})
        for p_ in checked.errors:
            print(f"not saved: {p_.rule} {p_.message}")
        return None
    print(f"saved as {iri} (okf-validate and okf-ground pass)")
    return iri


def _ingest(toml: Path, root: Path, args) -> int:
    import subprocess, time
    cfg = config.load(toml)
    ctx = KL.open_context(toml, root, model=cfg.model)
    t0 = time.time()
    try:
        done = ingest.ingest(ctx, args.pdf, config.model_from(cfg), config.settings_from(cfg), cfg.context,
                             origin=args.origin)
        snap = ctx.lake.snapshot()
    finally:
        ctx.lake.close()
    s = done.stats
    print(f"{done.paper.arxiv_id}: {len(done.rows)} rows written in {time.time() - t0:.0f}s "
          f"(models {s.get('models')}, datasets {s.get('datasets')}, trained_on {s.get('trained_on')}, "
          f"results {s.get('results')}, contested {s.get('contested')}; {s.get('dropped')} unverified items dropped; "
          f"{s.get('input_tokens')} in / {s.get('output_tokens')} out tokens; lake snapshot {snap})")
    rep = toml.absolute().parent / "reports" / f"ingest-{done.paper.arxiv_id}.json"
    rep.parent.mkdir(exist_ok=True)
    rep.write_text(json.dumps({"paper": done.paper.arxiv_id, "lake_snapshot_after": snap, "stats": s,
                               "rows_written": done.rows, "contested": done.stats.get("contested_detail", []),
                               "dropped": done.dropped,
                               "check_errors": [p_.__dict__ for p_ in done.checked.errors]}, indent=1))
    for d in done.dropped[:15] if args.verbose else []:
        print("  dropped:", d)
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    if not args.no_commit and subprocess.run(["git", "-C", str(root), "rev-parse"], capture_output=True).returncode == 0:
        subprocess.run(["git", "-C", str(root), "add", "-A", "."], check=False)
        subprocess.run(["git", "-C", str(root), "commit", "-q", "-m",
                        f"ingest {done.paper.arxiv_id} (lake snapshot {snap})"], check=False)
    return 1 if done.checked.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
