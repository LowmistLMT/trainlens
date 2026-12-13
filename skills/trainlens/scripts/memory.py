#!/usr/bin/env python3
"""Recover project history across sessions without writing to experiment directories."""

from __future__ import annotations

import datetime as dt
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _memory as store  # noqa: E402
from _core import EnvelopeParser, dump_json, make_envelope, render_markdown_table  # noqa: E402


def build_parser() -> EnvelopeParser:
    parser = EnvelopeParser(prog="memory", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, help_text in (
        ("init", "Register a local project, goal and optional aliases."),
        ("recall", "Find a unique project and return its latest state per category."),
        ("history", "Read earlier evidence in reverse insertion order."),
        ("record", "Append a sourced result, setback, decision or next step."),
        ("snapshot", "Save a compact comparison and diagnostic summary from local logs."),
    ):
        cmd = commands.add_parser(action, help=help_text)
        cmd.error = parser.error  # Route subcommand parse errors to the same envelope.
        cmd.add_argument("--project", required=action == "init", help="Registered name.")
        cmd.add_argument("--format", choices=("json", "md"), default="json")
        cmd.add_argument("--pretty", action="store_true")
        if action == "init":
            cmd.add_argument("--root", required=True, type=Path)
            cmd.add_argument("--goal", required=True)
            cmd.add_argument("--alias", action="append", default=[])
        elif action == "recall":
            cmd.add_argument("--cwd", type=Path, default=Path.cwd())
            cmd.add_argument("--hint", default="", help="Project name or alias from the request.")
        elif action == "history":
            cmd.add_argument("--limit", type=int, default=10)
            cmd.add_argument("--before", type=int, help="Return entries older than this ID.")
        elif action == "record":
            cmd.add_argument("--kind", required=True,
                             choices=("result", "setback", "decision", "next"))
            cmd.add_argument("--text", required=True)
            cmd.add_argument("--basis", required=True,
                             choices=("measured", "document", "discussion", "hypothesis"))
            cmd.add_argument("--source", required=True, help="Short evidence reference.")
            cmd.add_argument("--file", action="append", default=[],
                             help="Project-relative evidence file to recheck. Repeatable.")
            cmd.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
        else:
            cmd.add_argument("paths", nargs="+", type=Path)
            cmd.add_argument("--metric")
            cmd.add_argument("--mode", choices=("auto", "min", "max"), default="auto")
    return parser


def _record(project: dict, args) -> dict:
    if args.as_of > dt.date.today():
        raise ValueError("Use the date of the observation or proposal, not a future date.")
    if len(args.file) > 5:
        raise ValueError("Choose up to five evidence files per entry.")
    files = {}
    for name in args.file:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Use project-relative evidence paths.")
        files[path.as_posix()] = store.evidence(project, name)
    entry = {"text": store.short(args.text, 500, "text"), "basis": args.basis,
             "source": store.short(args.source, 240, "source"), "fingerprints": files}
    return store.append(project, args.kind, args.as_of.isoformat(), entry)


def _snapshot(project: dict, args) -> dict:
    from _snapshot import snapshot

    root = Path(project["root"])
    paths = [p.expanduser().resolve(strict=True) for p in args.paths]
    watch = store.watch_inputs(project, paths)
    data = snapshot([str(p) for p in paths], args.metric, args.mode)
    sources = [p.relative_to(root).as_posix() for p in paths]
    summary = f"{data['run_count']} runs, {data['ranked_count']} ranked by {data['primary_metric']}"
    if data["ranking"]:
        best = data["ranking"][0]
        summary += f". Best: {best['run_id']} ({best['best_value']})"
    entry = {"text": summary, "source": ", ".join(sources), "basis": "measured",
             "snapshot": data, "watch": watch}
    return store.append(project, "snapshot", dt.date.today().isoformat(), entry)


def run(args) -> dict:
    if args.command == "init":
        return store.register(args.project, args.root, args.goal, args.alias)
    if args.command == "recall" and args.project and args.hint:
        raise ValueError("Choose either --project or --hint.")
    project = store.resolve(args.project, getattr(args, "cwd", Path.cwd()),
                            getattr(args, "hint", ""))
    if not project:
        if args.command == "recall":
            return {}
        raise ValueError("No matching project. Use init or specify a registered --project.")
    if args.command == "recall":
        return store.read(project)
    if args.command == "history":
        return store.read(project, limit=args.limit, before=args.before)
    if args.command == "record":
        return _record(project, args)
    return _snapshot(project, args)


def markdown(envelope: dict) -> str:
    data = envelope["data"]
    lines = [envelope["summary"]]
    if "goal" in data:
        lines.extend(["", data["goal"]])
    rows = []
    for entry in data.get("entries", []):
        label = entry["basis"]
        if entry.get("stale"):
            label += " (stale)"
        elif entry.get("unchecked"):
            label += " (unchecked)"
        rows.append([entry["id"], entry["as_of"], entry["kind"], label,
                     entry["text"], entry["source"]])
    if rows:
        lines.extend(["", render_markdown_table(
            ["ID", "As of", "Kind", "Basis", "Note", "Source"], rows)])
    return "\n".join(lines)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = run(args)
        if not data:
            summary = "No unique project match."
        elif "entries" in data:
            summary = f"{data['project']} — {len(data['entries'])} of {data['total']} entries."
        elif "added" in data:
            verb = "Recorded" if data["added"] else "Already recorded"
            summary = f"{verb} entry {data['id']} for {data['project']}."
        else:
            summary = f"Registered {data['project']}."
        stale = [str(e["id"]) for e in data.get("entries", []) if e.get("stale")]
        warnings = ["Evidence changed or missing for entries " + ", ".join(stale)] if stale else []
        if any(e.get("unchecked") for e in data.get("entries", [])):
            warnings.append("Large snapshot not rechecked. Scan again for current results.")
        envelope = make_envelope("memory", True, summary, data, warnings)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        envelope = make_envelope("memory", False, str(exc), {}, [])
    print(markdown(envelope) if args.format == "md" else dump_json(envelope, pretty=args.pretty))
    return 0 if envelope["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
