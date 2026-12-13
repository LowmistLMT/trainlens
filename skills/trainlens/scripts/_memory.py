"""Project-scoped, local experiment history. Only init and append can write."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Optional


def _home() -> Path:
    return Path(os.environ.get("TRAINLENS_HOME") or "~/.trainlens").expanduser().resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _check_location(root: Path) -> None:
    home = _home()
    if _inside(home, root) or _inside(root, home):
        raise ValueError("Choose a private TRAINLENS_HOME outside the project.")


@contextmanager
def _connect(*, create: bool = False, write: bool = False) -> Iterator[sqlite3.Connection]:
    home = _home()
    path = home / "memory.sqlite3"
    if create:
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600, exist_ok=False)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a private memory database. Register a project with init.")
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db


def short(value: str, limit: int, label: str) -> str:
    value = " ".join(value.split())
    if not value or len(value) > limit:
        raise ValueError(f"{label} must contain 1–{limit} characters.")
    return value


def register(name: str, root: Path, goal: str, aliases: list[str]) -> dict:
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir() or root == Path.home() or root == root.parent:
        raise ValueError("Choose a specific project directory.")
    _check_location(root)
    name = short(name, 80, "project")
    goal = short(goal, 400, "goal")
    aliases = sorted({short(a, 80, "alias") for a in aliases})
    values = (name, str(root), goal, json.dumps(aliases, ensure_ascii=False))
    with _connect(create=True, write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS projects (
            name TEXT PRIMARY KEY, root TEXT UNIQUE, goal TEXT, aliases TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY, project TEXT, kind TEXT, as_of TEXT, body TEXT)""")
        db.execute("""CREATE INDEX IF NOT EXISTS by_project
            ON entries(project, kind, as_of, id)""")
        for row in db.execute("SELECT * FROM projects"):
            if tuple(row) == values:
                break
            if row["root"] == str(root) or row["name"].casefold() == name.casefold():
                raise ValueError("Project or root already registered with different details.")
        else:
            db.execute("INSERT INTO projects VALUES (?, ?, ?, ?)", values)
    return {"project": name, "root": str(root), "goal": goal, "aliases": aliases}


def _matches(hint: str, name: str) -> bool:
    # A Latin alias may touch Chinese text, but not a longer identifier.
    pattern = r"(?<![a-z0-9_])" + re.escape(name.casefold()) + r"(?![a-z0-9_])"
    return re.search(pattern, hint.casefold()) is not None


def resolve(name: Optional[str], cwd: Path, hint: str = "") -> Optional[dict]:
    """Do not pick the most recently used project as a fallback."""
    if not (_home() / "memory.sqlite3").exists():
        return None
    with _connect() as db:
        projects = [dict(row) for row in db.execute("SELECT * FROM projects")]
    if name:
        match = next((p for p in projects if name.casefold() == p["name"].casefold()), None)
    else:
        here = cwd.expanduser().resolve()
        roots = [p for p in projects if _inside(here, Path(p["root"]))]
        match = max(roots, key=lambda p: len(p["root"]), default=None)
        if hint:
            matches = [p for p in projects if any(
                _matches(hint, n) for n in [p["name"], *json.loads(p["aliases"])]
            )]
            if len(matches) != 1 or (match and match != matches[0]):
                return None
            match = matches[0]
    if match:
        match["children"] = [Path(p["root"]) for p in projects
                             if Path(match["root"]) in Path(p["root"]).parents]
    return match


def check_scope(project: dict, path: Path) -> None:
    if not _inside(path, Path(project["root"])) or any(
        _inside(path, child) for child in project["children"]
    ):
        raise ValueError("Evidence must belong to the selected project.")


def stamp(project: dict, path: Path) -> list[int]:
    check_scope(project, path)
    if path.resolve(strict=True) != path:
        raise ValueError("Choose snapshot sources without symbolic links.")
    info = path.lstat()
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise ValueError("Snapshot sources must be regular files and directories.")
    return [info.st_size, info.st_mtime_ns]


def watch_inputs(project: dict, paths: list[Path]) -> Optional[dict]:
    """Check parser inputs before discovery. Bound future recall, even on huge trees."""
    root = Path(project["root"])
    watch = {}

    def remember(path: Path) -> None:
        signature = stamp(project, path)
        if len(watch) <= 512:
            watch[path.relative_to(root).as_posix()] = signature

    def fail(exc: OSError) -> None:
        raise exc

    for path in paths:
        check_scope(project, path)
        single = path.is_file()
        if not single and not path.is_dir():
            raise ValueError("Choose a regular log file or a run directory.")
        # Single-file parsers can also inspect sibling configs, logs and weights.
        start = path.parent if single else path
        for folder, dirs, files in os.walk(start, onerror=fail):
            directory = Path(folder)
            remember(directory)
            dirs[:] = [d for d in dirs if not d.startswith(".")
                       and d not in ("__pycache__", "node_modules")
                       and (not single or (directory == start and d == "weights"))]
            for name in dirs:
                if (directory / name).is_symlink():
                    raise ValueError("Choose snapshot sources without symbolic links.")
            for name in files:
                if name.startswith("events.out.tfevents.") or name.endswith(
                    (".json", ".jsonl", ".csv", ".yaml", ".log", ".txt", ".pt", ".pth")
                ):
                    remember(directory / name)
    return watch if len(watch) <= 512 else None


def evidence(project: dict, filename: str) -> dict:
    """Fingerprint regular project files without retaining their contents."""
    path = (Path(project["root"]) / filename).resolve(strict=True)
    check_scope(project, path)
    if not path.is_file():
        raise ValueError("Evidence must be a regular file inside the project.")
    info = path.stat()
    if info.st_size > 8 * 1024 * 1024:
        return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    with path.open("rb") as f:
        return {"sha256": hashlib.sha256(f.read(info.st_size + 1)).hexdigest()}


def append(project: dict, kind: str, as_of: str, entry: dict) -> dict:
    name = project["name"]
    root = Path(project["root"])
    _check_location(root.resolve())
    body = json.dumps(entry, ensure_ascii=False, allow_nan=False, sort_keys=True)
    with _connect(write=True) as db:
        row = db.execute("""SELECT id, body FROM entries WHERE project=? AND kind=? AND as_of=?
                            ORDER BY id DESC LIMIT 1""", (name, kind, as_of)).fetchone()
        if row and row["body"] == body:
            return {"project": name, "id": row["id"], "added": False}
        cursor = db.execute("INSERT INTO entries(project,kind,as_of,body) VALUES (?,?,?,?)",
                            (name, kind, as_of, body))
        return {"project": name, "id": cursor.lastrowid, "added": True}


def _read(row: sqlite3.Row, project: dict) -> dict:
    entry = json.loads(row["body"])
    entry.update(id=row["id"], as_of=row["as_of"], kind=row["kind"])
    files = entry.pop("fingerprints", {})
    try:
        if files:
            entry["files"] = list(files)
            entry["stale"] = any(evidence(project, f) != sig for f, sig in files.items())
        if "watch" in entry:
            watch = entry.pop("watch")
            if watch is None:
                entry["unchecked"] = True
            else:
                entry["stale"] = any(
                    stamp(project, Path(project["root"]) / f) != sig for f, sig in watch.items()
                )
    except (OSError, RuntimeError, ValueError):
        entry["stale"] = True
    return entry


def read(project: dict, *, limit: Optional[int] = None, before: Optional[int] = None) -> dict:
    """Recall the latest dated state per category, or page by insertion order."""
    name = project["name"]
    with _connect() as db:
        if limit is None:
            rows = db.execute("""SELECT * FROM entries WHERE id IN (
                SELECT (SELECT id FROM entries WHERE project=? AND kind=e.kind
                        ORDER BY as_of DESC, id DESC LIMIT 1)
                FROM entries e WHERE project=? GROUP BY e.kind)
                ORDER BY as_of DESC, id DESC""", (name, name)).fetchall()
        else:
            if not 1 <= limit <= 50:
                raise ValueError("limit must be between 1 and 50.")
            rows = db.execute("""SELECT * FROM entries WHERE project=? AND (? IS NULL OR id < ?)
                               ORDER BY id DESC LIMIT ?""", (name, before, before, limit)).fetchall()
        count = db.execute("SELECT COUNT(*) FROM entries WHERE project=?", (name,)).fetchone()[0]
    return {"project": name, "root": project["root"], "goal": project["goal"], "total": count,
            "entries": [_read(row, project) for row in rows]}
