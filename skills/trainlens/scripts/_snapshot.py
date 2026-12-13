"""Bounded evidence for local recall. Never persist raw logs or run configs."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import List, Optional

from _core import RunRecord, discover_runs
from compare_runs import build_comparison
from diagnose import diagnose_run


def _source(run: RunRecord, root: Optional[Path], oom: bool = False) -> dict:
    directory = Path(run.path)
    relative = directory.relative_to(root) if root else Path(directory.name)
    # TensorBoard can merge multiple event files. OOM evidence comes from text logs.
    if oom:
        logs = [name for name in run.log_files if name.endswith(".log")]
        if len(logs) == 1:
            relative /= logs[0]
    elif run.framework != "tb" and run.log_files:
        relative /= run.log_files[0]
    return {"run_id": run.run_id, "status": run.status, "source": relative.as_posix()}


def snapshot(paths: List[str], metric: Optional[str] = None, mode: str = "auto") -> dict:
    """Capture at most three scored runs and three problem cases, counting all runs."""
    if mode not in ("auto", "min", "max"):
        raise ValueError("Expected mode auto, min or max.")
    runs = discover_runs(paths, limit=None)
    if not runs:
        raise ValueError("No supported training runs found.")
    inputs = [Path(path).expanduser().resolve() for path in paths]
    try:
        root = Path(os.path.commonpath([p.parent if p.is_file() else p for p in inputs]))
    except ValueError:  # Different Windows drives.
        root = None

    comparison = build_comparison(runs, metric, mode, top_k=None, include_git=False)
    by_id = {run.run_id: run for run in runs}
    scored = [r for r in comparison["ranking"] if r["rank"] is not None]
    ranking = []
    for row in scored[:3]:
        item = _source(by_id[row["run_id"]], root)
        item.update(best_value=row["best_value"], best_step=row["best_step"])
        if row["best_checkpoint"]:
            # Trainer metadata may contain an absolute path or a non-finite best_metric.
            checkpoint = row["best_checkpoint"]
            path = Path(checkpoint["path"])
            name = path.name if path.is_absolute() or ".." in path.parts else path.as_posix()
            item["best_checkpoint"] = {"path": name, "step": checkpoint["step"]}
        ranking.append(item)

    counts: Counter[str] = Counter()
    critical, warnings = [], []
    for run in runs:
        findings = diagnose_run(run)
        signals = {f["code"]: f["step"] for f in findings}
        counts.update(signals.keys())
        if signals or run.status == "crashed":
            item = _source(run, root, oom="CUDA_OOM" in signals)
            item["signals"] = signals
            if not signals:
                item["last_step"] = run.step_max
            if run.status == "crashed" or any(f["severity"] == "critical" for f in findings):
                critical.append(item)
            else:
                warnings.append(item)
    return {
        "run_count": len(runs),
        "primary_metric": comparison["primary_metric"],
        "mode": comparison["mode"],
        "ranked_count": len(scored),
        "ranking": ranking,
        "anomaly_counts": dict(counts),
        "examples": (critical + warnings)[:3],
    }
