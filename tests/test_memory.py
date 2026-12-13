"""Exercise cross-session recovery using only temporary projects and a private store."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "skills" / "trainlens"
SCRIPT = SKILL / "scripts" / "memory.py"


def tree(root: Path) -> dict:
    return {
        path.relative_to(root): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
        for path in (root, *root.rglob("*"))
    }


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.store = self.base / "private"
        self.root = self.base / "实验 project"
        self.root.mkdir()

    def invoke(self, *args, cwd=None, error=False):
        proc = subprocess.run(
            [sys.executable, "-B", "-S", str(SCRIPT), *map(str, args)],
            cwd=cwd or self.base, capture_output=True, text=True, timeout=15, check=False,
            env=dict(os.environ, HOME=str(self.base), TRAINLENS_HOME=str(self.store)),
        )
        self.assertEqual(proc.returncode == 0, not error, proc.stderr + proc.stdout)
        if "--format" in args and "md" in args:
            return proc.stdout
        if "--pretty" not in args:
            self.assertEqual(len(proc.stdout.splitlines()), 1)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["tool"], "memory")
        self.assertIs(payload["ok"], not error)
        return payload["data"]

    def register(self, name="Orchid", alias="紫兰试验", root=None, **kwargs):
        self.invoke("init", "--project", name, "--root", root or self.root,
                    "--goal", f"Evaluate {name}", "--alias", alias, **kwargs)

    def note(self, kind, text):
        self.invoke("record", "--project", "Orchid", "--kind", kind, "--text", text,
                    "--basis", "discussion", "--source", "lab meeting")

    def test_unregistered_lookup_creates_nothing(self):
        self.assertEqual(self.invoke("recall", "--cwd", self.root), {})
        self.assertFalse(self.store.exists())

    def test_project_resolution_and_no_unrelated_context(self):
        nested = self.root / "runs"
        nested.mkdir()
        self.register()
        self.assertEqual(self.invoke("recall", cwd=nested)["project"], "Orchid")
        self.register("Lotus", "LotusPilot", nested)
        self.assertEqual(self.invoke("recall", "--cwd", nested)["project"], "Lotus")
        self.assertEqual(self.invoke("recall", "--project", "Orchid")["root"], str(self.root))
        match = self.invoke("recall", "--hint", "继续紫兰试验的分析", "--pretty")
        self.assertEqual(match["goal"], "Evaluate Orchid")
        for hint in ("Compare LotusPilot and 紫兰试验", "Orchids", "unrelated analysis"):
            with self.subTest(hint=hint):
                self.assertEqual(self.invoke("recall", "--hint", hint), {})

    def test_recall_and_paginated_history_across_processes(self):
        self.register()
        self.note("result", "Initial result")
        self.note("result", "Updated result")
        self.note("setback", "Control failed")
        self.note("decision", "Pause expansion")
        self.note("next", "Check calibration")
        self.note("next", "Check calibration")
        recalled = self.invoke("recall", cwd=self.root)
        self.assertTrue({"Updated result", "Control failed", "Pause expansion", "Check calibration"}
                        <= {entry["text"] for entry in recalled["entries"]})
        first = self.invoke("history", "--limit", 2, cwd=self.root)["entries"]
        self.assertEqual([e["text"] for e in first], ["Check calibration", "Pause expansion"])
        rest = self.invoke("history", "--before", first[-1]["id"], cwd=self.root)["entries"]
        self.assertEqual([e["text"] for e in rest],
                         ["Control failed", "Updated result", "Initial result"])
        markdown = self.invoke("recall", "--format", "md", cwd=self.root)
        self.assertIn("Orchid", markdown)
        self.assertIn("Check calibration", markdown)

    def test_changed_or_missing_source_marks_historical_claim_stale(self):
        self.register()
        path = self.root / "measurements.csv"
        path.write_text("accuracy\n0.76\n", encoding="utf-8")
        self.invoke("record", "--kind", "result", "--basis", "measured", "--text", "76%",
                    "--source", "first row", "--as-of", "2026-06-05", "--file", path.name,
                    cwd=self.root)

        def latest():
            return self.invoke("recall", "--project", "Orchid")["entries"][0]

        entry = latest()
        self.assertFalse(entry.get("stale", False))
        self.assertEqual(entry["as_of"], "2026-06-05")
        self.assertEqual(entry["basis"], "measured")
        path.write_text("accuracy\n0.819\n", encoding="utf-8")
        self.assertTrue(latest()["stale"])
        path.unlink()
        self.assertTrue(latest()["stale"])

    def test_store_inside_project_rejected_before_creation(self):
        self.store = self.root / "private"
        before = tree(self.root)
        self.register(error=True)
        self.assertEqual(tree(self.root), before)

    def test_snapshot_round_trip_leaves_experiments_untouched(self):
        logs = shutil.copytree(SKILL / "assets" / "demo-logs" / "llm-sft", self.root / "runs")
        before = tree(self.root)
        self.register()
        self.invoke("snapshot", "--project", "Orchid", "--metric", "eval_loss", logs)
        entries = self.invoke("recall", cwd=self.root)["entries"]
        snapshot = entries[0]["snapshot"]
        self.assertEqual(snapshot["run_count"], 3)
        self.assertEqual(snapshot["primary_metric"], "eval_loss")
        self.assertIn("NAN_LOSS", snapshot["anomaly_counts"])
        self.assertEqual(tree(self.root), before)

    def test_unranked_sources_and_new_runs_invalidate_snapshot(self):
        self.register()
        for i in range(1, 5):
            folder = self.root / str(i)
            folder.mkdir()
            (folder / "metrics.csv").write_text(f"step,loss\n1,{i}\n")

        def capture():
            self.invoke("snapshot", self.root, cwd=self.root)

        def latest():
            return self.invoke("recall", cwd=self.root)["entries"][0]

        capture()
        self.assertFalse(latest()["stale"])
        self.assertEqual(len(latest()["snapshot"]["ranking"]), 3)
        (self.root / "4" / "metrics.csv").write_text("step,loss\n1,0.1\n")
        self.assertTrue(latest()["stale"])
        capture()
        self.assertEqual(latest()["snapshot"]["ranking"][0]["best_value"], 0.1)
        (self.root / "new").mkdir()
        self.assertTrue(latest()["stale"])

    def test_reject_nested_project_and_linked_side_inputs_before_snapshot(self):
        self.register()
        log = self.root / "metrics.csv"
        log.write_text("step,loss\n1,2\n")
        external = self.base / "external.log"
        external.write_text("CUDA out of memory\n")
        link = self.root / "stdout.txt"
        link.symlink_to(external)
        self.invoke("snapshot", log, cwd=self.root, error=True)
        self.invoke("record", "--kind", "result", "--basis", "document", "--text", "bad",
                    "--source", "log", "--file", link.name, cwd=self.root, error=True)
        link.unlink()
        child = self.root / "other"
        child.mkdir()
        self.register("Lotus", "LotusPilot", child)
        (child / "metrics.csv").write_text("step,loss\n1,1\n")
        self.invoke("snapshot", self.root, cwd=self.root, error=True)
        self.invoke("record", "--kind", "result", "--basis", "measured", "--text", "bad",
                    "--source", "log", "--file", "other/metrics.csv", cwd=self.root, error=True)
        self.assertEqual(self.invoke("recall", cwd=self.root)["entries"], [])

    def test_older_backfill_does_not_replace_current_plan(self):
        self.register()
        for date, note in [("2025-06-07", "New plan"), ("2025-05-08", "Old plan")]:
            self.invoke("record", "--kind", "next", "--basis", "document", "--text", note,
                        "--source", "notebook", "--as-of", date, cwd=self.root)
        self.assertEqual(self.invoke("recall", cwd=self.root)["entries"][0]["text"], "New plan")
        self.assertEqual(self.invoke("history", cwd=self.root)["entries"][0]["text"], "Old plan")
        self.invoke("record", "--kind", "next", cwd=self.root, error=True)

    def test_large_snapshot_distinguishes_unchecked_from_unchanged(self):
        self.register()
        (self.root / "metrics.csv").write_text("step,loss\n1,1\n")
        for i in range(512):
            (self.root / f"{i}.json").touch()
        self.invoke("snapshot", self.root, cwd=self.root)
        latest = self.invoke("recall", cwd=self.root)["entries"][0]
        self.assertTrue(latest["unchecked"])
        self.assertNotIn("stale", latest)
