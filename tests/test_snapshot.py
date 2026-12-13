from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "skills" / "trainlens"
DEMOS = SKILL / "assets" / "demo-logs"
sys.path.insert(0, str(SKILL / "scripts"))

from _snapshot import snapshot  # noqa: E402


class SnapshotTests(unittest.TestCase):
    def test_hf_checkpoint_and_failed_attempt(self):
        root = DEMOS / "llm-sft"
        data = snapshot([str(root)])
        self.assertEqual((data["primary_metric"], data["mode"]), ("eval_loss", "min"))
        top = data["ranking"][0]
        self.assertEqual((top["run_id"], top["best_value"]), ("sft_lora_r32_best", 0.94))
        self.assertEqual(top["best_checkpoint"], {"path": "checkpoint-600", "step": 600})
        self.assertTrue((root / top["source"]).is_file())
        failed = data["examples"][0]
        self.assertEqual(failed["run_id"], "sft_lr5e4_nan")
        self.assertEqual(failed["signals"], {"NAN_LOSS": 250, "GRAD_EXPLOSION": 200})
        self.assertEqual(data, snapshot([str(root)]))

    def test_mixed_inputs_rank_only_finite_scores_for_one_metric(self):
        data = snapshot([str(DEMOS)])
        self.assertEqual((data["run_count"], data["ranked_count"]), (6, 2))
        self.assertEqual((data["primary_metric"], data["mode"]), ("mIoU", "max"))
        self.assertEqual([r["best_value"] for r in data["ranking"]], [78.65, 74.82])
        oom = next(r for r in data["examples"] if "CUDA_OOM" in r["signals"])
        self.assertEqual(oom["signals"]["CUDA_OOM"], 1000)
        self.assertTrue((DEMOS / oom["source"]).is_file())
        self.assertNotIn("allocate", json.dumps(data, allow_nan=False))
        self.assertEqual(snapshot([str(DEMOS)], metric="missing")["ranking"], [])

    def test_bounded_read_only_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                run = root / str(i)
                run.mkdir()
                (run / "config.json").write_text('{"token":"private-data"}', encoding="utf-8")
                state = {
                    "log_history": [{"step": 2, "score": i, "loss": "NaN"}],
                    "best_model_checkpoint": "/private-data/checkpoint-2",
                    "best_metric": "Inf",
                }
                (run / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")

            def contents():
                return {p: (p.read_bytes(), p.stat().st_mtime_ns)
                        for p in root.rglob("*") if p.is_file()}

            before = contents()
            data = snapshot([str(root)], metric="score", mode="min")
            self.assertEqual(before, contents())
            self.assertEqual([r["best_value"] for r in data["ranking"]], [0, 1, 2])
            self.assertEqual(data["ranked_count"], 5)
            self.assertEqual(len(data["examples"]), 3)
            self.assertEqual(data["anomaly_counts"], {"NAN_LOSS": 5})
            encoded = json.dumps(data, allow_nan=False)
            self.assertNotIn("private-data", encoded)
            self.assertNotIn(str(root), encoded)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            snapshot([tmp])
        with self.assertRaises(ValueError):
            snapshot([str(DEMOS)], mode="down")
