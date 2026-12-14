#!/usr/bin/env python3
"""Tests for RealMark compact machine-readable summary JSON output."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# REALMARK_PACKAGE_DIR points the tests at an unpacked release archive instead of the source tree.
REALMARK_DIR = Path(os.environ.get("REALMARK_PACKAGE_DIR") or Path(__file__).resolve().parent)
RIPAL = REALMARK_DIR / "ripal.py"
MAX_SUMMARY_BYTES = 100 * 1024

EXPECTED_TOP_KEYS = {
    "schema",
    "benchmark_version",
    "mode",
    "status",
    "model",
    "base_url",
    "model_context",
    "sampling",
    "requested_lanes",
    "suite_complete",
    "terminated",
    "interrupted",
    "termination_kind",
    "termination_reason",
    "context_error",
    "geometric_mean_score",
    "scores",
    "unmeasured_lanes",
    "skipped_levels",
    "stopped_profiles",
    "summaries",
    "probe",
    "artifacts",
}


def run_ripal(*args):
    return subprocess.run(
        [sys.executable, str(RIPAL), *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def assert_strict_json(testcase, text):
    def reject_constant(val):
        raise AssertionError(f"Non-standard JSON constant emitted: {val}")

    return json.loads(text, parse_constant=reject_constant)


class RipalSummaryJsonTests(unittest.TestCase):
    def test_probe_only_summary_output_and_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "probe_run.json"
            summary_path = tmp_path / "nested" / "probe_summary.json"
            proc = run_ripal(
                "--simulator",
                "--probe-only",
                "--lanes", "1",
                "--output", out_path,
                "--summary-output", summary_path,
                "--summary-json",
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertLess(len(proc.stdout.encode("utf-8")), MAX_SUMMARY_BYTES)
            self.assertTrue(summary_path.exists())
            self.assertEqual(proc.stdout, summary_path.read_text(encoding="utf-8"))

            data = assert_strict_json(self, proc.stdout)
            self.assertTrue(EXPECTED_TOP_KEYS.issubset(data.keys()))
            self.assertEqual(data["schema"], "ripal-summary-v1")
            self.assertEqual(data["mode"], "probe_only")
            self.assertEqual(data["status"], "ok")
            self.assertTrue(data["suite_complete"])
            self.assertFalse(data["terminated"])
            self.assertFalse(data["interrupted"])
            self.assertIsNone(data["termination_kind"])
            self.assertIsNone(data["termination_reason"])
            self.assertEqual(data["requested_lanes"], [1])
            self.assertEqual(data["scores"], {})
            self.assertEqual(data["summaries"], {})
            self.assertEqual(data["unmeasured_lanes"], [])
            self.assertIsNotNone(data["model_context"])
            self.assertIsInstance(data["probe"], dict)
            self.assertGreater(len(data["probe"]["api_checks"]), 0)
            self.assertEqual(data["probe"]["errors"], [])
            self.assertIsNotNone(data["probe"]["idle"]["before"])
            self.assertIsNotNone(data["probe"]["model_fit"])
            self.assertIsNotNone(data["probe"]["concurrency"])
            self.assertIsNone(data["artifacts"]["telemetry_path"])
            self.assertIsNone(data["artifacts"]["card_path"])
            self.assertIsNotNone(data["artifacts"]["probe_path"])
            self.assertTrue(Path(data["artifacts"]["probe_path"]).exists())
            # Human-readable probe output was routed to stderr (not stdout).
            self.assertIn("RealMark Probe", proc.stderr)

    def test_benchmark_summary_output_and_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "bench.json"
            summary_path = tmp_path / "bench_summary.json"
            proc = run_ripal(
                "--simulator",
                "--lanes", "1",
                "--tasks", "2",
                "--warmup-tasks", "1",
                "--history-words", "0",
                "--output", out_path,
                "--summary-output", summary_path,
                "--summary-json",
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertLess(len(proc.stdout.encode("utf-8")), MAX_SUMMARY_BYTES)
            self.assertTrue(summary_path.exists())
            self.assertEqual(proc.stdout, summary_path.read_text(encoding="utf-8"))

            data = assert_strict_json(self, proc.stdout)
            self.assertTrue(EXPECTED_TOP_KEYS.issubset(data.keys()))
            self.assertEqual(data["schema"], "ripal-summary-v1")
            self.assertEqual(data["mode"], "benchmark")
            self.assertEqual(data["status"], "ok")
            self.assertTrue(data["suite_complete"])
            self.assertFalse(data["terminated"])
            self.assertFalse(data["interrupted"])
            self.assertIsNone(data["context_error"])
            self.assertEqual(data["requested_lanes"], [1])
            self.assertEqual(data["unmeasured_lanes"], [])
            self.assertIsInstance(data["geometric_mean_score"], (int, float))
            self.assertGreater(data["geometric_mean_score"], 0)
            self.assertIn("1", data["scores"])
            self.assertIn("1", data["summaries"])
            self.assertIsNone(data["probe"])

            lane = data["summaries"]["1"]
            for required_key in (
                "profile",
                "score",
                "score_status",
                "valid",
                "edit_quality",
                "task_accuracy",
                "planned_tasks",
                "passed_tasks",
                "failed_tasks",
                "phase_averages",
                "peak_context_tokens",
                "mean_seconds",
                "think_seconds",
                "api_errors",
            ):
                self.assertIn(required_key, lane)
            self.assertEqual(lane["planned_tasks"], 2)
            self.assertEqual(lane["passed_tasks"], 2)
            self.assertEqual(lane["failed_tasks"], 0)
            self.assertEqual(lane["api_errors"], 0)
            self.assertTrue(lane["valid"])
            self.assertEqual(lane["score_status"], "verified")
            # No raw per-request or per-chunk arrays leaked into summary.
            for forbidden_key in ("runs", "warmup_runs", "events", "requests", "telemetry"):
                self.assertNotIn(forbidden_key, data)
                self.assertNotIn(forbidden_key, lane)

            self.assertEqual(Path(data["artifacts"]["telemetry_path"]).resolve(), out_path.resolve())
            self.assertTrue(Path(data["artifacts"]["card_path"]).exists())
            self.assertIsNone(data["artifacts"]["probe_path"])
            # Human-readable benchmark output was routed to stderr.
            self.assertIn("RealMark Results", proc.stderr)

    def test_quiet_with_probe_and_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "probed_bench.json"
            summary_path = tmp_path / "probed_summary.json"
            proc = run_ripal(
                "--simulator",
                "--probe",
                "--lanes", "1",
                "--tasks", "1",
                "--warmup-tasks", "1",
                "--history-words", "0",
                "--ui", "plain",
                "--color", "never",
                "--quiet",
                "--output", out_path,
                "--summary-output", summary_path,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertEqual(proc.stdout, "")
            self.assertEqual(proc.stderr, "")
            raw_summary = summary_path.read_text(encoding="utf-8")
            self.assertLess(len(raw_summary.encode("utf-8")), MAX_SUMMARY_BYTES)
            data = assert_strict_json(self, raw_summary)
            self.assertEqual(data["schema"], "ripal-summary-v1")
            self.assertEqual(data["mode"], "benchmark")
            self.assertEqual(data["status"], "ok")
            self.assertIn("1", data["summaries"])
            self.assertIsInstance(data["probe"], dict)
            self.assertIsNotNone(data["probe"]["idle"]["before"])
            self.assertIsNotNone(data["probe"]["idle"]["after"])

    def test_partial_run_emits_partial_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "partial.json"
            summary_path = tmp_path / "partial_summary.json"
            # C=1 succeeds cleanly; C=2 triggers runaway max_tokens termination before C=4 runs.
            proc = run_ripal(
                "--simulator=--sim-runaway '1 if C > 1 else 0'",
                "--lanes", "1", "2", "4",
                "--tasks", "2",
                "--warmup-tasks", "1",
                "--history-words", "0",
                "--quiet",
                "--output", out_path,
                "--summary-output", summary_path,
                "--summary-json",
            )
            self.assertEqual(proc.returncode, 2)
            self.assertTrue(summary_path.exists())
            self.assertEqual(proc.stdout, summary_path.read_text(encoding="utf-8"))
            data = assert_strict_json(self, proc.stdout)
            self.assertEqual(data["schema"], "ripal-summary-v1")
            self.assertEqual(data["mode"], "benchmark")
            self.assertEqual(data["status"], "partial")
            self.assertFalse(data["suite_complete"])
            self.assertTrue(data["terminated"])
            self.assertEqual(data["termination_kind"], "max_tokens")
            self.assertIsNone(data["geometric_mean_score"])
            self.assertIn("1", data["summaries"])
            self.assertGreater(data["summaries"]["1"]["score"], 0)
            self.assertEqual(data["unmeasured_lanes"], [4])
            self.assertIn("2", data["stopped_profiles"])

    def test_failed_probe_and_context_setup_emit_failed_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1) Unreachable server during --probe-only
            probe_summary = tmp_path / "probe_fail_summary.json"
            proc_probe = run_ripal(
                "--base-url", "http://127.0.0.1:1/v1",
                "--model", "missing-model",
                "--probe-only",
                "--lanes", "1",
                "--timeout", "2",
                "--quiet",
                "--output", tmp_path / "probe_fail.json",
                "--summary-output", probe_summary,
                "--summary-json",
            )
            self.assertEqual(proc_probe.returncode, 1)
            self.assertEqual(proc_probe.stdout, probe_summary.read_text(encoding="utf-8"))
            p_data = assert_strict_json(self, proc_probe.stdout)
            self.assertEqual(p_data["schema"], "ripal-summary-v1")
            self.assertEqual(p_data["mode"], "probe_only")
            self.assertEqual(p_data["status"], "failed")
            self.assertFalse(p_data["suite_complete"])
            self.assertTrue(p_data["terminated"])
            self.assertGreater(len(p_data["probe"]["errors"]), 0)

            # 2) Unreachable server during benchmark context setup
            bench_summary = tmp_path / "bench_fail_summary.json"
            proc_bench = run_ripal(
                "--base-url", "http://127.0.0.1:1/v1",
                "--model", "missing-model",
                "--lanes", "1",
                "--tasks", "1",
                "--warmup-tasks", "0",
                "--history-words", "0",
                "--timeout", "2",
                "--quiet",
                "--output", tmp_path / "bench_fail.json",
                "--summary-output", bench_summary,
                "--summary-json",
            )
            self.assertEqual(proc_bench.returncode, 2)
            self.assertEqual(proc_bench.stdout, bench_summary.read_text(encoding="utf-8"))
            b_data = assert_strict_json(self, proc_bench.stdout)
            self.assertEqual(b_data["schema"], "ripal-summary-v1")
            self.assertEqual(b_data["mode"], "benchmark")
            self.assertEqual(b_data["status"], "failed")
            self.assertFalse(b_data["suite_complete"])
            self.assertIsNotNone(b_data["context_error"])

    def test_default_and_render_behavior_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_path = tmp_path / "default_run.json"
            proc = run_ripal(
                "--simulator",
                "--lanes", "1",
                "--tasks", "2",
                "--warmup-tasks", "1",
                "--history-words", "0",
                "--output", out_path,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertIn("RealMark Results", proc.stdout)
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.with_suffix(".card.txt").exists())

            # Existing --render default behavior writes card to stdout.
            card_out = tmp_path / "rerendered.card.txt"
            render_proc = run_ripal("--render", out_path, "--card-output", card_out)
            self.assertEqual(render_proc.returncode, 0, render_proc.stderr)
            self.assertIn("RealMark Results", render_proc.stdout)
            self.assertTrue(card_out.exists())

            # --render also supports --summary-output / --summary-json / --quiet.
            render_summary = tmp_path / "render_summary.json"
            render_json_proc = run_ripal(
                "--render", out_path,
                "--quiet",
                "--summary-output", render_summary,
                "--summary-json",
            )
            self.assertEqual(render_json_proc.returncode, 0, render_json_proc.stderr)
            self.assertEqual(render_json_proc.stderr, "")
            self.assertEqual(render_json_proc.stdout, render_summary.read_text(encoding="utf-8"))
            r_data = assert_strict_json(self, render_json_proc.stdout)
            self.assertEqual(r_data["schema"], "ripal-summary-v1")
            self.assertEqual(r_data["status"], "ok")
            self.assertIn("1", r_data["summaries"])


if __name__ == "__main__":
    unittest.main()
