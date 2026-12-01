#!/usr/bin/env python3
"""Zero-GPU end-to-end tests for RealMark + Quality Eval Fusion against ripal_sim.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RIPAL = str(ROOT / "ripal.py")
SAMPLE_PACK = str(ROOT / "examples" / "sample_canary_pack.jsonl")


def _run_ripal(args, check=True):
    cmd = [sys.executable, "-I", RIPAL] + args
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    if check and proc.returncode != 0:
        raise AssertionError(f"ripal.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


class TestFusionE2E(unittest.TestCase):
    def test_stock_mode_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stock.json"
            _run_ripal([
                "--simulator=--sim-prefill 4000 --sim-decode 60 --sim-context 131072",
                "--lanes", "1", "--tasks", "2", "--warmup-tasks", "1",
                "--ui", "plain", "--color", "never", "--output", str(out),
            ])
            raw = json.loads(out.read_text())
            self.assertNotIn("intelligence_eval", raw)
            self.assertNotIn("cold_prefill", raw)
            self.assertNotIn("mixed_load", raw)
            self.assertNotIn("fast_proxy", raw)
            self.assertIn("slot_cache_summary", raw)
            self.assertEqual(raw["slot_cache_summary"]["max_clean_lanes"], 1)

    def test_fast_builtin_hotkv_and_probes(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "builtin.json"
            _run_ripal([
                "--simulator=--sim-prefill 4000 --sim-decode 60 --sim-context 131072",
                "--fast", "--eval", "builtin",
                "--ui", "plain", "--color", "never", "--output", str(out),
            ])
            raw = json.loads(out.read_text())
            self.assertEqual(raw["fast_proxy"]["mode"], "fast")
            # Cold Prefill Ladder: 8K & 32K measured uncached (cached_tokens == 0), 128K skipped at 131072 ctx
            tiers = {t["label"]: t for t in raw["cold_prefill"]["tiers"]}
            self.assertFalse(tiers["8K"]["skipped"])
            self.assertEqual(tiers["8K"]["cached_tokens"], 0)
            self.assertGreater(tiers["8K"]["prefill_tps"], 1000)
            self.assertFalse(tiers["32K"]["skipped"])
            self.assertEqual(tiers["32K"]["cached_tokens"], 0)
            self.assertTrue(tiers["128K"]["skipped"])
            # Mixed-Load Fairness
            ml = raw["mixed_load"]
            self.assertEqual(ml["errors"], [])
            self.assertGreater(ml["decode_tps"], 10)
            self.assertGreater(ml["decode_max_stall_ms"], 0)
            self.assertGreater(ml["cold_prefill_p95_ttft_s"], 0)
            # Slots & Cache
            sc = raw["slot_cache_summary"]
            self.assertEqual(sc["max_clean_lanes"], 4)
            self.assertGreater(sc["cache_hit_pct"], 80.0)
            # Intelligence Eval Layer 1: 14 Hot-KV (2 per lane across 1+2+4=7 lanes) + 5 Agent-Tools = 19/19
            ie = raw["intelligence_eval"]
            self.assertEqual(ie["total"], 19)
            self.assertEqual(ie["passed"], 19)
            self.assertEqual(ie["acc_pct"], 100.0)
            self.assertEqual(ie["pillars"]["hotkv"]["passed"], 14)
            self.assertEqual(ie["pillars"]["agent_tools"]["passed"], 5)
            # Verify Hot-KV ran at full lane context depth (>30K tokens) and reused the hot prefix cache
            hotkv_items = [it for it in ie["items"] if it["pillar"] == "hotkv"]
            self.assertTrue(all((it.get("prompt_tokens") or 0) > 30000 for it in hotkv_items))
            self.assertTrue(any((it.get("cached_tokens") or 0) > 30000 for it in hotkv_items))

    def test_pack_degraded_compare_and_render(self):
        with tempfile.TemporaryDirectory() as td:
            out_a = Path(td) / "a.json"
            out_b = Path(td) / "b.json"
            card_a = Path(td) / "a.card.txt"
            _run_ripal([
                "--simulator=--sim-prefill 4000 --sim-decode 60 --sim-context 131072",
                "--fast", "--eval", SAMPLE_PACK,
                "--ui", "plain", "--color", "never", "--output", str(out_a),
            ])
            _run_ripal([
                "--simulator=--sim-prefill 2500 --sim-decode 50 --sim-context 131072 --sim-eval-error 0.35 --sim-eval-trunc 0.25",
                "--fast", "--eval", SAMPLE_PACK,
                "--ui", "plain", "--color", "never", "--output", str(out_b),
            ])
            raw_a = json.loads(out_a.read_text())
            raw_b = json.loads(out_b.read_text())
            self.assertEqual(raw_a["intelligence_eval"]["passed"], 27)
            self.assertEqual(raw_a["intelligence_eval"]["total"], 27)
            self.assertLess(raw_b["intelligence_eval"]["passed"], 27)
            self.assertGreater(raw_b["intelligence_eval"]["thinking_truncated"], 0)
            # --render round-trip
            _run_ripal(["--render", str(out_a), "--color", "never", "--card-output", str(card_a)])
            card_txt = card_a.read_text()
            for needle in ("FAST PROXY", "Cold Prefill:", "Mixed Load:", "Slots & Cache:", "Intelligence ("):
                self.assertIn(needle, card_txt)
            # --compare A vs B
            cmp_proc = _run_ripal(["--compare", str(out_a), str(out_b)])
            self.assertIn("McNemar p", cmp_proc.stdout)
            self.assertIn("geometric_mean_score", cmp_proc.stdout)
            self.assertIn("ALL", cmp_proc.stdout)

    def test_eval_only_mode(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "eval_only.json"
            _run_ripal([
                "--simulator=--sim-prefill 4000 --sim-decode 60 --sim-context 131072",
                "--eval-only", "--eval", SAMPLE_PACK, "--no-mixed-load",
                "--ui", "plain", "--color", "never", "--output", str(out),
            ])
            raw = json.loads(out.read_text())
            self.assertEqual(raw["runs"], {})
            self.assertNotIn("slot_cache_summary", raw)
            self.assertIn("cold_prefill", raw)
            self.assertNotIn("mixed_load", raw)
            # 5 agent_tools + 8 sample pack = 13/13
            self.assertEqual(raw["intelligence_eval"]["total"], 13)
            self.assertEqual(raw["intelligence_eval"]["passed"], 13)
            card_txt = (Path(td) / "eval_only.card.txt").read_text()
            self.assertNotIn("Slots & Cache:", card_txt)

    def test_partial_stop_still_runs_post_sweep_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "partial.json"
            proc = _run_ripal([
                "--simulator=--sim-prefill 900 --sim-decode 60 --sim-context 131072 --sim-cache-miss 1.0 --sim-response-timeouts",
                "--lanes", "1", "--tasks", "2", "--warmup-tasks", "1", "--timeout", "60",
                "--eval", "builtin", "--cold-prefill", "--cold-prefill-sizes", "8k", "--mixed-load",
                "--ui", "plain", "--color", "never", "--output", str(out),
            ], check=False)
            self.assertEqual(proc.returncode, 2)
            raw = json.loads(out.read_text())
            self.assertIn("slot_cache_summary", raw)
            self.assertIn("cold_prefill", raw)
            self.assertEqual(raw["cold_prefill"]["tiers"][0]["label"], "8K")
            self.assertIn("mixed_load", raw)
            self.assertEqual(raw["mixed_load"]["errors"], [])
            self.assertIn("intelligence_eval", raw)
            self.assertEqual(raw["intelligence_eval"]["pillars"]["agent_tools"]["passed"], 5)
            card_txt = (Path(td) / "partial.card.txt").read_text()
            for needle in ("SERVER OVERWHELMED", "Cold Prefill:", "Mixed Load:", "Slots & Cache:", "Intelligence ("):
                self.assertIn(needle, card_txt)


if __name__ == "__main__":
    unittest.main()
