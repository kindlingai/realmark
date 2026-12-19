import copy
import json
from pathlib import Path
import unittest

import ripal


REPO_ROOT = Path(__file__).resolve().parent


class StreamBurstDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        example = REPO_ROOT / "examples" / "realmark-glm-5.3-flash.json"
        self.base_report = ripal.report_from_telemetry(json.loads(example.read_text(encoding="utf-8")))

    def test_single_chunk_steps_keep_existing_card_clean(self):
        card = ripal.result_card(self.base_report, width=98)
        self.assertNotIn("arrived in network bursts", card)
        self.assertNotIn("multi-chunk decode steps", card)

    def test_speculative_verify_and_tool_header_steps_are_not_labeled_network_bursts(self):
        # Step 0 emits OpenAI tool-call name + first arg chunk 20 us apart, followed by 5 speculative
        # verify steps spaced 25 ms apart (4 chunks per step, < 1 ms within each step).
        visible = [(0.10000, 9), (0.10002, 12)]
        for step in range(1, 6):
            base = 0.10000 + step * 0.025
            for tok in range(4):
                visible.append((base + tok * 0.00002, 10))
        timing = ripal.visible_timing(visible, started=0.0, source="stream")
        sample = ripal.phase_timing({"_stream_timing": timing}, {"fresh_tokens": 512, "output_tokens": 42})
        self.assertEqual(sample["first_burst_chunks"], 2)
        self.assertEqual(sample["bursts"], 6)
        self.assertFalse(sample.get("buffered", False))
        self.assertTrue(ripal.multi_token_step_burst(sample))
        # First-burst decode windowing stays unchanged.
        self.assertAlmostEqual(sample["generation_seconds"], visible[-1][0] - visible[1][0], places=6)

        report = copy.deepcopy(self.base_report)
        report["runs"][0]["sessions"][0]["requests"][0]["phase_timing"] = sample
        card = ripal.result_card(report, width=98)
        self.assertIn("streamed multi-chunk decode steps", card)
        self.assertNotIn("arrived in network bursts", card)

    def test_coarse_proxy_batching_still_reports_network_bursts(self):
        # A batching proxy flushes 24 SSE chunks at t=0.25s and 24 more at t=0.50s.
        visible = [(0.25 + i * 0.00001, 8) for i in range(24)] + [(0.50 + i * 0.00001, 8) for i in range(24)]
        timing = ripal.visible_timing(visible, started=0.0, source="stream")
        sample = ripal.phase_timing({"_stream_timing": timing}, {"fresh_tokens": 512, "output_tokens": 48})
        self.assertEqual(sample["first_burst_chunks"], 24)
        self.assertEqual(sample["bursts"], 2)
        self.assertFalse(sample.get("buffered", False))
        self.assertFalse(ripal.multi_token_step_burst(sample))

        report = copy.deepcopy(self.base_report)
        report["runs"][0]["sessions"][0]["requests"][0]["phase_timing"] = sample
        card = ripal.result_card(report, width=98)
        self.assertIn("arrived in network bursts", card)


if __name__ == "__main__":
    unittest.main()
