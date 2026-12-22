#!/usr/bin/env python3
"""Tests for sliding-window/holdback cache block inference and optional forced tool_choice probing."""

import unittest

import ripal


class FakeProbe:
    def __init__(self, forced_tool_choice=False, auto_ok=True, forced_status=400):
        self.root = "http://127.0.0.1:9999"
        self.client = type(
            "FakeClient",
            (),
            {
                "model": "test-model",
                "forced_tool_choice": forced_tool_choice,
                "retries_used": 0,
            },
        )()
        self.auto_ok = auto_ok
        self.forced_status = forced_status
        self.retries = {}

    def get(self, path):
        if path == "/models":
            return 200, {"data": [{"id": "test-model", "max_model_len": 131072}]}
        return 404, "not found"

    def post(self, url, body):
        if url.endswith("/tokenize"):
            return 200, {"count": 12}
        return 404, "not found"

    def tokenize(self, payload):
        return 200, {"count": 12}, 12

    def chat(self, messages, stream=False, **fields):
        usage = {
            "prompt_tokens": 32,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        if stream:
            chunk = {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": usage,
            }
            import json
            return 200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": usage}, [
                json.dumps(chunk),
                "[DONE]",
            ]

        tool_choice = fields.get("tool_choice")
        if isinstance(tool_choice, dict):
            if self.forced_status != 200:
                return self.forced_status, "forced tool_choice unsupported", None
            msg = {"content": "OK"}
            return 200, {"choices": [{"message": msg, "finish_reason": "stop"}], "usage": usage}, None

        if fields.get("tools"):
            prompt = messages[-1]["content"]
            if "report_record" in str(fields.get("tools")):
                msg = {
                    "tool_calls": [
                        {"function": {"name": "report_record", "arguments": '{"id": "x", "revision": 1}'}}
                    ]
                }
            elif self.auto_ok:
                word = "birch" if "birch" in prompt else "amber"
                msg = {"tool_calls": [{"function": {"name": "report_word", "arguments": f'{{"word": "{word}"}}'}}]}
            else:
                msg = {"content": "amber"}
            return 200, {"choices": [{"message": msg, "finish_reason": "tool_calls"}], "usage": usage}, None

        return 200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": usage}, None


class ProbeCacheBlockAndToolChoiceTests(unittest.TestCase):
    def test_standard_zero_holdback_blocks(self):
        self.assertEqual(ripal.infer_cache_block_size([16384, 18432, 20480, 22528]), 2048)
        self.assertEqual(ripal.infer_cache_block_size([16384, 16384, 16384, 24576]), 8192)
        self.assertIsNone(ripal.infer_cache_block_size([16384, 16384, 16384]))
        self.assertIsNone(ripal.infer_cache_block_size([]))

    def test_window_holdback_recovers_true_block_size(self):
        # Coprime holdback W=129 on 256-token blocks: raw GCD collapses to 1, deltas step by 256.
        prompts = [18210, 20013, 21807, 23618, 25417]
        cached_coprime = [(p // 256) * 256 - 129 for p in prompts]
        self.assertEqual(ripal.infer_cache_block_size(cached_coprime, prompts), 256)

        # Sub-multiple holdback W=128 on 256-token blocks: raw GCD is 128, tail >= 128 distinguishes W=128 from B=128.
        cached_half = [(p // 256) * 256 - 128 for p in prompts]
        self.assertEqual(ripal.infer_cache_block_size(cached_half, prompts), 256)

        # Zero holdback on 128-token blocks whose steps happen to land on odd multiples of 128 stays 128 (not 256).
        odd_128_prompts = [128 * k + 19 for k in (141, 155, 169, 183, 197)]
        odd_128_cached = [(p // 128) * 128 for p in odd_128_prompts]
        self.assertEqual(ripal.infer_cache_block_size(odd_128_cached, odd_128_prompts), 128)

        # Plateaued 8192-token blocks with W=129 holdback.
        plateau_prompts = [18200, 20000, 21800, 23600, 25400]
        plateau_cached = [(p // 8192) * 8192 - 129 for p in plateau_prompts]
        self.assertEqual(ripal.infer_cache_block_size(plateau_cached, plateau_prompts), 8192)

    def test_token_granular_cache_does_not_invent_blocks(self):
        prompts = [18210, 20013, 21807, 23618, 25417]
        self.assertEqual(ripal.infer_cache_block_size(prompts, prompts), 1)
        swa_token_granular = [p - 4992 for p in prompts]
        self.assertEqual(ripal.infer_cache_block_size(swa_token_granular, prompts), 1)

    def test_session_diagnostics_infers_blocks_across_holdback(self):
        events = []
        rid = 0
        for step, prompt in enumerate((18210, 20013, 21807, 23618)):
            rid += 1
            cached = 0 if step == 0 else ((prev_prompt // 256) * 256 - 129)  # noqa: F821
            prev_prompt = prompt
            events.append({"type": "request", "request_id": rid, "elapsed": float(step), "stage": "read"})
            events.append(
                {
                    "type": "response",
                    "request_id": rid,
                    "elapsed": float(step) + 0.2,
                    "session": 0,
                    "task": 0,
                    "phase": "run",
                    "body": {
                        "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt,
                            "completion_tokens": 2,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        },
                    },
                }
            )
        raw = {"runs": {"C=1": {"lanes": [{"lane": 1, "telemetry": {"run": events, "partial": []}}]}}}
        notes = ripal.session_diagnostics(raw, ripal.transform)
        texts = [n["text"] for n in notes]
        self.assertTrue(any("256-token units" in t for t in texts), texts)

    def test_forced_tool_choice_probe_status_respects_mode(self):
        # Default mode (forced_tool_choice=False) with working auto tool calls: 400 on forced tool_choice is "info".
        checks_default = {}
        state_default = ripal.ProbeState("test-model", "http://127.0.0.1:9999/v1")
        ripal.probe_api(
            FakeProbe(forced_tool_choice=False, auto_ok=True, forced_status=400),
            state_default,
            lambda name, status, res, detail=None: checks_default.__setitem__(name, (status, res)),
        )
        self.assertEqual(checks_default["Tool call (auto)"][0], "ok")
        self.assertEqual(checks_default["Forced tool choice"], ("info", "rejected (400)"))
        self.assertFalse(state_default.facts["forced_tool_choice"])

        # Explicit --forced-tool-choice mode: 400 stays "warn".
        checks_forced = {}
        state_forced = ripal.ProbeState("test-model", "http://127.0.0.1:9999/v1")
        ripal.probe_api(
            FakeProbe(forced_tool_choice=True, auto_ok=True, forced_status=400),
            state_forced,
            lambda name, status, res, detail=None: checks_forced.__setitem__(name, (status, res)),
        )
        self.assertEqual(checks_forced["Forced tool choice"], ("warn", "rejected (400)"))

        # Default mode when auto tool calling ALSO failed: stays "warn".
        checks_broken = {}
        state_broken = ripal.ProbeState("test-model", "http://127.0.0.1:9999/v1")
        ripal.probe_api(
            FakeProbe(forced_tool_choice=False, auto_ok=False, forced_status=400),
            state_broken,
            lambda name, status, res, detail=None: checks_broken.__setitem__(name, (status, res)),
        )
        self.assertEqual(checks_broken["Tool call (auto)"][0], "warn")
        self.assertEqual(checks_broken["Forced tool choice"], ("warn", "rejected (400)"))


if __name__ == "__main__":
    unittest.main()
