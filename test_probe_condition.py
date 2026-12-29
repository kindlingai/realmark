#!/usr/bin/env python3
"""Unit tests for probe_condition() token/timing pairing and fit_probe_model() stability."""

import types
import unittest

import ripal


class ProbeConditionTests(unittest.TestCase):
    def _state(self):
        return types.SimpleNamespace(facts={})

    def test_pairs_cached_and_prompt_from_fastest_trial_on_cache_eviction(self):
        state = self._state()
        results = [
            {"status": 200, "prompt": 75432, "cached": 73364, "first_output": 1.969},
            {"status": 200, "prompt": 75432, "cached": 0, "first_output": 50.019},
            {"status": 200, "prompt": 75432, "cached": 0, "first_output": 50.087},
        ]
        cond = ripal.probe_condition(state, "depth + 2048", results, expected_cached=73364)
        self.assertIsNotNone(cond)
        self.assertEqual(cond["prompt"], 75432)
        self.assertEqual(cond["cached"], 73364)
        self.assertEqual(cond["fresh"], 2068)
        self.assertTrue(cond["cached_reported"])
        self.assertEqual(cond["times"], [1.969, 50.019, 50.087])
        self.assertEqual(state.facts["conditions"], [cond])

    def test_fit_probe_model_recovers_fresh_rate_when_repeats_evict_prefix(self):
        state = self._state()
        fixed = 0.30
        a_cached = 0.000003
        b_fresh = 1.0 / 1500.0
        idle = [fixed, fixed + 0.01, fixed + 0.015]

        def t(cached, fresh):
            return fixed + a_cached * cached + b_fresh * fresh

        for size in (2048, 8192, 16384):
            ripal.probe_condition(
                state,
                f"shallow {size}",
                [{"status": 200, "prompt": size, "cached": 0, "first_output": t(0, size)} for _ in range(3)],
                expected_cached=0,
            )

        depth = 73364
        # First repeat hits the primed prefix; later repeats miss after cache eviction.
        ripal.probe_condition(
            state,
            "depth + 2048",
            [
                {"status": 200, "prompt": depth + 2048, "cached": depth, "first_output": t(depth, 2048)},
                {"status": 200, "prompt": depth + 2048, "cached": 0, "first_output": t(0, depth + 2048)},
                {"status": 200, "prompt": depth + 2048, "cached": 0, "first_output": t(0, depth + 2048) + 0.05},
            ],
            expected_cached=depth,
        )
        for add in (4096, 8192):
            ripal.probe_condition(
                state,
                f"depth + {add}",
                [{"status": 200, "prompt": depth + add, "cached": depth, "first_output": t(depth, add)} for _ in range(3)],
                expected_cached=depth,
            )
        for frac in (depth // 4, depth // 2, depth):
            ripal.probe_condition(
                state,
                f"restore {frac}",
                [{"status": 200, "prompt": frac + 32, "cached": frac, "first_output": t(frac, 32)} for _ in range(3)],
                expected_cached=frac,
            )

        model = ripal.fit_probe_model(state.facts["conditions"], idle=idle)
        self.assertIsNotNone(model)
        self.assertGreater(model["fresh"], 0.0)
        self.assertAlmostEqual(1.0 / model["fresh"], 1500.0, delta=150.0)

    def test_falls_back_to_expected_cached_when_unreported(self):
        state = self._state()
        results = [
            {"status": 200, "prompt": 10000, "cached": None, "first_output": 0.9},
            {"status": 200, "prompt": 10000, "cached": None, "first_output": 0.7},
        ]
        cond = ripal.probe_condition(state, "restore", results, expected_cached=8000)
        self.assertEqual(cond["cached"], 8000)
        self.assertEqual(cond["fresh"], 2000)
        self.assertFalse(cond["cached_reported"])

    def test_falls_back_to_reported_median_and_clamps_bounds(self):
        state = self._state()
        results = [
            {"status": 200, "prompt": 4000, "cached": None, "first_output": 0.5},
            {"status": 200, "prompt": 4000, "cached": 4500, "first_output": 0.8},
        ]
        cond = ripal.probe_condition(state, "clamped", results, expected_cached=0)
        self.assertEqual(cond["cached"], 4000)
        self.assertEqual(cond["fresh"], 0)
        self.assertTrue(cond["cached_reported"])

    def test_ignores_failed_or_incomplete_trials(self):
        state = self._state()
        self.assertIsNone(
            ripal.probe_condition(
                state,
                "bad",
                [
                    {"status": 500, "prompt": 100, "cached": 0, "first_output": 0.1},
                    {"status": 200, "prompt": 100, "cached": 0, "first_output": None},
                ],
                expected_cached=0,
            )
        )
        self.assertEqual(state.facts, {})


if __name__ == "__main__":
    unittest.main()
