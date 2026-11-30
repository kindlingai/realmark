#!/usr/bin/env python3
"""Unit tests for realmark_eval.py. No GPU and no network: every model reply comes from a mock chat_fn."""
import json
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import realmark_eval as R  # noqa: E402


def reply(content="", tool_calls=None, finish_reason="stop", reasoning=""):
    return {"content": content, "reasoning_content": reasoning, "tool_calls": tool_calls or [],
            "finish_reason": finish_reason, "prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0,
            "latency_s": 0.01}


def call(name, **args):
    return {"id": f"call_{name}_{len(json.dumps(args))}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------


class TestStats(unittest.TestCase):
    def test_wilson_known_values(self):
        self.assertEqual(R.wilson_ci(50, 100), [40.4, 59.6])
        self.assertEqual(R.wilson_ci(0, 10), [0.0, 27.8])
        self.assertEqual(R.wilson_ci(10, 10), [72.2, 100.0])
        self.assertEqual(R.wilson_ci(0, 0), [0.0, 0.0])

    def test_wilson_contains_point_estimate(self):
        for k, n in ((1, 7), (3, 5), (17, 40), (99, 100)):
            lo, hi = R.wilson_ci(k, n)
            self.assertLessEqual(lo, 100 * k / n)
            self.assertGreaterEqual(hi, 100 * k / n)

    def test_mcnemar_exact(self):
        self.assertEqual(R.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(R.mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(R.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(R.mcnemar_exact(1, 9), 22 / 1024)
        self.assertAlmostEqual(R.mcnemar_exact(3, 9), R.mcnemar_exact(9, 3))
        self.assertLess(R.mcnemar_exact(0, 10), 0.01)

    def test_truncation_flags(self):
        self.assertEqual(R.truncation_flags(reply("done")), (False, False))
        self.assertEqual(R.truncation_flags(reply("partial text", finish_reason="length")), (True, False))
        self.assertEqual(R.truncation_flags(reply("", finish_reason="length")), (True, True))
        self.assertEqual(R.truncation_flags(reply("text", finish_reason="length", reasoning="hmm")), (True, True))
        self.assertEqual(R.truncation_flags(reply("text", reasoning="hmm")), (False, False))


# ---------------------------------------------------------------------------------------------------------------
# Hot-KV
# ---------------------------------------------------------------------------------------------------------------


def solve_hotkv(item):
    """An oracle that reads only the memos and the question."""
    memos = [text for _, text in item["inserts"]]
    blob = " ".join(memos)
    if item["family"] == "vt4hop":
        binds = dict(re.findall(r"VAR (\w+) = VAR (\w+)\.", blob))
        values = dict(re.findall(r"VAR (\w+) = ([A-Z]{2}\d{5})\.", blob))
        var = re.search(r"final value of VAR (\w+)\?", item["question"]).group(1)
        while var not in values:
            var = binds[var]
        return values[var]
    if item["family"] == "nolima3hop":
        who = re.search(r"linked to (.+?)'s sealed", item["question"]).group(1)
        clue = re.search(re.escape(who) + r" maintains a sealed specimen archive associated with (.+?)\.", blob)
        entity = dict(R.NOLIMA_BRIDGES)[clue.group(1)]
        seal = re.search(rf"linked to {entity} logged an outbound crate carrying seal code (DELTA-\d+)", blob)
        return re.search(rf"seal code {seal.group(1)} are automatically assigned to dispatch bay (\w+)", blob).group(1)
    division = re.search(r"balance of (.+?), in credits", item["question"]).group(1)
    code = re.search(rf"{division} operates exclusively under (Project \w+)", blob).group(1)
    total = 0
    for memo in memos:
        if "VOIDED" in memo or code not in memo or "operates" in memo:
            continue
        total += int(re.search(r"([+-]\d+) credits", memo).group(1))
    return str(total)


class TestHotKV(unittest.TestCase):
    def test_shape(self):
        for lane in range(4):
            items = R.make_hotkv_inserts(7, lane, count=3)
            self.assertEqual(len(items), 3)
            for it in items:
                self.assertEqual(set(it), {"id", "pillar", "family", "inserts", "question", "answer", "answer_type"})
                self.assertIn(it["family"], R.HOTKV_FAMILIES)
                self.assertIn(it["answer_type"], ("token", "int", "entity"))
                self.assertIsInstance(it["answer"], str)
                self.assertGreaterEqual(len(it["inserts"]), 6)
                for depth, memo in it["inserts"]:
                    self.assertGreaterEqual(depth, 0.1)
                    self.assertLessEqual(depth, 0.9)
                    self.assertTrue(memo.startswith("[Archive Memo "))
                    self.assertNotIn('"', memo)
                    self.assertNotIn("\\", memo)
                    self.assertNotIn("\n", memo)
                    self.assertTrue(memo.isascii())
                    self.assertEqual(json.dumps(memo)[1:-1], memo)   # nothing needs a JSON escape

    def test_deterministic_and_distinct(self):
        self.assertEqual(R.make_hotkv_inserts(42, 1), R.make_hotkv_inserts(42, 1))
        self.assertNotEqual(R.make_hotkv_inserts(42, 1), R.make_hotkv_inserts(42, 2))
        self.assertNotEqual(R.make_hotkv_inserts(42, 1), R.make_hotkv_inserts(43, 1))
        json.loads(json.dumps(R.make_hotkv_inserts(42, 1)))   # survives a JSON round trip

    def test_families_rotate_with_lane(self):
        families = {R.make_hotkv_inserts(1, lane, count=1)[0]["family"] for lane in range(3)}
        self.assertEqual(families, set(R.HOTKV_FAMILIES))

    def test_ids_unique_across_lanes(self):
        ids = [it["id"] for lane in range(4) for it in R.make_hotkv_inserts(42, lane, count=3)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_answer_follows_from_memos(self):
        for seed in range(25):
            for lane in range(3):
                for it in R.make_hotkv_inserts(seed, lane, count=3):
                    self.assertEqual(solve_hotkv(it), it["answer"], it["id"])

    def test_answer_not_in_question(self):
        for seed in range(10):
            for it in R.make_hotkv_inserts(seed, 0, count=3):
                self.assertNotIn(it["answer"], it["question"])

    def test_grading(self):
        by_family = {it["family"]: it for it in R.make_hotkv_inserts(42, 0, count=3)}
        for family, it in by_family.items():
            ans = it["answer"]
            for text in (f"ANSWER: {ans}", f"Tracing the chain...\n\nANSWER: {ans}.", f"\\boxed{{{ans}}}",
                         f"So the result is {ans}", f"answer: {ans.lower()}"):
                passed, extracted = R.grade_hotkv_answer(it, text)
                self.assertTrue(passed, (family, text))
                self.assertEqual(extracted.upper(), ans.upper())
            self.assertEqual(R.grade_hotkv_answer(it, ""), (False, ""))
            self.assertFalse(R.grade_hotkv_answer(it, "I could not find the memos.")[0])
        ledger = by_family["ledger4hop"]
        wrong = str(int(ledger["answer"]) + 10)
        self.assertFalse(R.grade_hotkv_answer(ledger, f"ANSWER: {wrong}")[0])
        self.assertTrue(R.grade_hotkv_answer(ledger, f"ANSWER: {int(ledger['answer']):,} credits")[0])
        # the stated answer wins over a correct value met earlier in the working
        self.assertFalse(R.grade_hotkv_answer(ledger, f"Maybe {ledger['answer']}?\nANSWER: {wrong}")[0])
        # a decoy does not pass
        vt = by_family["vt4hop"]
        decoys = set(re.findall(r"= ([A-Z]{2}\d{5})\.", " ".join(m for _, m in vt["inserts"]))) - {vt["answer"]}
        self.assertEqual(len(decoys), 2)
        for decoy in decoys:
            self.assertFalse(R.grade_hotkv_answer(vt, f"ANSWER: {decoy}")[0])


# ---------------------------------------------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------------------------------------------


def perfect_agent(messages, tools=None, max_tokens=2048, stream=True):
    """Solves each of the five tasks with real tool calls, from what the tool results say."""
    task = messages[1]["content"]
    results = [m["content"] for m in messages if m["role"] == "tool"]
    if "Which port" in task:
        if not results:
            return reply(tool_calls=[call("read_file", path="/app/config/prod.yaml")])
        if len(results) == 1:
            port = re.search(r"listen_port: (\d+)", results[0]).group(1)
            return reply(tool_calls=[call("write_file", path="/app/answer.txt", content=port)])
        return reply(tool_calls=[call("finish", answer="written")])
    if "misspelled" in task:
        if not results:
            return reply(tool_calls=[call("search_files", pattern="databse_url", path="/app/config")])
        if len(results) == 1:
            paths = sorted({line.split(":")[0] for line in results[0].splitlines()})
            return reply(tool_calls=[call("read_file", path=p) for p in paths])
        if len(results) == 3:
            return reply(tool_calls=[
                call("write_file", path=p, content=text.replace("databse_url", "database_url"))
                for p, text in zip(("/app/config/dev.yaml", "/app/config/prod.yaml"), results[1:])])
        return reply(tool_calls=[call("finish", answer="fixed")])
    if "TODO" in task:
        if not results:
            return reply(tool_calls=[call("search_files", pattern="TODO", path="/app/src")])
        return reply(tool_calls=[call("finish", answer=f"There are {len(results[0].splitlines())} TODO comments.")])
    if "staging.yaml" in task:
        if not results:
            return reply(tool_calls=[call("read_file", path="app/config/prod.yaml")])   # no leading slash
        if len(results) == 1:
            port = re.search(r"listen_port (\d+)", task).group(1)
            replicas = re.search(r"and (\d+) replicas", task).group(1)
            text = re.sub(r"listen_port: \d+", f"listen_port: {port}", results[0])
            text = re.sub(r"replicas: \d+", f"replicas: {replicas}", text)
            return reply(tool_calls=[call("write_file", path="/app/config/staging.yaml", content=text)])
        return reply(tool_calls=[call("finish", answer="created")])
    if "slug()" in task:
        if not results:
            return reply(tool_calls=[call("read_file", path="/app/src/util.py")])
        sep = re.search(r"replace\(' ', '(.)'\)", results[0]).group(1)
        return reply(f"It lowercases the text and replaces spaces with '{sep}'.")   # plain reply, no finish call
    raise AssertionError(f"unknown task: {task}")


class TestAgentTools(unittest.TestCase):
    def test_schema(self):
        names = [t["function"]["name"] for t in R.AGENT_TOOLS]
        self.assertEqual(names, ["list_dir", "read_file", "search_files", "write_file", "finish"])
        for t in R.AGENT_TOOLS:
            self.assertEqual(t["type"], "function")
            self.assertEqual(t["function"]["parameters"]["type"], "object")
        json.dumps(R.AGENT_TOOLS)

    def test_world_is_seeded(self):
        self.assertEqual(R.make_agent_world(42), R.make_agent_world(42))
        worlds = {json.dumps(R.make_agent_world(s)["files"], sort_keys=True) for s in range(20)}
        self.assertGreater(len(worlds), 10)
        for s in range(20):
            w = R.make_agent_world(s)
            self.assertEqual(sum(text.count("TODO") for text in w["files"].values()), w["todos"])
            self.assertIn(f"listen_port: {w['prod_port']}", w["files"]["/app/config/prod.yaml"])

    def test_sandbox(self):
        box = R.AgentSandbox(R.make_agent_world(42)["files"])
        self.assertEqual(box.list_dir("/app"), "README.md\nconfig/\nsrc/")
        self.assertEqual(box.list_dir("/app/config/"), "base.yaml\ndev.yaml\nprod.yaml")
        self.assertTrue(box.list_dir("/nope").startswith("error:"))
        self.assertTrue(box.read_file("/app/missing").startswith("error:"))
        self.assertIn("/app/config/prod.yaml:1:listen_port", box.search_files("listen_port", "/app/config"))
        self.assertEqual(box.search_files("zzz-not-there"), "no matches")
        self.assertTrue(box.search_files("(").startswith("error:"))
        box.write_file("app/new.txt", "hi")
        self.assertEqual(box.read_file("/app/new.txt"), "hi")

    def test_full_loop_all_pass(self):
        lock, seen = threading.Lock(), []

        def chat(messages, tools=None, max_tokens=2048, stream=True):
            with lock:
                seen.append((tools, max_tokens, stream))
            return perfect_agent(messages, tools, max_tokens, stream)

        res = R.run_agent_tools(chat, seed=42, concurrency=4, max_tokens=777, stream=False, task_count=5)
        self.assertEqual(res["pillar"], "agent_tools")
        self.assertEqual((res["total"], res["passed"], res["acc_pct"]), (5, 5, 100.0))
        self.assertEqual(res["ci95"], R.wilson_ci(5, 5))
        self.assertEqual((res["truncated"], res["thinking_truncated"], res["errors"]), (0, 0, 0))
        self.assertGreaterEqual(res["wall_seconds"], 0)
        self.assertEqual([it["id"] for it in res["items"]], [f"agent_tools/{n}/0" for n in R.AGENT_TASK_NAMES])
        for it in res["items"]:
            self.assertEqual(set(it), {"id", "pillar", "passed", "finish_reason", "truncated", "thinking_truncated",
                                       "turns", "latency_s", "error", "detail"})
            self.assertTrue(it["passed"], it)
            self.assertGreaterEqual(it["turns"], 2)
            self.assertGreater(it["latency_s"], 0)
        self.assertTrue(all(s == (R.AGENT_TOOLS, 777, False) for s in seen))
        json.dumps(res)

    def test_more_tasks_use_new_trees_and_other_seeds_pass(self):
        res = R.run_agent_tools(perfect_agent, seed=3, concurrency=2, task_count=12)
        self.assertEqual((res["total"], res["passed"]), (12, 12))
        self.assertEqual(len({it["id"] for it in res["items"]}), 12)
        for seed in range(8):
            self.assertEqual(R.run_agent_tools(perfect_agent, seed=seed, concurrency=1)["passed"], 5, seed)

    def test_lazy_agent_fails(self):
        res = R.run_agent_tools(lambda m, **kw: reply("I think it is 8443 and 3, with a hyphen or underscore."),
                                seed=42, task_count=5)
        by_name = {it["id"].split("/")[1]: it for it in res["items"]}
        self.assertFalse(by_name["find-port"]["passed"])
        self.assertFalse(by_name["fix-typo"]["passed"])
        self.assertFalse(by_name["new-file"]["passed"])
        self.assertTrue(all(it["turns"] == 1 for it in res["items"]))

    def test_bad_calls_are_counted_and_answered(self):
        script = [
            reply(tool_calls=[{"id": "c1", "function": {"name": "read_file", "arguments": "{not json"}}]),
            reply(tool_calls=[call("delete_everything", path="/")]),
            reply(tool_calls=[{"id": "c3", "function": {"name": "read_file",
                                                        "arguments": json.dumps({R.REFUSED: "schema violation"})}}]),
            reply(tool_calls=[call("read_file", nonsense="x")]),
            reply(tool_calls=[call("finish", answer="gave up")]),
        ]
        seen = []

        def chat(messages, **kw):
            seen.append([m["content"] for m in messages if m["role"] == "tool"])
            return script[len(seen) - 1]

        res = R.run_agent_tools(chat, seed=42, concurrency=1, task_count=1)
        item = res["items"][0]
        self.assertFalse(item["passed"])
        self.assertIsNone(item["error"])
        self.assertEqual(item["turns"], 5)
        self.assertEqual(item["detail"]["bad_args"], 2)
        self.assertEqual(item["detail"]["unknown"], 1)
        self.assertEqual(item["detail"]["refused"], 1)
        self.assertEqual(item["detail"]["answer"], "gave up")
        self.assertEqual(seen[-1][0], "error: arguments are not valid JSON")
        self.assertEqual(seen[-1][1], "error: no tool named delete_everything")
        self.assertEqual(seen[-1][2], "error: schema violation")
        self.assertTrue(seen[-1][3].startswith("error:"))

    def test_turn_limit(self):
        res = R.run_agent_tools(lambda m, **kw: reply(tool_calls=[call("list_dir", path="/app")]), task_count=1)
        self.assertEqual(res["items"][0]["turns"], R.AGENT_MAX_TURNS)
        self.assertFalse(res["items"][0]["passed"])

    def test_truncation_and_errors(self):
        res = R.run_agent_tools(lambda m, **kw: reply("", finish_reason="length", reasoning="let me think"),
                                task_count=5)
        self.assertEqual((res["passed"], res["truncated"], res["thinking_truncated"]), (0, 5, 5))
        self.assertTrue(all(it["finish_reason"] == "length" for it in res["items"]))

        def broken(messages, **kw):
            raise ConnectionError("server went away")

        res = R.run_agent_tools(broken, task_count=3)
        self.assertEqual((res["total"], res["passed"], res["errors"]), (3, 0, 3))
        self.assertIn("server went away", res["items"][0]["error"])


# ---------------------------------------------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------------------------------------------


class TestGraders(unittest.TestCase):
    def grade(self, grader, answer, content, **meta):
        return R.grade_item({"id": "x", "grader": grader, "answer": answer, "meta": meta}, content)[0]

    def test_boxed_extraction(self):
        self.assertEqual(R.extract_last_boxed(r"first \boxed{1} then \boxed{\frac{a}{b}}"), r"\frac{a}{b}")
        self.assertEqual(R.extract_last_boxed(r"\fbox{x}"), "x")
        self.assertIsNone(R.extract_last_boxed("no box"))
        self.assertIsNone(R.extract_last_boxed(r"\boxed{unclosed"))

    def test_exact(self):
        self.assertTrue(self.grade("exact", "Paris", "ANSWER: paris."))
        self.assertTrue(self.grade("exact", "Paris", "  Paris  "))
        self.assertTrue(self.grade("exact", "Paris", "Let me think.\nParis"))
        self.assertTrue(self.grade("exact", "42", r"\boxed{42}"))
        self.assertFalse(self.grade("exact", "Paris", "ANSWER: Lyon"))
        self.assertFalse(self.grade("exact", "Paris", "It is not Paris but Lyon"))

    def test_math_stdlib(self):
        pairs = [(r"\boxed{\dfrac{1}{2}}", r"\frac12"), (r"\boxed{0.5}", r"\frac{1}{2}"),
                 (r"\boxed{2\sqrt{3}}", r"\sqrt{12}"), (r"\boxed{1,000}", "1000"), (r"\boxed{90^\circ}", "90"),
                 (r"\boxed{x = 5}", "5"), (r"\boxed{\text{east}}", "east"), (r"\boxed{10\%}", "10"),
                 (r"\boxed{(3, \frac{\pi}{2})}", r"\left( 3, \frac{\pi}{2} \right)"),
                 (r"\boxed{-2 \le x < 3}", "[-2,3)"), (r"\boxed{3, 1}", "1, 3"), (r"\boxed{\pm 2}", "2, -2"),
                 (r"\boxed{\begin{pmatrix} 1 \\ 0.5 \end{pmatrix}}", r"\begin{pmatrix} 1 \\ \frac{1}{2} \end{pmatrix}"),
                 (r"\boxed{5 \text{ cm}}", "5"), ("work... #### 17", "17"), ("The final answer is 12", "12"),
                 (r"\boxed{2^{10}}", "1024"), (r"\boxed{3\pi}", r"\pi \cdot 3")]
        for content, gold in pairs:
            self.assertTrue(self.grade("math", gold, content), (content, gold))
        for content, gold in [(r"\boxed{\frac{1}{3}}", r"\frac{1}{2}"), (r"\boxed{(2,3)}", "[2,3]"),
                              (r"\boxed{7}", "8"), ("no answer given", "8"), (r"\boxed{(1,2)}", "(2,1)")]:
            self.assertFalse(self.grade("math", gold, content), (content, gold))

    def test_math_without_sympy(self):
        saved = list(R._SYMPY)
        R._SYMPY[:] = [None]
        try:
            self.assertTrue(R.math_equiv(r"\frac{3}{6}", "0.5"))
            self.assertTrue(R.math_equiv(r"2\sqrt{3}", r"\sqrt{12}"))
            self.assertFalse(R.math_equiv("x+1", "1+x"))   # symbolic: needs SymPy
        finally:
            R._SYMPY[:] = saved

    @unittest.skipUnless(R._sympy(), "SymPy is not installed")
    def test_math_with_sympy(self):
        self.assertTrue(R.math_equiv("x+1", "1+x"))
        self.assertTrue(R.math_equiv(r"\frac{x^2-1}{x-1}", "x+1"))
        self.assertFalse(R.math_equiv("x+1", "x+2"))

    def test_math_hostile_input_is_not_evaluated(self):
        for bad in ("__import__('os').system('true')", "9**9**9**9", "(" * 500, "().__class__"):
            self.assertIsNone(R._numeric_value(bad))
        self.assertFalse(self.grade("math", "5", r"\boxed{__import__('os').getcwd()}"))

    def test_gsm8k(self):
        self.assertTrue(self.grade("gsm8k", "18", "She makes $18 a day.\n#### 18"))
        self.assertTrue(self.grade("gsm8k", "long working #### 1,250", r"\boxed{1250}"))
        self.assertTrue(self.grade("gsm8k", "18", "First 3 eggs, then 4, so she earns 18 dollars."))
        self.assertTrue(self.grade("gsm8k", "18", r"\boxed{\$18.00}"))
        self.assertFalse(self.grade("gsm8k", "18", "#### 19"))
        self.assertFalse(self.grade("gsm8k", "18", "no numbers here"))

    def test_gpqa(self):
        self.assertTrue(self.grade("gpqa", "C", r"Reasoning about A and B... \boxed{C}"))
        self.assertTrue(self.grade("gpqa", "C", r"\boxed{\text{C}}"))
        self.assertTrue(self.grade("gpqa", "(C)", r"\boxed{C) 4.2 eV}"))
        self.assertTrue(self.grade("gpqa", "B", "The answer is (B)"))
        self.assertFalse(self.grade("gpqa", "C", r"\boxed{A}"))
        self.assertFalse(self.grade("gpqa", "C", "I cannot decide."))

    def test_code_humaneval_shape(self):
        meta = {"entry_point": "add", "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n",
                "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"}
        good_full = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertTrue(self.grade("code", None, good_full, **meta))
        self.assertTrue(self.grade("code", None, "    return a + b\n", **meta))            # a body only
        self.assertTrue(self.grade("code", None, "```python\nreturn a + b\n```", **meta))   # a body, not indented
        passed, why = R.grade_item({"grader": "code", "meta": meta}, "```python\ndef add(a, b):\n    return a - b\n```")
        self.assertFalse(passed)
        self.assertIn("AssertionError", why)
        self.assertFalse(self.grade("code", None, "```python\ndef add(a, b:\n```", **meta))

    def test_code_stdin_cases_and_timeout(self):
        tests = [{"input": "2 3\n", "output": "5\n"}, {"input": "10 -4\n", "output": "6"}]
        self.assertTrue(self.grade("code", None, "```python\na, b = map(int, input().split())\nprint(a + b)\n```",
                                   tests=tests))
        self.assertFalse(self.grade("code", None, "```python\nprint(5)\n```", tests=tests))
        passed, why = R.grade_item({"grader": "code", "meta": {"tests": tests, "timeout": 1}},
                                   "```python\nwhile True:\n    pass\n```")
        self.assertEqual((passed, why), (False, "case 0: timeout"))
        self.assertEqual(R.grade_item({"grader": "code", "meta": {}}, "print(1)"), (False, "no test"))

    def test_code_runs_in_its_own_directory(self):
        probe = "import os\nassert 'realmark-code-' in os.getcwd()\nassert os.listdir('.') == ['solution.py']\n"
        self.assertTrue(self.grade("code", "assert True", f"```python\n{probe}```"))
        self.assertIn(R.sandbox_prefix(), ([], ["unshare", "-rn"]))

    def test_bfcl(self):
        want = [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}]
        self.assertTrue(self.grade("bfcl", want, '[{"name": "get_weather", "arguments": {"city": "paris", "unit": "c"}}]'))
        self.assertTrue(self.grade("bfcl", want, '```json\n{"name": "get_weather", "arguments": {"city": "Paris", '
                                                 '"unit": "c", "days": 1}}\n```'))
        self.assertTrue(self.grade("bfcl", [{"get_weather": {"city": "Paris"}}],
                                   'I will call: {"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}'))
        self.assertFalse(self.grade("bfcl", want, '[{"name": "get_weather", "arguments": {"city": "Lyon", "unit": "c"}}]'))
        self.assertFalse(self.grade("bfcl", want, '[{"name": "get_time", "arguments": {"city": "Paris", "unit": "c"}}]'))
        self.assertFalse(self.grade("bfcl", want, '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'))
        self.assertFalse(self.grade("bfcl", want, "I would check the weather."))

    def test_json(self):
        self.assertTrue(self.grade("json", {"a": 1, "b": [1, 2.0]}, 'Sure:\n```json\n{"b": [1, 2], "a": 1.0}\n```'))
        self.assertTrue(self.grade("json", '{"a": 1}', 'The result is {"a": 1} as asked.'))
        self.assertFalse(self.grade("json", {"a": 1}, '{"a": 2}'))
        self.assertFalse(self.grade("json", {"a": True}, '{"a": 1}'))
        self.assertFalse(self.grade("json", {"a": 1}, "not json"))

    def test_grader_choice_and_empty_reply(self):
        self.assertEqual(R.grader_for({"pillar": "math"}), "math")
        self.assertEqual(R.grader_for({"bench": "math500"}), "math")
        self.assertEqual(R.grader_for({"bench": "gsm8k_500"}), "gsm8k")
        self.assertEqual(R.grader_for({"bench": "gpqa_diamond"}), "gpqa")
        self.assertEqual(R.grader_for({"bench": "humaneval"}), "code")
        self.assertEqual(R.grader_for({"pillar": "lcb"}), "code")
        self.assertEqual(R.grader_for({"pillar": "bfcl"}), "bfcl")
        self.assertEqual(R.grader_for({"pillar": "longctx"}), "exact")
        self.assertEqual(R.grader_for({"pillar": "math", "grader": "exact"}), "exact")
        # an answer that is only in the reasoning was not given
        self.assertEqual(R.grade_item({"grader": "exact", "answer": "7"}, "", "ANSWER: 7"), (False, ""))
        self.assertEqual(R.grade_item({"grader": "exact", "answer": "7"}, None), (False, ""))


# ---------------------------------------------------------------------------------------------------------------
# Eval packs
# ---------------------------------------------------------------------------------------------------------------

PACK_ROWS = [
    {"id": "m1", "pillar": "math", "prompt": "What is 1/2 + 1/4? Box it.", "answer": "\\frac{3}{4}"},
    {"id": "g1", "bench": "gsm8k", "prompt_text": "Tom has 3 apples and buys 4. How many?", "answer": "#### 7"},
    {"id": "q1", "pillar": "gpqa", "prompt": "Pick A-D.", "answer": "B", "meta": {"domain": "physics"}},
    {"id": "c1", "pillar": "lcb", "prompt": "Write double(x).",
     "meta": {"entry_point": "double", "test": "def check(candidate):\n    assert candidate(4) == 8\n"}},
    {"id": "e1", "pillar": "longctx", "prompt": "Which city?", "answer": "Oslo", "grader": "exact"},
    {"id": "t1", "pillar": "bfcl", "prompt": "Weather in Paris?", "answer": [{"name": "w", "arguments": {"city": "Paris"}}],
     "meta": {"tools": [{"type": "function", "function": {"name": "w", "parameters": {"type": "object"}}}],
              "max_tokens": 256}},
]
GOOD = {"m1": "\\boxed{0.75}", "g1": "3 + 4 = 7\n#### 7", "q1": "\\boxed{B}", "e1": "ANSWER: Oslo",
        "c1": "```python\ndef double(x):\n    return 2 * x\n```"}


class TestEvalPack(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.jsonl = Path(self.dir.name) / "canary.jsonl"
        self.jsonl.write_text("\n".join(json.dumps(r) for r in PACK_ROWS) + "\n\n")

    def test_load_jsonl(self):
        pack = R.load_eval_pack(str(self.jsonl))
        self.assertEqual(pack["name"], "canary")
        self.assertRegex(pack["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual([it["id"] for it in pack["items"]], ["m1", "g1", "q1", "c1", "e1", "t1"])
        self.assertEqual([it["pillar"] for it in pack["items"]], ["math", "gsm8k", "gpqa", "lcb", "longctx", "bfcl"])
        self.assertEqual([it["grader"] for it in pack["items"]], ["math", "gsm8k", "gpqa", "code", "exact", "bfcl"])
        self.assertEqual(pack["items"][1]["prompt"], "Tom has 3 apples and buys 4. How many?")
        self.assertIsNone(pack["items"][3]["answer"])
        self.assertEqual(pack["items"][0]["meta"], {})
        self.assertEqual(R.load_eval_pack(str(self.jsonl))["sha256"], pack["sha256"])

    def test_load_json_forms(self):
        named = Path(self.dir.name) / "file.json"
        named.write_text(json.dumps({"name": "c251-canary", "items": PACK_ROWS}, indent=1))
        pack = R.load_eval_pack(str(named))
        self.assertEqual((pack["name"], len(pack["items"])), ("c251-canary", 6))
        bare = Path(self.dir.name) / "bare.json"
        bare.write_text(json.dumps(PACK_ROWS))
        self.assertEqual((R.load_eval_pack(str(bare))["name"], len(R.load_eval_pack(str(bare))["items"])), ("bare", 6))
        self.assertNotEqual(pack["sha256"], R.load_eval_pack(str(self.jsonl))["sha256"])

    def test_load_rejects_bad_packs(self):
        bad = Path(self.dir.name) / "bad.jsonl"
        bad.write_text('{"id": "a", "pillar": "math"}\n')
        with self.assertRaisesRegex(ValueError, "no prompt"):
            R.load_eval_pack(str(bad))
        bad.write_text('{"id": "a", "prompt": "x"}\n{"id": "a", "prompt": "y"}\n')
        with self.assertRaisesRegex(ValueError, "twice"):
            R.load_eval_pack(str(bad))
        with self.assertRaises(OSError):
            R.load_eval_pack(str(Path(self.dir.name) / "missing.jsonl"))

    def test_run_all_pass(self):
        pack = R.load_eval_pack(str(self.jsonl))
        lock, seen = threading.Lock(), {}

        def chat(messages, tools=None, max_tokens=2048, stream=True):
            prompt = messages[-1]["content"]
            item = next(it for it in pack["items"] if it["prompt"] == prompt)
            with lock:
                seen[item["id"]] = (tools, max_tokens)
            if item["id"] == "t1":   # a reply made only of tool calls
                return reply(tool_calls=[call("w", city="Paris")], finish_reason="tool_calls")
            return reply(GOOD[item["id"]])

        res = R.run_eval_pack(chat, pack, concurrency=3, max_tokens=4096)
        self.assertEqual((res["name"], res["sha256"]), (pack["name"], pack["sha256"]))
        self.assertEqual((res["total"], res["passed"], res["acc_pct"], res["errors"]), (6, 6, 100.0, 0))
        self.assertEqual(res["ci95"], R.wilson_ci(6, 6))
        self.assertEqual(set(res["pillars"]), {"math", "gsm8k", "gpqa", "lcb", "longctx", "bfcl"})
        for stats in res["pillars"].values():
            self.assertEqual(set(stats), {"total", "passed", "acc_pct", "ci95", "truncated", "thinking_truncated"})
            self.assertEqual((stats["total"], stats["passed"]), (1, 1))
        self.assertEqual([it["id"] for it in res["items"]], [it["id"] for it in pack["items"]])   # pack order kept
        self.assertEqual(seen["m1"], (None, 4096))
        self.assertEqual(seen["t1"][1], 256)
        self.assertEqual(seen["t1"][0][0]["function"]["name"], "w")
        json.dumps(res)

    def test_run_tracks_truncation_and_errors(self):
        pack = R.load_eval_pack(str(self.jsonl))

        def chat(messages, tools=None, max_tokens=2048, stream=True):
            prompt = messages[-1]["content"]
            if "1/2" in prompt:      # cut while thinking: no visible text
                return reply("", finish_reason="length", reasoning="so 1/2 is 2/4 and")
            if "Tom" in prompt:      # cut after the answer was already written
                return reply("#### 7\nTo double check,", finish_reason="length")
            if "Pick" in prompt:
                raise TimeoutError("read timed out")
            if "city" in prompt:     # cut with reasoning and a wrong partial answer
                return reply("ANSWER: Ber", finish_reason="length", reasoning="thinking")
            return reply("no idea")

        res = R.run_eval_pack(chat, pack, concurrency=2)
        by_id = {it["id"]: it for it in res["items"]}
        self.assertEqual((res["total"], res["passed"], res["truncated"], res["thinking_truncated"], res["errors"]),
                         (6, 1, 3, 2, 1))
        self.assertEqual((by_id["m1"]["passed"], by_id["m1"]["truncated"], by_id["m1"]["thinking_truncated"]),
                         (False, True, True))
        self.assertEqual((by_id["g1"]["passed"], by_id["g1"]["truncated"], by_id["g1"]["thinking_truncated"]),
                         (True, True, False))
        self.assertEqual((by_id["e1"]["truncated"], by_id["e1"]["thinking_truncated"]), (True, True))
        self.assertIn("read timed out", by_id["q1"]["error"])
        self.assertFalse(by_id["q1"]["passed"])
        self.assertEqual(res["pillars"]["math"]["thinking_truncated"], 1)
        self.assertEqual(res["pillars"]["gsm8k"]["truncated"], 1)

    def test_system_prompt_is_sent(self):
        seen = []
        pack = {"name": "p", "sha256": "0" * 64, "items": [
            {"id": "a", "pillar": "x", "prompt": "Say hi", "answer": "hi", "grader": "exact", "system": "Be brief."}]}
        res = R.run_eval_pack(lambda m, **kw: seen.append(m) or reply("hi"), pack, concurrency=1)
        self.assertEqual(res["passed"], 1)
        self.assertEqual([m["role"] for m in seen[0]], ["system", "user"])


# ---------------------------------------------------------------------------------------------------------------
# Summary and comparison
# ---------------------------------------------------------------------------------------------------------------


def graded_hotkv(seed, pass_ids=()):
    items = []
    for lane in range(3):
        for it in R.make_hotkv_inserts(seed, lane, count=1):
            passed = it["family"] in pass_ids
            items.append({**it, "passed": passed, "truncated": not passed, "thinking_truncated": not passed,
                          "extracted": it["answer"] if passed else "", "error": None})
    return items


def fake_pack_result(pass_ids, n=10, sha="a" * 64):
    items = [{"id": f"p{i}", "pillar": "math" if i < n // 2 else "gpqa", "passed": f"p{i}" in pass_ids,
              "truncated": False, "thinking_truncated": False, "error": None} for i in range(n)]
    return {"name": "canary", "sha256": sha, "items": items}


class TestSummaryAndCompare(unittest.TestCase):
    def summary(self, hot_pass, pack_pass, agent=True, sha="a" * 64):
        agent_res = R.run_agent_tools(perfect_agent, seed=42) if agent else None
        return R.summarize_intelligence_eval(graded_hotkv(42, hot_pass), agent_res, fake_pack_result(pack_pass, sha=sha),
                                             wall_seconds=12.3456, mode="full")

    def test_summary(self):
        s = self.summary({"vt4hop"}, {"p0", "p1", "p7"})
        self.assertEqual(set(s), {"mode", "pack_name", "pack_sha256", "total", "passed", "acc_pct", "ci95",
                                  "truncated", "thinking_truncated", "trunc_rate_pct", "thinking_trunc_rate_pct",
                                  "errors", "wall_seconds", "pillars", "items"})
        self.assertEqual((s["mode"], s["pack_name"], s["pack_sha256"]), ("full", "canary", "a" * 64))
        self.assertEqual((s["total"], s["passed"]), (18, 1 + 5 + 3))
        self.assertEqual(s["acc_pct"], 50.0)
        self.assertEqual(s["ci95"], R.wilson_ci(9, 18))
        self.assertEqual((s["truncated"], s["thinking_truncated"]), (2, 2))
        self.assertEqual(s["trunc_rate_pct"], 11.11)
        self.assertEqual(s["thinking_trunc_rate_pct"], 11.11)
        self.assertEqual((s["errors"], s["wall_seconds"]), (0, 12.346))
        self.assertEqual({k: (v["total"], v["passed"]) for k, v in s["pillars"].items()},
                         {"hotkv": (3, 1), "agent_tools": (5, 5), "math": (5, 2), "gpqa": (5, 1)})
        self.assertEqual(len({it["id"] for it in s["items"]}), 18)
        self.assertTrue(all("inserts" not in it for it in s["items"]))
        json.dumps(s)

    def test_summary_of_nothing_and_pack_meta(self):
        s = R.summarize_intelligence_eval([], None, None, 0.0, "hotkv")
        self.assertEqual((s["total"], s["passed"], s["acc_pct"], s["ci95"], s["pillars"], s["items"]),
                         (0, 0, 0.0, [0.0, 0.0], {}, []))
        self.assertIsNone(s["pack_name"])
        s = R.summarize_intelligence_eval([], None, fake_pack_result(set()), 1.0, "pack",
                                          pack_meta={"name": "other", "sha256": "b" * 64})
        self.assertEqual((s["pack_name"], s["pack_sha256"]), ("other", "b" * 64))

    def reports(self):
        a = {"model": "base", "version": "ripal-v19", "geometric_mean_score": 1000.0,
             "cold_prefill": {"ttft_s": 4.0, "tok_s": 2000.0}, "mixed_load": 50.0,
             "intelligence_eval": self.summary({"vt4hop"}, {"p0", "p1", "p7"})}
        b = {"model": "quant", "version": "ripal-v19", "geometric_mean_score": 1100.0,
             "cold_prefill": {"ttft_s": 3.0, "tok_s": 2500.0}, "mixed_load": 60.0,
             "intelligence_eval": self.summary({"vt4hop", "ledger4hop"}, {"p0", "p2", "p3", "p4", "p7", "p8", "p9"})}
        return a, b

    def test_compare(self):
        a, b = self.reports()
        cmp = R.compare_reports(a, b)
        speed = {r["metric"]: r for r in cmp["speed"]}
        self.assertEqual(set(speed), {"geometric_mean_score", "cold_prefill.ttft_s", "cold_prefill.tok_s", "mixed_load"})
        self.assertEqual((speed["geometric_mean_score"]["delta"], speed["geometric_mean_score"]["delta_pct"]), (100.0, 10.0))
        self.assertEqual(speed["cold_prefill.ttft_s"]["delta"], -1.0)
        self.assertEqual(speed["mixed_load"]["delta_pct"], 20.0)
        overall = cmp["intelligence"]["overall"]
        self.assertEqual((overall["n"], overall["a_passed"], overall["b_passed"]), (18, 9, 14))
        self.assertEqual((overall["a_only"], overall["b_only"]), (1, 6))
        self.assertAlmostEqual(overall["p_value"], R.mcnemar_exact(1, 6))
        self.assertAlmostEqual(overall["p_value"], 0.125)
        self.assertEqual(overall["delta_pp"], round(100 * 14 / 18 - 100 * 9 / 18, 2))
        pillars = cmp["intelligence"]["pillars"]
        self.assertEqual(set(pillars), {"hotkv", "agent_tools", "math", "gpqa"})
        self.assertEqual((pillars["math"]["a_only"], pillars["math"]["b_only"], pillars["math"]["delta_pp"]), (1, 3, 40.0))
        self.assertEqual((pillars["agent_tools"]["delta_pp"], pillars["agent_tools"]["p_value"]), (0.0, 1.0))
        self.assertEqual((pillars["hotkv"]["a_only"], pillars["hotkv"]["b_only"]), (0, 1))
        self.assertTrue(cmp["intelligence"]["same_pack"])
        self.assertEqual((cmp["a"]["model"], cmp["b"]["model"]), ("base", "quant"))
        json.dumps(cmp)

    def test_compare_uses_only_common_ids(self):
        a, b = self.reports()
        b["intelligence_eval"] = self.summary({"vt4hop"}, {"p0"}, agent=False, sha="c" * 64)
        cmp = R.compare_reports(a, b)
        self.assertEqual(cmp["intelligence"]["overall"]["n"], 13)
        self.assertNotIn("agent_tools", cmp["intelligence"]["pillars"])
        self.assertFalse(cmp["intelligence"]["same_pack"])
        self.assertEqual((cmp["intelligence"]["a_items"], cmp["intelligence"]["b_items"]), (18, 13))
        self.assertIn("different eval packs", R.format_compare_table(cmp))

    def test_compare_reports_without_the_optional_parts(self):
        cmp = R.compare_reports({"geometric_mean_score": 900.0}, {"geometric_mean_score": 945.0, "mixed_load": 3.0})
        self.assertEqual([r["metric"] for r in cmp["speed"]], ["geometric_mean_score"])
        self.assertIsNone(cmp["intelligence"])
        text = R.format_compare_table(cmp)
        self.assertIn("Intelligence: not in both reports.", text)
        self.assertIn("+5.0%", text)
        empty = R.compare_reports({}, {})
        self.assertEqual((empty["speed"], empty["intelligence"]), ([], None))
        self.assertIn("Speed: no metric in both reports.", R.format_compare_table(empty))

    def test_format_table(self):
        text = R.format_compare_table(R.compare_reports(*self.reports()))
        lines = text.splitlines()
        self.assertEqual(lines[0], "A: base    B: quant")
        for needle in ("geometric_mean_score", "cold_prefill.ttft_s", "mixed_load", "McNemar p", "ALL", "hotkv",
                       "agent_tools", "0.1250", "+27.8"):
            self.assertIn(needle, text)
        self.assertTrue(all(line == line.rstrip() for line in lines))


if __name__ == "__main__":
    unittest.main()
