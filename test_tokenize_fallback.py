import io
import unittest
from urllib.error import HTTPError

import ripal


class FakeTokenizeClient(ripal.Client):
    def __init__(self, base_url="http://127.0.0.1:9999/v1", context_window=131072, routes=None, chat_prompt_tokens=None):
        super().__init__(base_url, "test-model")
        self.context_window = context_window
        self.routes = routes or {}
        self.chat_prompt_tokens = chat_prompt_tokens
        self.calls = []

    def json_request(self, url, body=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/chat/completions"):
            if self.chat_prompt_tokens is None:
                raise HTTPError(url, 400, "context overflow", {}, io.BytesIO(b""))
            return {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": self.chat_prompt_tokens, "completion_tokens": 1}}
        handler = self.routes.get(url)
        if handler is None:
            raise HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        return handler(body)


class TokenizeFallbackTests(unittest.TestCase):
    def test_falls_back_from_root_tokenize_to_v1_tokenize(self):
        client = FakeTokenizeClient(
            routes={"http://127.0.0.1:9999/v1/tokenize": lambda body: {"count": 4321}},
        )
        budget = ripal.ContextBudget(client, ripal.TOOLS, output_tokens=1024)
        msgs = [{"role": "user", "content": "hello world " * 100}]
        self.assertEqual(budget.count(msgs), 4321)
        self.assertTrue(budget.tokenizer_available)
        # Second call reuses the discovered /v1/tokenize endpoint directly without hitting root /tokenize again.
        client.calls.clear()
        msgs2 = msgs + [{"role": "user", "content": "x" * 200000}]
        self.assertEqual(budget.count(msgs2), 4321)
        self.assertEqual(client.calls, ["http://127.0.0.1:9999/v1/tokenize"])

    def test_calibrates_from_prompt_tokens_when_no_tokenize_route_exists(self):
        # 260 KB history (~65,000 real tokens @ ~4 B/tok) fits easily in a 131K window,
        # whereas uncalibrated 1 B/tok (~260,000) would falsely raise ContextLimitReached.
        history = [{"role": "user", "content": "alpha beta gamma delta " * 11500}]
        tail = [{"role": "user", "content": "transform these words " * 400}]
        client = FakeTokenizeClient(context_window=131072, routes={}, chat_prompt_tokens=65000)
        budget = ripal.ContextBudget(client, ripal.TOOLS, output_tokens=2048)

        counted = budget.check(history + tail, "next task")
        self.assertGreater(counted, 65000)
        self.assertLess(counted, 90000)
        self.assertEqual(budget.source, "calibrated UTF-8 size estimate (from prompt_tokens)")

    def test_genuine_context_overflow_still_raises_when_tokenize_unavailable(self):
        history = [{"role": "user", "content": "alpha beta gamma delta " * 11500}]
        client = FakeTokenizeClient(context_window=32768, routes={}, chat_prompt_tokens=65000)
        budget = ripal.ContextBudget(client, ripal.TOOLS, output_tokens=2048)
        with self.assertRaises(ripal.ContextLimitReached):
            budget.check(history, "next task")


if __name__ == "__main__":
    unittest.main()
