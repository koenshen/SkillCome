"""Local, mocked SDK responses only. No training data or live endpoint required."""
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai.types.chat import ChatCompletion

from skillopt.model import azure_openai as api, sensetime_quota, trace_recorder


class TraceRecorderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "traces"
        self.client = Mock(base_url="https://token.sensetime.com/api/v1", api_key="mock-private-key")
        self.create = self.client.chat.completions.create
        self.usage = dict(prompt_tokens=44, completion_tokens=23, total_tokens=67,
                          completion_tokens_details={"reasoning_tokens": 21}, prompt_cache_hit_tokens=3)
        self.ok = ChatCompletion(
            id="resp-1", model="served", created=1, object="chat.completion", usage=self.usage,
            choices=[dict(index=0, finish_reason="stop", message=dict(
                role="assistant", content="43", reasoning_content="mock\n思考"))],
        )
        self.create.return_value = self.ok
        for patcher in (
            patch.dict(os.environ, {"LLM_TRACE_DIR": str(self.root)}),
            patch.object(api, "get_optimizer_client", return_value=self.client),
            patch.object(api, "get_target_client", return_value=self.client),
            patch.object(api, "tracker", api.TokenTracker()),
            patch.object(api, "OPTIMIZER_DEPLOYMENT", "same-model"),
            patch.object(api, "TARGET_DEPLOYMENT", "same-model"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def read(self, role):
        raw = (self.root / f"{role}.jsonl").read_text()
        self.assertNotIn("mock-private-key", raw)
        return [json.loads(line) for line in raw.splitlines()]

    def test_trace_switch_preserves_usage_and_requests(self):
        with patch.dict(os.environ, {"LLM_TRACE_DIR": ""}):
            original, old = api.chat_target("skill", "题目", stage="rollout")
        self.assertFalse(self.root.exists())
        text, usage = api.chat_target("skill", "题目", stage="rollout")
        self.assertEqual(text, original)
        for v in old, usage:
            v.pop("request_elapsed_seconds")
        self.assertEqual(usage, old)
        self.assertEqual(self.create.call_args_list[0], self.create.call_args_list[1])
        row, = self.read("target")
        self.assertEqual((row["method"], row["role"], row["stage"]), ("SkillCome", "target", "rollout"))
        self.assertEqual(row["request"]["messages"], self.create.call_args.kwargs["messages"])
        self.assertEqual(row["response"]["content"], original)
        self.assertEqual(row["response"]["reasoning_content"], "mock\n思考")
        self.assertEqual(row["usage"], self.usage)
        self.assertEqual(api.get_token_summary()["_total"]["total_tokens"], 134)

    def test_quota_recovery_records_once_and_errors_never_resend(self):
        err = RuntimeError("not for the trace")
        err.body = {"ref_code": 400001, "message": "已达到使用限制或余额不足"}
        self.create.side_effect = [err, self.ok, self.ok]
        with patch.object(sensetime_quota._exhausted, "wait", return_value=False):
            api.chat_optimizer("s", "u", stage="contrast_analyst", retries=1)
        row, = self.read("optimizer")
        self.assertEqual(row["stage"], "contrast_analyst")
        with (patch.object(trace_recorder, "_append", side_effect=OSError("secret-diagnostic")),
              self.assertLogs(trace_recorder.__name__, level="WARNING") as logs):
            text, usage = api.chat_with_deployment("other", "s", "u", retries=3)
        self.assertNotIn("secret-diagnostic", str(logs.output))
        self.assertEqual((text, usage["attempts_used"], self.create.call_count), ("43", 1, 3))
        self.assertEqual(api.get_token_summary()["_total"]["calls"], 2)

    def test_concurrent_messages_keep_role_and_append(self):
        def ask(i):
            fn = api.chat_target_messages if i % 2 else api.chat_optimizer_messages
            fn([{"role": "user", "content": str(i) + "\n" + "文" * 5000}], stage="same")

        ask(0)
        with ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(ask, range(1, 101)))
        ids = set()
        for parity, role in enumerate(["optimizer", "target"]):
            rows = self.read(role)
            nums = [int(row["request"]["messages"][0]["content"].splitlines()[0]) for row in rows]
            self.assertEqual(sorted(nums), list(range(parity, 101, 2)))
            self.assertTrue(all(row["role"] == role and row["usage"] == self.usage for row in rows))
            ids.update(row["call_id"] for row in rows)
        self.assertEqual(len(ids), 101)

    def test_responses_summary_is_not_invented_thinking(self):
        self.client.responses.create.return_value = SimpleNamespace(
            status="completed", output_text="answer", usage=None, output=[
                SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text="summary")]),
                SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="answer")]),
            ])
        api.chat_messages_with_deployment("gpt-5.4-pro", [{"role": "user", "content": "question"}])
        row, = self.read("optimizer")
        self.assertEqual(row["request"]["input"], self.client.responses.create.call_args.kwargs["input"])
        self.assertIsNone(row["usage"])
        self.assertIsNone(row["response"]["reasoning_content"])
        self.assertEqual(row["response"]["reasoning_summary"], [{"text": "summary"}])
        self.assertEqual(row["response"]["content"], "answer")
