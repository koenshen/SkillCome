"""Offline checks for SenseTime and SCNet retry isolation, token accounting and rollout timeouts."""
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from httpx import Headers

from skillopt.envs.bird import rollout as bird
from skillopt.envs.searchqa import rollout as qa
from skillopt.group_relative.edit_safety import normalize_protected_edits
from skillopt.model import azure_openai as api, sensetime_quota as quota

SCNET_LIMIT = "Request Rate Reaches Maximum Limit"


def error(code=400001, status=403, message="已达到使用限制或余额不足"):
    exc = RuntimeError(message)
    exc.status_code = status
    exc.body = {"error": {"message": message}, "ref_code": code}
    return exc


class QuotaTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(base_url="https://token.sensetime.com/api/v1")
        self.create = self.client.chat.completions.create
        self.ok = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                                  usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2, total_tokens=9))
        self.clock = 0
        self.event = threading.Event()
        self.wait = Mock(side_effect=self.advance)
        self.event.wait = self.wait
        self.log = Mock()
        for obj in (patch.object(quota, "_exhausted", self.event),
                    patch.object(quota, "time", monotonic=lambda: self.clock),
                    patch.object(api, "tracker", api.TokenTracker()),
                    patch.object(api, "get_target_client", return_value=self.client),
                    patch.object(api, "get_optimizer_client", return_value=self.client),
                    patch.object(api, "TARGET_DEPLOYMENT", "deepseek-v4.1-flash-1017"),
                    patch.object(api, "OPTIMIZER_DEPLOYMENT", "another-model"),
                    patch("builtins.print", self.log)):
            obj.start()
            self.addCleanup(obj.stop)

    def advance(self, seconds):
        self.clock += seconds
        return False

    def test_scnet_edit_repair_recovers_beyond_three_attempts(self):
        self.client.base_url = "https://api.scnet.cn/api/llm/v1"
        nested = error(status=429, message="Too many requests")
        nested.body = {"error": {"message": SCNET_LIMIT}}
        raw = error(status=429, message="Too many requests")
        raw.body = SCNET_LIMIT
        plain = error(status=429, message=f"Error code: 429 - {SCNET_LIMIT} (request_id: example)")
        plain.body = None
        self.ok.choices[0].message.content = '{"edits":[{"op":"add"}]}'
        self.create.side_effect = [nested, raw, plain, plain, plain, self.ok]
        with (patch.object(api.time, "sleep") as sleep,
              patch("skillopt.model.get_optimizer_backend", return_value="openai_chat")):
            repaired, details = normalize_protected_edits(
                "skill", {"edits": [{"target": "protected"}]},
                [{"index": 1, "status": "skipped_protected_slow_update_region"}],
            )
        self.assertEqual(details["repaired_edit_count"], 1)
        self.assertTrue(repaired["edits"][0]["relocated_from_protected_region"])
        self.assertEqual(self.create.call_args_list, [self.create.call_args] * 6)
        delays = [c.args[0] for c in self.wait.call_args_list]
        self.assertEqual(len(delays), 5)
        self.assertTrue(15 <= delays[0] <= 30)
        self.assertTrue(all(0 < delay <= 180 for delay in delays))
        self.assertGreater(delays[-1], delays[0])
        sleep.assert_not_called()
        self.assertEqual(api.tracker.summary()["_total"]["calls"], 1)
        self.assertEqual(api.tracker.summary()["normalize_protected_edits"]["total_tokens"], 9)

    def test_scnet_retry_after_only_pauses_blocked_rollout(self):
        self.client.base_url = "https://api.scnet.cn/api/llm/v1"
        exc = error(status=429, message=SCNET_LIMIT)
        exc.response = SimpleNamespace(headers=Headers({"Retry-After": "300"}))
        self.create.side_effect = [exc, self.ok]
        timer, other = quota.RolloutTimer(180), quota.RolloutTimer(180)
        with patch.object(api.time, "sleep") as sleep:
            text, usage = timer.run(api.chat_target, "system", "q", retries=1)
        self.assertEqual((text, usage["attempts_used"], usage["total_tokens"]), ("ok", 1, 9))
        self.assertGreaterEqual(self.clock, 300)
        self.assertTrue(other.expired(self.clock))
        self.assertFalse(timer.expired(self.clock + 179))
        self.assertTrue(timer.expired(self.clock + 180))
        sleep.assert_not_called()

    def test_scnet_retry_after_http_date_and_invalid_values(self):
        now = datetime(2026, 12, 30, 1, 0, tzinfo=timezone.utc)
        exc = error(status=429, message=SCNET_LIMIT)
        for raw, expected in (("Wed, 30 Dec 2026 01:05:00 GMT", 300), ("bad", 0), ("-1", 0), ("inf", 0)):
            exc.response = SimpleNamespace(headers=Headers({"retry-after": raw}))
            self.assertEqual(quota._retry_after(exc, now), expected)

    def test_scnet_retry_after_cannot_extend_deadline(self):
        self.client.base_url = "https://api.scnet.cn/api/llm/v1"
        exc = error(status=429, message=SCNET_LIMIT)
        exc.response = SimpleNamespace(headers=Headers({"retry-after": "86400"}))
        self.create.side_effect = [exc, self.ok]
        with self.assertRaises(quota.SenseTimeQuotaExhausted):
            api.chat_optimizer_messages([{"role": "user", "content": "q"}], retries=1)
        self.wait.assert_called_once_with(21600)
        self.assertEqual(self.create.call_count, 1)

    def test_scnet_rate_limit_requires_exact_host_status_and_message(self):
        for host, status, message in (
            ("api.scnet.cn.example", 429, SCNET_LIMIT),
            ("token.sensetime.com", 429, SCNET_LIMIT),
            ("apicz.boyuerichdata.com", 429, SCNET_LIMIT),
            ("api.scnet.cn", 401, SCNET_LIMIT),
            ("api.scnet.cn", 403, SCNET_LIMIT),
            ("api.scnet.cn", 429, "Token Plan quota has been exceeded"),
        ):
            self.client.base_url = f"https://{host}/api/llm/v1"
            self.create.side_effect = [error(status=status, message=message), self.ok]
            with self.subTest(host=host, status=status, message=message), patch.object(api.time, "sleep") as sleep:
                _, usage = api.chat_target("system", "q", retries=2)
                self.assertEqual(usage["attempts_used"], 2)
                sleep.assert_called_once_with(1)
        self.wait.assert_not_called()

    def test_scnet_deadline_does_not_score_blocked_bird_item(self):
        self.client.base_url = "https://api.scnet.cn/api/llm/v1"
        self.create.side_effect = error(status=429, message=SCNET_LIMIT)
        item = dict(id="1", prompt="q", SQL="SELECT 1")
        with tempfile.TemporaryDirectory() as tmp, patch.object(api.time, "sleep") as sleep:
            with self.assertRaises(quota.SenseTimeQuotaExhausted):
                bird.run_batch([item], tmp, "skill", workers=1, db_root=tmp)
            self.assertEqual((Path(tmp) / "results.jsonl").read_text(), "")
            self.assertAlmostEqual(self.clock, 6 * 3600)
            self.assertEqual(api.tracker.summary()["_total"]["calls"], 0)
            sleep.assert_not_called()

    def test_recovery_no_ordinary_retries_or_double_charging(self):
        outer = error()
        outer.body = outer.body["error"]
        outer.response = Mock()
        outer.response.json.return_value = {"ref_code": "400001"}
        for fn, args in [(api.chat_target, ("system", "question")),
                         (api.chat_optimizer_messages, ([{"role": "user", "content": "q"}],))]:
            self.create.side_effect = [error(), outer, self.ok]
            with patch.object(api.tracker, "record") as record, patch.object(api.time, "sleep") as sleep:
                text, usage = fn(*args, retries=1)
                self.assertEqual((text, usage["total_tokens"]), ("ok", 9))
                self.assertEqual(usage.get("retry_errors", []), [])
                self.assertEqual(usage.get("attempts_used", 1), 1)
                record.assert_called_once()
                sleep.assert_not_called()
            self.assertEqual(self.create.call_args_list[-3:], [self.create.call_args] * 3)
        self.assertEqual(self.wait.call_args_list, [call(180)] * 4)
        logs = " ".join(c.args[0] for c in self.log.call_args_list)
        for field in ("Retry round: 1/120", "Waiting start:", "Next retry:", "Deadline:", "RECOVERED"):
            self.assertIn(field, logs)

    def test_unrelated_errors_keep_ordinary_backoff(self):
        for exc in (error(status=429), error(code=400002), error(message="other"), TimeoutError()):
            self.create.side_effect = [exc, self.ok]
            with patch.object(api.time, "sleep") as sleep:
                _, usage = api.chat_target("system", "q", retries=2)
                self.assertEqual(usage["attempts_used"], 2)
                sleep.assert_called_once_with(1)
        self.client.base_url = "https://token.sensetime.com.example/api/v1"
        self.create.side_effect = [error(), self.ok]
        with patch.object(api.time, "sleep") as sleep:
            api.chat_target("system", "q", retries=2)
            sleep.assert_called_once_with(1)
        self.wait.assert_not_called()

    def test_deadline_survives_intervening_ordinary_retry(self):
        self.create.side_effect = [error(), TimeoutError(), error(), self.ok]
        with patch.object(api.time, "sleep", side_effect=lambda _: self.advance(21600 - 181)):
            text, usage = api.chat_optimizer("system", "q", retries=2)
        self.assertEqual((text, usage["attempts_used"]), ("ok", 2))
        self.assertEqual(self.wait.call_args_list, [call(180), call(1)])
        self.assertEqual(self.clock, 21600)

    def test_only_blocked_worker_pauses_and_late_retry_is_rejected(self):
        timer = quota.RolloutTimer(180)
        other = quota.RolloutTimer(180)
        def pause(seconds):
            self.advance(seconds)
            self.assertFalse(timer.expired(self.clock))
            self.assertTrue(other.expired(self.clock))
            return False
        self.wait.side_effect = pause
        self.create.side_effect = [error(), self.ok]
        timer.run(api.chat_target, "system", "q", retries=1)
        self.assertFalse(timer.expired(359))
        self.assertTrue(timer.expired(360))
        with self.assertRaises(TimeoutError):
            timer.run(quota.QuotaRetry(self.client, "rollout").call, Mock(side_effect=error()))
        self.wait.assert_called_once()

    def test_exhaustion_terminates_without_scoring_qa_or_sql(self):
        item = dict(id="1", question="q", answers=["a"], prompt="q", SQL="SELECT 1")
        for env in (qa, bird):
            with self.subTest(env=env), tempfile.TemporaryDirectory() as tmp:
                self.event.clear()
                self.wait.reset_mock()
                self.create.reset_mock()
                self.create.side_effect = error()
                self.clock = 0
                kwargs = {"db_root": tmp} if env is bird else {}
                with self.assertRaises(quota.SenseTimeQuotaExhausted) as caught:
                    env.run_batch([item], tmp, "skill", workers=1, **kwargs)
                self.assertEqual(caught.exception.code, 1)
                self.assertEqual(self.clock, 21600)
                self.assertEqual((self.wait.call_count, self.create.call_count), (120, 121))
                self.assertEqual((Path(tmp) / "results.jsonl").read_text(), "")
                with self.assertRaises(quota.SenseTimeQuotaExhausted):
                    api.chat_optimizer("system", "q")
                self.assertEqual(self.create.call_count, 121)
