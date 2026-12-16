"""Offline checks for SenseTime retry isolation, token accounting and rollout timeouts."""
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from skillopt.envs.bird import rollout as bird
from skillopt.envs.searchqa import rollout as qa
from skillopt.model import azure_openai as api, sensetime_quota as quota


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
