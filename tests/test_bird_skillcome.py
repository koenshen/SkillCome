"""Run SkillCome's native grouped and dev paths with deterministic SQL responses."""
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
import unittest
from unittest.mock import patch

from skillopt.envs.bird import rollout
from skillopt.envs.bird.adapter import BirdAdapter
from skillopt.envs.bird.evaluator import evaluate
from skillopt.evaluation.candidate_screen import DevHistory, screen_candidate
from skillopt.gradient.reflect import fmt_minibatch_trajectories
from skillopt.group_relative.rollout import classify_rollout_validity, run_grouped_rollout
from skillopt.optimizer.slow_update import build_comparison_pairs, format_comparison_text


class BirdSkillComeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "climate" / "climate.sqlite"
        self.db.parent.mkdir()
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE temps(city TEXT, degrees INTEGER)")
            db.executemany("INSERT INTO temps VALUES (?, ?)", [("A", 24), ("A", 24), ("B", 16)])
        self.gold = "SELECT city FROM temps WHERE degrees > 20"
        self.correct = "SELECT DISTINCT city FROM temps WHERE degrees > 20"
        self.wrong = "SELECT city FROM temps WHERE degrees < 20"
        self.item = {"id": "42", "db_id": "climate", "difficulty": "simple", "SQL": self.gold,
                     "question": "Which cities were warmer than 20?",
                     "prompt": "Schema: temps(city, degrees). Which cities were warmer than 20?"}
        self.adapter = BirdAdapter(db_root=str(self.root), workers=1, analyst_workers=1,
                                   max_completion_tokens=131072)

    def test_eight_sql_attempts_feed_both_reflection_and_slow_update(self):
        path = self.root / "group"
        usage = {"total_tokens": 34, "prompt_tokens": 25, "completion_tokens": 9,
                 "finish_reason": "stop"}
        answers = [(query, usage) for query in [self.correct, self.wrong] * 4]
        kwargs = dict(adapter=self.adapter, env_manager=[self.item], skill_content="Write SQL.",
                      out_dir=str(path), rollouts_per_item=8, min_valid_rollouts=6)
        with patch.object(rollout, "chat_target", side_effect=answers) as chat:
            grouped = run_grouped_rollout(**kwargs)
            self.assertEqual(chat.call_count, 8)
            for call in chat.call_args_list:
                self.assertEqual(call.kwargs["user"], self.item["prompt"])
                self.assertEqual(call.kwargs["max_completion_tokens"], 131072)
                self.assertNotIn(self.gold, call.kwargs["user"])
            replay = run_grouped_rollout(**kwargs)
            self.assertEqual(chat.call_count, 8)
            self.assertEqual(replay.groups, grouped.groups)
        group, = grouped.groups
        self.assertEqual((group["success_count"], group["failure_count"], group["group_type"]),
                         (4, 4, "mixed"))
        self.assertEqual(group["rollout_ids"], [f"42::r{i:02d}" for i in range(8)])
        paths = {Path(row["trajectory_dir"]) for row in grouped.valid_results}
        self.assertEqual(len(paths), 8)
        for directory in paths:
            self.assertTrue((directory / "conversation.json").is_file())
        formatted = fmt_minibatch_trajectories(grouped.valid_results, str(path))
        self.assertIn("42::r07", formatted)
        self.assertIn("Gold SQL:", formatted)
        self.assertIn("Predicted rows:", formatted)
        with patch("skillopt.gradient.reflect.chat_optimizer",
                   return_value=('{"patch":{"edits":[]}}', {})) as analyst:
            self.adapter.reflect(grouped.valid_results, "Write SQL.", str(path))
            self.assertEqual(analyst.call_count, 2)
            for call in analyst.call_args_list:
                self.assertIn("BIRD", call.kwargs["system"])
                self.assertIn("Gold SQL:", call.kwargs["user"])
        before, after = grouped.valid_results[:2]
        pairs = build_comparison_pairs([before], [after], [self.item],
                                       before["repeat_dir"], after["repeat_dir"])
        self.assertEqual(pairs[0]["category"], "regressed")
        comparison = format_comparison_text(pairs)
        self.assertIn(self.correct, comparison)
        self.assertIn(self.wrong, comparison)

    def test_group_retries_a_wave_with_only_transport_failures(self):
        with patch.object(rollout, "chat_target", side_effect=[
            TimeoutError("gateway timeout"), (self.correct, {}),
        ]) as chat:
            result = run_grouped_rollout(
                adapter=self.adapter, env_manager=[self.item], skill_content="Write SQL.",
                out_dir=str(self.root / "recovery"), rollouts_per_item=1,
                min_valid_rollouts=1, max_extra_attempts_per_item=1,
            )
        self.assertEqual(chat.call_count, 2)
        self.assertEqual([r["rollout_id"] for r in result.all_results], ["42::r00", "42::retry00"])
        self.assertFalse(result.all_results[0]["valid_for_learning"])
        self.assertEqual([r["hard"] for r in result.valid_results], [1])

    def test_single_pass_dev_screen_and_binary_execution_scores(self):
        rows = [{**self.item, "id": str(i)} for i in range(8)]
        history = DevHistory()
        for skill, query, complete in [("bad", self.wrong, False),
                                      ("good", self.correct, True)]:
            with patch.object(rollout, "chat_target", return_value=(query, {})) as chat:
                result = screen_candidate(adapter=self.adapter, skill_content=skill,
                                          items=rows, current_score=0.75,
                                          history=history, out_dir=self.root / skill, batch_size=4)
            self.assertEqual(result.complete, complete)
            self.assertEqual(chat.call_count, 8 if complete else 4)
            self.assertEqual(result.hard, 1.0 if complete else None)

    def test_invalid_verifier_and_incorrect_model_query_are_distinguished(self):
        for sql, gold, infra in [("SELECT no_such_column FROM temps", self.gold, False),
                                 (self.correct, "SELECT wrong_column FROM temps", True)]:
            with patch.object(rollout, "chat_target", return_value=(sql, {})):
                row = self.adapter.rollout([{**self.item, "SQL": gold}], "skill",
                                           str(self.root / str(infra)))[0]
            self.assertEqual(row["hard"], 0)
            self.assertEqual(row["verifier_error"], infra)
            self.assertEqual(classify_rollout_validity(row)[0], not infra)
        self.assertTrue(evaluate("SELECT city FROM temps WHERE degrees < 0",
                                 "SELECT city FROM temps WHERE 0", str(self.db))["res"])
        # A timed-out SQL prediction is a model error distinct from a gateway timeout.
        timed_out = {"agent_ok": True, "hard": 0, "exec_status": "timeout",
                     "fail_reason": "EX=0: timeout (predicted SQL)", "verifier_error": False}
        self.assertTrue(classify_rollout_validity(timed_out)[0])


if __name__ == "__main__":
    unittest.main()
