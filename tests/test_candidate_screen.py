import json
from pathlib import Path
import tempfile
import unittest

from skillopt.evaluation.candidate_screen import DevHistory, hard_scores, screen_candidate
from skillopt.utils import compute_score


def row(key, hard):
    return {"id": key, "hard": hard, "soft": 1.0 if hard else 0.2, "agent_ok": True}


class FixedRollout:
    """Write the same per-batch JSONL as the native adapter; schedule only missing IDs."""

    def __init__(self, rows):
        self.rows = {r["id"]: r for r in rows}
        self.calls = []

    def rollout(self, items, skill_content, out_dir):
        path = Path(out_dir) / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
        done = {r["id"] for r in existing}
        pending = [item["id"] for item in reversed(items) if item["id"] not in done]
        self.calls.extend(pending)
        added = [self.rows[key] for key in pending]
        with path.open("a") as stream:
            for answer in added:
                stream.write(json.dumps(answer) + "\n")
        return existing + added


class CandidateScreenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.items = [{"id": str(i)} for i in [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3]]
        self.history = DevHistory()
        self.baseline = [row(item["id"], int(int(item["id"]) >= 4)) for item in self.items]
        self.history.observe(self.baseline)
        self.adapter = FixedRollout(self.baseline)

    def screen(self, **changes):
        options = dict(adapter=self.adapter, items=self.items, skill_content="new", current_score=8/12,
                       history=self.history, out_dir=self.root, batch_size=4)
        return screen_candidate(**{**options, **changes})

    def test_tie_rejects_and_records_only_hardest_observed_items(self):
        result = self.screen()
        self.assertEqual([r["id"] for r in result.rows], ["0", "1", "2", "3"])
        self.assertEqual((result.correct_count, result.upper_count, result.cutoff_count), (0, 8, 8))
        self.assertTrue(result.stopped)
        self.assertIsNone(result.hard)
        self.assertIsNone(result.soft)
        self.assertEqual(result.upper_bound, 8/12)
        self.assertEqual(self.history.counts["0"], (0, 1))  # caller controls when evidence is committed
        self.history.observe(result.rows)
        self.assertEqual(self.history.counts["0"], (0, 2))
        self.assertEqual(self.history.counts["4"], (1, 1))
        self.assertEqual(len((self.root / "results.jsonl").read_text().splitlines()), 4)
        self.assertEqual(json.loads((self.root / "screen.json").read_text())["batches"][0]["upper_count"], 8)

    def test_full_score_matches_native_and_preserves_missing_vs_failed(self):
        rows = [row(item["id"], int(item["id"] != "0")) for item in self.items]
        rows[-4].update(agent_ok=False, soft=0)
        result = self.screen(adapter=FixedRollout(rows), batch_size=5)
        self.assertTrue(result.complete)
        self.assertEqual(result.n_observed, 12)
        self.assertEqual((result.hard, result.soft), compute_score(rows))
        self.assertEqual(hard_scores(result.rows)["0"], 0)

    def test_retry_reuses_completed_batch_and_recovers_torn_row(self):
        class Interrupted(FixedRollout):
            def rollout(self, items, skill_content, out_dir):
                if out_dir.endswith("0002"):
                    super().rollout(items[:2], skill_content, out_dir)
                    with (Path(out_dir) / "results.jsonl").open("ab") as f:
                        f.write(b'{"id":')
                    raise OSError("interrupted")
                return super().rollout(items, skill_content, out_dir)
        all_correct = [row(item["id"], 1) for item in self.items]
        first, restored = Interrupted(all_correct), FixedRollout(all_correct)
        with self.assertRaises(OSError):
            self.screen(adapter=first)
        out = self.screen(adapter=restored)
        self.assertTrue(out.complete)
        self.assertCountEqual(first.calls + restored.calls, [item["id"] for item in self.items])
        done_count = len(restored.calls)
        replay = self.screen(adapter=restored)
        self.assertEqual(out.to_record(), replay.to_record())
        self.assertEqual(len(restored.calls), done_count)

    def test_invalid_or_changed_inputs_rejected(self):
        self.screen()
        with self.assertRaisesRegex(ValueError, "different inputs"):
            self.screen(skill_content="changed")
        with self.assertRaisesRegex(ValueError, "unique IDs"):
            self.screen(items=self.items + self.items[:1])
        with self.assertRaisesRegex(ValueError, "Dev panel"):
            self.screen(items=self.items[:-1])
        with self.assertRaisesRegex(ValueError, "hard EM"):
            self.screen(current_score=0.501)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.screen(batch_size=0)

    def test_missing_answers_cannot_certify_rejection(self):
        class Missing:
            def rollout(self, items, skill_content, out_dir):
                return [row(x["id"], 0) for x in items[:-1]]
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.screen(adapter=Missing())
        self.assertFalse((self.root / "screen.json").exists())
