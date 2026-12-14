"""Check fixed pre-rollout sampling against unmodified full assignments."""
import math
import tempfile
import unittest
from pathlib import Path

from skillopt.config import flatten_config, load_config
from skillopt.group_relative.sampler import CoverageThenMixedSampler

ROOT = Path(__file__).resolve().parents[1]


class FixedRandomSamplingTests(unittest.TestCase):
    def test_all_schedules_and_bird_padding(self):
        for bench, size, steps in (("searchqa", 400, 40), ("triviaqa", 1600, 160),
                                   ("hotpotqa", 1600, 160), ("bird", 834, 84)):
            with self.subTest(bench=bench), tempfile.TemporaryDirectory() as tmp:
                cfg = flatten_config(load_config(str(ROOT / f"configs/group_method/{bench}.yaml")))
                # train_fixed.sh overrides the smaller upstream SearchQA split.
                if bench == "searchqa":
                    cfg["train_size"] = 400
                self.assertEqual((cfg["train_size"], cfg["batch_size"], cfg["rollouts_per_item"]), (size, 10, 8))
                self.assertEqual((cfg["num_epochs"], math.ceil(size / cfg["batch_size"])), (4, steps))
                args = dict(items=[{"id": str(i)} for i in range(size)], batch_size=10, seed=cfg["seed"])
                full = CoverageThenMixedSampler(**args, state_path=str(Path(tmp) / "full.json"))
                fixed = CoverageThenMixedSampler(**args, state_path=str(Path(tmp) / "fixed.json"), fixed_keep_ratio=0.5)
                selected_new = []
                for step in range(1, steps + 1):
                    key = f"step_{step:04d}:batch_00"
                    _, original = full.select(key)
                    items, actual = fixed.select(key)
                    self.assertEqual(actual["scheduled_ids"], original["item_ids"])
                    self.assertEqual([i["id"] for i in items], actual["item_ids"])
                    self.assertEqual(len(items), 5)
                    self.assertCountEqual(actual["item_ids"] + actual["skipped_ids"], original["item_ids"])
                    if bench == "bird" and step == 84:
                        self.assertEqual(actual["item_ids"], original["coverage_item_ids"][:2] + original["fill_item_ids"][:3])
                    else:
                        self.assertEqual(actual["item_ids"], original["item_ids"][:5])
                    selected_new.extend(actual["coverage_item_ids"])
                self.assertEqual(len(selected_new), size // 2)
                self.assertEqual(len(set(selected_new)), len(selected_new))
                self.assertTrue(fixed.coverage_complete)

    def test_fixed_ratio_and_legacy_state_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = dict(items=[{"id": "a"}], batch_size=1, seed=42, state_path=str(Path(tmp) / "state.json"))
            full = CoverageThenMixedSampler(**args)
            self.assertNotIn("fixed_keep_ratio", full.state)
            for ratio in (0, -1, 1.01, float("nan"), 0.5):
                with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "fixed_keep_ratio"):
                    CoverageThenMixedSampler(**args, fixed_keep_ratio=ratio)

    def test_resume_keeps_selected_ids_and_excludes_skips_from_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = dict(items=[{"id": str(i)} for i in range(20)], batch_size=10,
                        seed=42, state_path=str(Path(tmp) / "state.json"))
            sampler = CoverageThenMixedSampler(**args, fixed_keep_ratio=0.25)
            items, plan = sampler.select("first")
            self.assertEqual(len(items), 3)
            resumed = CoverageThenMixedSampler(**args, fixed_keep_ratio=0.25)
            self.assertEqual(resumed.select("first"), (items, plan))
            resumed.record_groups("first", [{"group_id": row["id"]} for row in items[:-1]])
            self.assertEqual(resumed.state["assignments"]["first"]["missing_item_ids"], [items[-1]["id"]])
            next_batch = resumed.select("next")
            again = CoverageThenMixedSampler(**args, fixed_keep_ratio=0.25)
            self.assertEqual(again.select("next"), next_batch)
            self.assertEqual(again.state["completed_assignments"], ["first"])
            self.assertFalse(set(plan["scheduled_ids"]) & set(next_batch[1]["scheduled_ids"]))
            with self.assertRaisesRegex(ValueError, "outside"):
                again.record_groups("next", [{"group_id": next_batch[1]["skipped_ids"][0]}])
            for ratio in (None, 0.5):
                with self.assertRaisesRegex(ValueError, "fixed_keep_ratio"):
                    CoverageThenMixedSampler(**args, fixed_keep_ratio=ratio)
