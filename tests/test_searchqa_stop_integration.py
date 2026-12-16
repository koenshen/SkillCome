"""End-to-end SearchQA trainer checks with local deterministic model stand-ins."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skillopt.config import flatten_config, load_config
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.optimizer.slow_update import extract_slow_update_field


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


class FixtureQA(SearchQAAdapter):
    def __init__(self, split):
        super().__init__(split_dir=str(split), split_mode="split_dir")
        self.buffers = {}
        self.test_skills = {}

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        proposals = re.findall(r"EDIT-(\d+)\b", skill_content)
        latest = int(proposals[-1]) if proposals else 0
        correct = 8 if latest == 0 else 10 if latest == 1 else 0
        rows = []
        for item in env_manager:
            prefix, index = item["id"].split("-")
            hard = int(prefix == "train" or int(index) < correct)
            rows.append(dict(id=item["id"], hard=hard, soft=float(hard), agent_ok=True,
                             question=item["question"], task_description=item["question"],
                             response="<answer>x</answer>", predicted_answer="x"))
            if prefix == "test":
                self.test_skills[path.name] = skill_content
        (path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return list(reversed(rows))

    def reflect(self, results, skill_content, out_dir, **kwargs):
        step = int(next(part.split("_")[1] for part in Path(out_dir).parts
                        if re.fullmatch(r"step_\d+", part)))
        self.buffers[step] = kwargs["step_buffer_context"]
        return [{"source_type": "success", "patch": {"edits": [
            {"op": "append", "content": f"EDIT-{step}"}
        ]}}]


class SearchQAEarlyStopIntegrationTests(unittest.TestCase):
    def run_case(self, root, rho, for_resume=False, **settings):
        train_size = settings.get("train_size", 16)
        split = root / "data"
        if not for_resume:
            for part, size in (("train", train_size), ("val", 12), ("test", 4)):
                path = split / part
                path.mkdir(parents=True)
                (path / "items.json").write_text(json.dumps([
                    {"id": f"{part}-{i}", "question": "What is the value?", "context": "x", "answers": ["x"]}
                    for i in range(size)
                ]))
            (root / "seed.md").write_text("Use the passage.\n")
        adapter = FixtureQA(split)
        cfg = flatten_config(load_config(str(ROOT / "configs/group_method/searchqa.yaml")))
        cfg.update(out_root=str(root / "run"), split_dir=str(split), skill_init=str(root / "seed.md"),
                   train_size=16, batch_size=1, num_epochs=4, rollouts_per_item=2,
                   rollout_budget_per_step=2, min_valid_rollouts=2, max_extra_attempts_per_item=0,
                   slow_update_samples=1, group_dual_memory_enabled=False, group_hypothesis_bank_enabled=False,
                   failure_hypothesis_bank_enabled=False, record_slow_update_variants=False)
        if rho is not None:
            cfg.update(selection_early_stop=True, selection_early_stop_batch=4,
                       train_early_stop=True, train_early_stop_rho=rho)
        cfg.update(settings)
        slow_calls = []
        def slow(*args, **kwargs):
            epoch = Path(kwargs["curr_rollout_dir"]).parent.name
            slow_calls.append(epoch)
            return {"slow_update_content": f"Learned in {epoch}."}

        with (patch("builtins.print"), patch("skillopt.engine.trainer.run_slow_update", side_effect=slow),
              patch("skillopt.engine.trainer.run_meta_skill", return_value={"meta_skill_content": "Practice."}),
              patch("skillopt.engine.trainer.merge_patches", side_effect=lambda skill, failed, passed, **kw: passed[0])):
            ReflACTTrainer(cfg, adapter).train()
        return adapter, slow_calls

    def test_fixed_random_screens_dev_and_preserves_group_and_epoch_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(train_size=40, batch_size=10, rollouts_per_item=8, rollout_budget_per_step=80,
                       selection_early_stop=True, selection_early_stop_batch=4,
                       sampling_mode="fixed_random", fixed_keep_ratio="0.5")
            adapter, calls = self.run_case(root, None, **cfg)
            run = root / "run"
            rows = read(run / "history.json")
            self.assertEqual([r["epoch"] for r in rows], [1, 2, 3, 4])
            for r in rows:
                stats = r["accumulation_batches"][0]["group_stats"]
                self.assertEqual((stats["unique_items"], stats["base_requested_rollouts"]), (5, 40))
            self.assertEqual(rows[0]["action"], "accept_new_best")
            self.assertEqual(rows[1]["selection_early_stop"]["n_observed"], 4)
            self.assertEqual(calls, ["epoch_02", "epoch_03", "epoch_04"])
            self.assertEqual(set(adapter.test_skills), {"test_eval_baseline", "test_eval"})
            summary = read(run / "summary.json")
            self.assertEqual(summary["training_sampling"], dict(
                mode="fixed_random", fixed_keep_ratio=0.5, scheduled=40, selected=20, skipped=20, missing=0))
            self.assertTrue(summary["phase_token_usage_complete"])
            for key, value in (("seed", 43), ("fixed_keep_ratio", 0.75), ("sampling_mode", "all")):
                with self.assertRaisesRegex(ValueError, key):
                    self.run_case(root, None, for_resume=True, **{**cfg, key: value})

    def test_cumulative_quarter_preserves_updates_and_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(train_size=40, batch_size=10, rollouts_per_item=8, rollout_budget_per_step=80,
                       selection_early_stop=True, selection_early_stop_batch=4,
                       sampling_mode="fixed_random", fixed_keep_ratio="0.25", fixed_budget="cumulative")
            adapter, calls = self.run_case(root, None, **cfg)
            rows = read(root / "run/history.json")
            self.assertEqual([r["accumulation_batches"][0]["group_stats"]["base_requested_rollouts"]
                              for r in rows], [16, 24, 16, 24])
            self.assertEqual(rows[1]["selection_early_stop"]["n_observed"], 4)
            self.assertEqual(calls, ["epoch_02", "epoch_03", "epoch_04"])
            self.assertEqual(set(adapter.test_skills), {"test_eval_baseline", "test_eval"})
            summary = read(root / "run/summary.json")["training_sampling"]
            self.assertEqual((summary["selected"], summary["scheduled"], summary["fixed_budget"]),
                             (10, 40, "cumulative"))
            del cfg["fixed_budget"]
            with self.assertRaisesRegex(ValueError, "fixed_budget"):
                self.run_case(root, None, for_resume=True, **cfg)

    def test_full_baseline_runs_all_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            _, calls = self.run_case(path, None)
            self.assertEqual(len(read(path / "run/history.json")), 16)
            self.assertEqual(calls, ["epoch_02", "epoch_03", "epoch_04"])

    def test_partial_feedback_final_slow_update_and_resume(self):
        for rho, stop in ((0.5, 10), (0.75, 12)):
            with self.subTest(rho=rho), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                adapter, calls = self.run_case(root, rho)
                run = root / "run"
                history = read(run / "history.json")
                self.assertEqual(len(history), stop)
                self.assertEqual(history[0]["action"], "accept_new_best")
                self.assertEqual(history[1]["action"], "reject")
                partial = history[1]["selection_early_stop"]
                self.assertFalse(partial["complete"])
                self.assertEqual((partial["n_observed"], partial["upper_count"]), (4, 8))
                self.assertIsNone(partial["hard"])
                feedback = read(run / "steps/step_0002/trajectory_digest.json")["score_after"]
                self.assertEqual(feedback, "<= 8/12 (upper bound, 4 dev items answered)")
                self.assertIn(f"→ {feedback}", adapter.buffers[3])
                self.assertIn('1. [append] "EDIT-2"', adapter.buffers[3])
                self.assertEqual(calls, ["epoch_02", "epoch_03"])
                best = (run / "best_skill.md").read_text()
                self.assertEqual(extract_slow_update_field(best), "Learned in epoch_03.")
                self.assertEqual(adapter.test_skills["test_eval"], best)

                final_file = run / "early_stop_finalization.json"
                marker = read(final_file)
                self.assertEqual((marker["step"], marker["at_epoch_boundary"]), (stop, stop == 12))
                self.assertNotEqual(marker["before_hashes"]["best"], marker["after_hashes"]["best"])

                resumed, calls = self.run_case(root, rho, for_resume=True)
                self.assertEqual(len(read(run / "history.json")), stop)
                self.assertEqual(calls, [])
                self.assertEqual(resumed.buffers, {})
                self.assertEqual((run / "best_skill.md").read_text(), best)
                self.assertEqual(read(final_file), marker)
