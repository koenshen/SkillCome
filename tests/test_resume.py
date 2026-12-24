"""Offline end-to-end checks for the opt-in SkillCome rollback path."""

import json
import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from skillopt.config import flatten_config, load_config
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


class OfflineQA(SearchQAAdapter):
    """Deterministic mixed groups, a skipped update, and real memory integration."""

    def __init__(self, split, run):
        super().__init__(split_dir=str(split), split_mode="split_dir")
        self.run = run
        self.calls = 0
        self.lock = threading.Lock()
        self.inputs = {}
        self.test_skills = {}

    def usage(self):
        stats = dict(calls=self.calls, prompt_tokens=self.calls * 2,
                     completion_tokens=self.calls, total_tokens=self.calls * 3)
        return {"rollout": stats, "_total": stats.copy()}

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        if path.name.startswith("test_eval"):
            self.test_skills[path.name] = skill_content
        (self.run / "traces").mkdir(exist_ok=True)
        rows = []
        for item in env_manager:
            with self.lock:
                self.calls += 1
                call_id = str(self.calls)
            correct = path.name == "repeat_01" or "edit 1" in skill_content
            if path.name == "repeat_00":
                correct = False
            rows.append(dict(id=item["id"], question=item["question"], hard=int(correct),
                             soft=float(correct), agent_ok=True, response="x", predicted_answer="x"))
            receipt = dict(timestamp=datetime.now(timezone.utc).isoformat(), stage="rollout",
                           call_id=call_id, usage=dict(prompt_tokens=2, completion_tokens=1))
            with (self.run / "traces/target.jsonl").open("a") as f:
                f.write(json.dumps(receipt) + "\n")
        (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return rows

    def reflect(self, results, skill_content, out_dir, **kw):
        step = int(Path(out_dir).name.split("_")[1])
        self.inputs[step] = (skill_content, [r["rollout_id"] for r in results],
                             kw["step_buffer_context"], kw["meta_skill_context"],
                             kw["failure_hypothesis_bank_context"])
        if step == 2:
            return []
        patch_dir = Path(kw["patches_dir"])
        patch_dir.mkdir(parents=True, exist_ok=True)
        result = dict(source_type="failure", group_ids=[r["group_id"] for r in results],
                      failure_hypothesis={"mechanism": f"failure {step}"},
                      patch={"edits": [{"op": "append", "content": f"edit {step}"}]})
        (patch_dir / "minibatch_fail_000.json").write_text(json.dumps(result))
        return [result]


class ResumeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.split = self.root / "split"
        for part, n in (("train", 32), ("val", 8), ("test", 3)):
            path = self.split / part
            path.mkdir(parents=True)
            (path / "items.json").write_text(json.dumps([
                dict(id=f"{part}-{i}", question="q", context="c", answers=["a"]) for i in range(n)
            ]))
        (self.root / "seed.md").write_text("initial skill")
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("SKILLCOME_PARALLEL_ROLLOUT", "SKILLCOME_RESUME_FROM", "SKILLCOME_RESUME_STEP", "LLM_TRACE_DIR"):
            os.environ.pop(k, None)

    def train(self, name, src=None, first=None, **options):
        dest = self.root / name
        cfg = flatten_config(load_config(str(ROOT / "configs/group_method/searchqa.yaml")))
        cfg.update(out_root=str(dest), split_dir=str(self.split), skill_init=str(self.root / "seed.md"),
                   train_size=32, batch_size=4, num_epochs=2, rollouts_per_item=2,
                   rollout_budget_per_step=8, min_valid_rollouts=2, max_extra_attempts_per_item=0,
                   slow_update_samples=1)
        cfg.update(options)
        if src:
            os.environ.update(SKILLCOME_RESUME_FROM=str(self.root / src), SKILLCOME_RESUME_STEP=str(first))
        os.environ["LLM_TRACE_DIR"] = str(dest / "traces")
        dest.mkdir(exist_ok=True)
        qa = OfflineQA(self.split, dest)
        contexts = {}

        def contrast(**kw):
            contexts.setdefault(max(qa.inputs), []).append(kw["hypothesis_bank_context"])
            if max(qa.inputs) == 2:
                return None
            return dict(hypothesis={"mechanism": "contrast " + kw["items"][0]["id"]},
                        patch={"edits": []}, source_type="contrast")

        with (patch("builtins.print"),
              patch("skillopt.engine.trainer.get_token_summary", side_effect=qa.usage),
              patch("skillopt.group_relative.reflect._run_one_group", side_effect=contrast),
              patch("skillopt.engine.trainer.merge_patches", side_effect=lambda s, f, p, **kw: f[0]),
              patch("skillopt.engine.trainer.run_slow_update", return_value={"slow_update_content": "guide"}),
              patch("skillopt.engine.trainer.run_meta_skill", return_value={"meta_skill_content": "meta"})):
            summary = ReflACTTrainer(cfg, qa).train()
        return dest, qa, summary, contexts

    def test_default_never_imports_rollback(self):
        with patch.dict(sys.modules, {"skillopt.engine.resume": None}):
            run, _, result, _ = self.train("ordinary")
        self.assertFalse((run / "resume.json").exists())
        self.assertFalse((run / "resume_usage").exists())
        self.assertNotIn("resume", result)
        self.assertEqual(result["total_steps"], 8)

    def test_replay(self):
        self.check_replay(parallel=False)

    def test_serial_to_parallel_and_back(self):
        self.check_replay(parallel=True)

    def check_replay(self, parallel):
        for arm, opts in (("full", {}), ("half", dict(sampling_mode="fixed_random",
                          fixed_keep_ratio=0.5, selection_early_stop=True)),
                          ("quarter", dict(sampling_mode="fixed_random", fixed_keep_ratio=0.25,
                                           fixed_budget="cumulative", selection_early_stop=True))):
            with self.subTest(arm=arm), patch.dict(os.environ):
                if parallel:
                    opts.update(rollouts_per_item=8, rollout_budget_per_step=32, min_valid_rollouts=6)
                old, control, expected, before = self.train(arm, **opts)
                # Simulate failure after uncommitted work has already modified both banks.
                # Separate the retained receipts from the suffix independently of test speed.
                trace = old / "traces/target.jsonl"
                saved = read(old / "history.json")
                cut = (old / "steps/step_0003/step_record.json").stat().st_mtime
                calls = 8 + sum(z["tokens"].get("rollout", {}).get("calls", 0) for z in saved[:3])
                calls += saved[1]["rollout_n"]  # skip_no_patches has no step counters
                receipts = list(map(json.loads, trace.read_text().splitlines()))
                for j, rec in enumerate(receipts):
                    rec["timestamp"] = datetime.fromtimestamp(cut + (-1 if j < calls else 1),
                                                               timezone.utc).isoformat()
                trace.write_text("".join(json.dumps(a) + "\n" for a in receipts))
                initial = {f: f.stat().st_mtime_ns for f in old.rglob("*")}
                flag = "1" if parallel else "0"
                with patch.dict(os.environ, SKILLCOME_PARALLEL_ROLLOUT=flag):
                    mid, resumed, got, after = self.train(arm + "-resume", arm, 4, **opts)
                self.assertFalse(hasattr(resumed, "_rollout_executor"))
                self.assertEqual(after, {s: ctx for s, ctx in before.items() if s >= 4})
                self.assertTrue(any(after.values()))
                self.assertEqual(resumed.inputs, {s: v for s, v in control.inputs.items() if s >= 4})
                self.assertEqual(got["resume"]["scheduler_steps"], 2)
                self.assertEqual(got["resume"]["retained_train_dev"]["calls"], calls)
                self.assertEqual(got["token_summary"], expected["token_summary"])
                self.assertEqual(resumed.test_skills, control.test_skills)
                self.assertEqual(initial, {f: f.stat().st_mtime_ns for f in old.rglob("*")})
                self.assertEqual(len(trace.read_text().splitlines()), control.calls)
                self.assertEqual(len((mid / "traces/target.jsonl").read_text().splitlines()), resumed.calls)
                again, next_qa, next_result, second = self.train(arm + "-again", mid.name, 5, **opts)
                self.assertEqual(second, {s: ctx for s, ctx in before.items() if s >= 5})
                self.assertEqual(next_qa.inputs, {s: v for s, v in control.inputs.items() if s >= 5})
                self.assertEqual(next_result["token_summary"], expected["token_summary"])
                final, test_only, summary, _ = self.train(arm + "-test", again.name, 9, **opts)
                self.assertFalse(test_only.inputs)
                self.assertEqual(summary["token_summary"], expected["token_summary"])
                for p in (mid, again, final):
                    for rel in ("phase_token_usage.json", "group_sampler_state.json",
                                "memory/failure_hypothesis_bank.json", "memory/contrast_hypothesis_bank.json"):
                        self.assertEqual(read(old / rel), read(p / rel))
                    self.assertEqual((p / "best_skill.md").read_text(), (old / "best_skill.md").read_text())
                    self.assertEqual([z.get("edit_budget") for z in read(p / "history.json")],
                                     [z.get("edit_budget") for z in saved])

    def test_requires_both_flags_and_a_new_output(self):
        from skillopt.engine.resume import Rollback
        with patch.dict(os.environ, {"SKILLCOME_RESUME_STEP": "2"}):
            with self.assertRaisesRegex(ValueError, "both"):
                Rollback(self.root / "new")
        old, *_ = self.train("old")
        with patch.dict(os.environ, {"SKILLCOME_RESUME_FROM": str(old),
                                    "SKILLCOME_RESUME_STEP": "2"}):
            with self.assertRaisesRegex(ValueError, "separate"):
                Rollback(old / "new")
            with self.assertRaisesRegex(ValueError, "fresh"):
                Rollback(self.split)
            with self.assertRaisesRegex(ValueError, "traces"):
                Rollback(self.root / "new")

    def test_rejects_incomplete_receipts_and_missing_memory_only_patch(self):
        old, *_ = self.train("old")
        trace = old / "traces/target.jsonl"
        original = trace.read_bytes()
        trace.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "receipts"):
            self.train("no-usage", "old", 3)
        trace.write_bytes(original)
        cutoff = old / "steps/step_0002/step_record.json"
        mt = cutoff.stat().st_mtime_ns
        os.utime(cutoff, (mt / 1e9 + 3600,) * 2)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.train("shifted-time", "old", 3)
        os.utime(cutoff, ns=(mt, mt))
        # Contrast patches in the fixture contribute memory but no edits.
        next((old / "steps/step_0001/contrast_patches").glob("*.json")).unlink()
        with self.assertRaisesRegex(ValueError, "contrast_hypothesis_bank"):
            self.train("missing-bank-entry", "old", 3)

    def test_rejects_unsafe_or_incompatible_sources(self):
        old, *_ = self.train("old")
        with self.assertRaisesRegex(ValueError, "separate"):
            self.train("old", "old", 3)
        with self.assertRaisesRegex(ValueError, "seed"):
            self.train("bad-config", "old", 3, seed=123)
        (old / "skills/skill_v0001.md").write_text("damaged")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            self.train("bad-snapshot", "old", 3)
