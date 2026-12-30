"""Offline end-to-end checks for the opt-in SkillCome rollback path."""

import hashlib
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
from skillopt.model import azure_openai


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
            # Concurrent mock writers must not overwrite each other's receipts on Windows.
            with self.lock, (self.run / "traces/target.jsonl").open("a") as f:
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
        for k in ("SKILLCOME_PARALLEL_ROLLOUT", "SKILLCOME_RESUME_FROM", "SKILLCOME_RESUME_STEP",
                  "SKILLCOME_RESUME_SILICONFLOW", "SKILLCOME_RESUME_CHANNEL",
                  "SKILLCOME_RESUME_SOURCE_CHANNEL", "LLM_TRACE_DIR"):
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

    def test_selection_only_scales_after_both_reflections(self):
        from scripts import train

        # Eight selection steps. Scaling the endpoints differs from scaling rounded budgets.
        schedules = {1: [4, 4, 3, 3, 3, 2, 2, 2], 2: [8, 7, 7, 6, 5, 5, 4, 4],
                     4: [16, 15, 14, 12, 10, 9, 8, 8], 8: [31, 30, 27, 24, 21, 18, 17, 16]}
        pool = [{"op": "append", "content": f"edit {i}"} for i in range(10)]
        proposal = {"source_type": "success", "patch": {"edits": pool[:1]}}
        ranking = json.dumps({"selected_indices": list(range(10))})
        for scale in (None, 1, 2, 4, 8):
            dest = self.root / f"cli-{scale}"
            qa = OfflineQA(self.split, dest)
            argv = ["train.py", "--benchmark", "searchqa", "--config", str(ROOT / "configs/group_method/searchqa.yaml"),
                    "--target-model", "offline", "--split-dir", str(self.split), "--out-root", str(dest),
                    "--cfg-options", f"skill_init={self.root / 'seed.md'}", "train_size=32", "batch_size=4",
                    "rollouts_per_item=2", "rollout_budget_per_step=8", "min_valid_rollouts=2",
                    "selection_early_stop=true", "use_slow_update=false", "use_meta_skill=false"]
            quarter = scale in (4, 8)
            if quarter:
                argv += ["sampling_mode=fixed_random", "fixed_keep_ratio=0.25", "fixed_budget=cumulative"]
            if scale is not None:
                prefix = "optimizer." if scale == 8 else ""
                argv.append(f"{prefix}selection_budget_multiplier={scale}")
            with (self.subTest(scale=scale), patch.object(sys, "argv", argv), patch("builtins.print"),
                  patch.object(SearchQAAdapter, "rollout", side_effect=qa.rollout),
                  patch("skillopt.envs.searchqa.adapter.run_minibatch_reflect", return_value=[proposal]) as ordinary,
                  patch("skillopt.group_relative.reflect._run_one_group", return_value=None) as contrast,
                  patch("skillopt.engine.trainer.merge_patches", return_value={"edits": pool}),
                  patch("skillopt.optimizer.clip.chat_optimizer", return_value=(ranking, {})) as rank):
                self.assertEqual(train.main(), 0)
                for reflect in (ordinary, contrast):
                    self.assertTrue(reflect.called)
                    self.assertEqual({c.kwargs["edit_budget"] for c in reflect.call_args_list}, {4})
                cfg = read(dest / "config.json")
                self.assertEqual((cfg["edit_budget"], cfg["min_edit_budget"]), (4, 2))
                self.assertEqual(cfg.get("selection_budget_multiplier"), scale)
                history = read(dest / "history.json")
                self.assertEqual([r["rollout_n"] for r in history], [2 if quarter else 8] * 8)
                expected = schedules[scale or 1]
                self.assertEqual([r["edit_budget"] for r in history], expected)
                self.assertEqual([r["n_edits_ranked"] for r in history], [min(b, 10) for b in expected])
                self.assertEqual(rank.call_count, sum(b < 10 for b in expected))

    def test_selection_budget_validation(self):
        cfg = load_config(str(ROOT / "configs/group_method/triviaqa.yaml"),
                          overrides=["optimizer.selection_budget_multiplier=4"])
        self.assertEqual(flatten_config(cfg)["selection_budget_multiplier"], 4)
        for value in (0, -1, True, 1.5, "2", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "selection_budget_multiplier"):
                self.train("invalid", selection_budget_multiplier=value)
        for key in ("lr_control_mode", "lr_scheduler"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "selection_budget_multiplier"):
                self.train("invalid", selection_budget_multiplier=2, **{key: "autonomous"})
        self.assertFalse((self.root / "invalid/config.json").exists())

    def test_scaled_restart_after_skipped_step(self):
        reflect = OfflineQA.reflect

        def interrupt(qa, results, skill, out_dir, **kwargs):
            if Path(out_dir).name == "step_0004":
                raise InterruptedError("offline interruption")
            return reflect(qa, results, skill, out_dir, **kwargs)

        with patch.object(OfflineQA, "reflect", interrupt), self.assertRaises(InterruptedError):
            self.train("restart", selection_budget_multiplier=2)
        dst, *_ = self.train("restart", selection_budget_multiplier=2)
        # Step 2 had no proposals, so step 4 uses the third budget.
        self.assertEqual([r.get("edit_budget") for r in read(dst / "history.json")],
                         [8, None, 7, 7, 6, 5, 5, 4])

    def test_selection_budget_resume(self):
        src, *_ = self.train("scaled", selection_budget_multiplier=4)
        before = read(src / "config.json")
        with self.assertRaisesRegex(ValueError, "selection_budget_multiplier"):
            self.train("scaled")
        self.assertEqual(read(src / "config.json"), before)
        with self.assertRaisesRegex(ValueError, "selection_budget_multiplier"):
            self.train("changed", "scaled", 4, selection_budget_multiplier=2)
        dst, *_ = self.train("restored", "scaled", 4, selection_budget_multiplier=4)
        self.assertEqual([r.get("edit_budget") for r in read(dst / "history.json")],
                         [r.get("edit_budget") for r in read(src / "history.json")])

    def test_default_never_imports_rollback(self):
        with patch.dict(sys.modules, {"skillopt.engine.resume": None}):
            run, _, result, _ = self.train("ordinary")
        self.assertFalse((run / "resume.json").exists())
        self.assertFalse((run / "resume_usage").exists())
        self.assertNotIn("resume", result)
        self.assertEqual(result["total_steps"], 8)

    @staticmethod
    def separate_receipts(old):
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
        return calls, saved

    def triviaqa_fixture(self):
        from scripts.fixed_splits import register_fixed_splits

        self.split = self.split.rename(self.root / "triviaqa_split")
        reference = {}
        for part in ("train", "val", "test"):
            data = (self.split / part / "items.json").read_bytes()
            reference[part] = {"count": len(json.loads(data)), "sha256": hashlib.sha256(data).hexdigest()}
        manifest = self.root / "triviaqa.json"
        manifest.write_text(json.dumps(reference))
        for target, value in (("scripts.fixed_splits.MANIFEST_DIR", self.root),
                              ("skillopt.engine.resume._TRIVIAQA_MANIFEST", manifest)):
            replacement = patch(target, value)
            replacement.start()
            self.addCleanup(replacement.stop)

        src = self.root / "old"
        register_fixed_splits("triviaqa", self.split, src)
        _, control, expected, _ = self.train("old", benchmark="triviaqa")
        # Move the dataset, leaving the original run's recorded absolute path inaccessible.
        dest = self.root / "new"
        (self.root / "other").mkdir()
        self.split = self.split.rename(self.root / "other/triviaqa_split")
        register_fixed_splits("triviaqa", self.split, dest)
        return src, dest, control, expected

    def test_triviaqa_relocation_replays_without_old_data(self):
        src, dest, control, expected = self.triviaqa_fixture()
        self.separate_receipts(src)
        original = {p: p.stat().st_mtime_ns for p in src.rglob("*")}
        self.assertFalse(Path(read(src / "config.json")["split_dir"]).exists())
        _, qa, got, _ = self.train(dest.name, src.name, 4, benchmark="triviaqa")
        self.assertEqual(got["resume"]["retained_steps"], 3)
        self.assertEqual(qa.inputs, {i: v for i, v in control.inputs.items() if i >= 4})
        self.assertEqual(got["token_summary"], expected["token_summary"])
        self.assertEqual(qa.test_skills, control.test_skills)
        self.assertEqual(read(dest / "split_manifest.json")["split_dir"], str(self.split.resolve()))
        self.assertEqual(original, {p: p.stat().st_mtime_ns for p in src.rglob("*")})

    def test_triviaqa_relocation_rejects_noncanonical_inputs(self):
        from skillopt.engine.resume import Rollback

        src, dest, _, _ = self.triviaqa_fixture()
        os.environ.update(SKILLCOME_RESUME_FROM=str(src), SKILLCOME_RESUME_STEP="4",
                          LLM_TRACE_DIR=str(dest / "traces"))
        cfg = dict(read(src / "config.json"), split_dir=str(self.split), out_root=str(dest))

        def reject(**changes):
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                Rollback(dest).prepare(dict(cfg, **changes), None, None, None, None, None)

        reject(seed=999)
        reject(workers=999)
        reject(benchmark="hotpotqa")
        for part in ("train", "val", "test"):
            path = self.split / part / "items.json"
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            reject()
            path.write_bytes(data)
            earlier = path.with_name("000.json")
            earlier.write_bytes(data)
            reject()
            earlier.unlink()
        for run in (src, dest):
            path = run / "split_manifest.json"
            saved = path.read_bytes()
            path.unlink()
            reject()
            path.write_text(json.dumps(dict(json.loads(saved), split_dir="stale/triviaqa_split")))
            reject()
            path.write_bytes(saved)
        # Even matching source and destination claims cannot replace the repository hashes.
        for run in (src, dest):
            path = run / "split_manifest.json"
            content = read(path)
            content["splits"]["train"]["sha256"] = "0" * 64
            path.write_text(json.dumps(content))
        reject()
        self.assertFalse((dest / "resume.json").exists())

    def test_replay(self):
        self.check_replay(parallel=False)

    def test_serial_to_parallel_and_back(self):
        self.check_replay(parallel=True)

    def test_siliconflow_replay(self):
        with patch.multiple(azure_openai, TARGET_ENDPOINT="https://api.siliconflow.cn/v1/",
                            OPTIMIZER_ENDPOINT="https://api.siliconflow.cn/v1",
                            TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible",
                            TARGET_API_KEY="fake-token", OPTIMIZER_API_KEY="fake-token"):
            self.check_replay(parallel=True, migrate="siliconflow")

    def test_scnet_replay(self):
        endpoint = "https://api.scnet.cn/api/llm/v1"
        with patch.multiple(azure_openai, TARGET_ENDPOINT=endpoint, OPTIMIZER_ENDPOINT=endpoint + "/",
                            TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible",
                            TARGET_API_KEY="fake-token", OPTIMIZER_API_KEY="fake-token"):
            self.check_replay(parallel=True, migrate="scnet")

    def check_replay(self, parallel, migrate=None):
        for arm, opts in (("full", {}), ("half", dict(sampling_mode="fixed_random",
                          fixed_keep_ratio=0.5, selection_early_stop=True)),
                          ("quarter", dict(sampling_mode="fixed_random", fixed_keep_ratio=0.25,
                                           fixed_budget="cumulative", selection_early_stop=True))):
            with self.subTest(arm=arm), patch.dict(os.environ):
                if parallel:
                    opts.update(rollouts_per_item=8, rollout_budget_per_step=32, min_valid_rollouts=6)
                if migrate:
                    workers = 24 if migrate == "scnet" else 2
                    opts.update(target_model="z-ai/glm-5.3-flash", optimizer_model="z-ai/glm-5.3-flash",
                                workers=workers, analyst_workers=workers)
                old, control, expected, before = self.train(arm, **opts)
                calls, saved = self.separate_receipts(old)
                trace = old / "traces/target.jsonl"
                initial = {f: f.stat().st_mtime_ns for f in old.rglob("*")}
                flag = "1" if parallel else "0"
                with patch.dict(os.environ, SKILLCOME_PARALLEL_ROLLOUT=flag):
                    if migrate:
                        os.environ["SKILLCOME_RESUME_CHANNEL"] = migrate
                        os.environ["SKILLCOME_RESUME_SOURCE_CHANNEL"] = "apicz"
                        if migrate == "scnet":
                            model, endpoint = "GLM-5.3-Flash-Event", "https://api.scnet.cn/api/llm/v1"
                        else:
                            model, endpoint = "zai-org/GLM-5.3-Flash", "https://api.siliconflow.cn/v1"
                        opts.update(target_model=model, optimizer_model=model, workers=24, analyst_workers=24)
                    mid, resumed, got, after = self.train(arm + "-resume", arm, 4, **opts)
                info = read(mid / "resume.json")
                self.assertEqual(info, got["resume"])
                if migrate:
                    audit = info[f"{migrate}_migration"]
                    self.assertEqual([k for k in info if k.endswith("_migration")], [f"{migrate}_migration"])
                    self.assertEqual(audit["declared_source_channel"], "apicz")
                    self.assertEqual(audit["destination_endpoint"], endpoint)
                    self.assertEqual(audit["source"]["workers"], workers)
                    self.assertEqual(audit["destination"]["analyst_workers"], 24)
                    self.assertEqual(audit["destination"]["target_model"], model)
                    self.assertEqual(audit["destination"]["optimizer_model"], model)
                    self.assertNotIn("fake-token", json.dumps(info))
                else:
                    self.assertNotIn("siliconflow_migration", info)
                    self.assertNotIn("scnet_migration", info)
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
                if migrate == "scnet":
                    # Switch back from an actual migrated run, including its usage checkpoint.
                    apicz = "https://apicz.boyuerichdata.com/v1"
                    with (patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL="apicz",
                                     SKILLCOME_RESUME_SOURCE_CHANNEL="scnet", SKILLCOME_PARALLEL_ROLLOUT="1"),
                          patch.multiple(azure_openai, TARGET_ENDPOINT=apicz, OPTIMIZER_ENDPOINT=apicz + "/")):
                        back_opts = dict(opts, target_model="z-ai/glm-5.3-flash", optimizer_model="z-ai/glm-5.3-flash")
                        back, qa, result, _ = self.train(arm + "-apicz", mid.name, 5, **back_opts)
                    restored = read(back / "resume.json")
                    audit = restored["apicz_migration"]
                    self.assertEqual(restored["accounting"], "checkpoint")
                    self.assertEqual(restored["retained_steps"], 4)
                    self.assertEqual(audit["declared_source_channel"], "scnet")
                    self.assertEqual(audit["source"], info["scnet_migration"]["destination"])
                    self.assertEqual(audit["destination"], info["scnet_migration"]["source"])
                    self.assertEqual(audit["destination_endpoint"], apicz)
                    self.assertNotIn("fake-token", json.dumps(restored))
                    self.assertEqual(qa.inputs, {s: v for s, v in control.inputs.items() if s >= 5})
                    self.assertEqual(result["token_summary"], expected["token_summary"])
                again, next_qa, next_result, second = self.train(arm + "-again", mid.name, 5, **opts)
                self.assertFalse(any(k.endswith("_migration") for k in next_result["resume"]))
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

    def test_migration_cli_never_starts_fresh(self):
        from scripts import train

        dst = self.root / "missing-source"
        argv = ["train.py", "--benchmark", "triviaqa", "--config", str(ROOT / "configs/group_method/triviaqa.yaml"),
                "--target-model", "zai-org/GLM-5.3-Flash", "--split-dir", str(self.split), "--out-root", str(dst)]
        for channel in ("siliconflow", "scnet", "apicz", "sensetime"):
            with (self.subTest(channel=channel), patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL=channel),
                  patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "both")):
                train.main()
            self.assertFalse(dst.exists())
        with (patch.dict(os.environ, SKILLCOME_RESUME_SILICONFLOW="1"), patch.object(sys, "argv", argv),
              self.assertRaisesRegex(ValueError, "SKILLCOME_RESUME_CHANNEL=siliconflow")):
            train.main()
        self.assertFalse(dst.exists())

    def test_deepseek_channel_replay(self):
        model, event = "deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash-1017-Event"
        endpoints = {"scnet": "https://api.scnet.cn/api/llm/v1",
                     "sensetime": "https://token.sensetime.com/api/v1",
                     "apicz": "https://apicz.boyuerichdata.com/v1"}
        opts = dict(workers=24, analyst_workers=24, selection_budget_multiplier=4,
                    sampling_mode="fixed_random", fixed_keep_ratio=0.25, fixed_budget="cumulative",
                    selection_early_stop=True, rollouts_per_item=8, rollout_budget_per_step=32,
                    min_valid_rollouts=6)
        old, _, expected, _ = self.train("old", target_model=model, optimizer_model=model, **opts)
        self.separate_receipts(old)
        for source, dest in (("sensetime", "scnet"), ("apicz", "scnet"), ("scnet", "sensetime"),
                             ("scnet", "apicz"), ("apicz", "sensetime"), ("sensetime", "apicz")):
            target = event if dest == "scnet" else model
            parent, step = ("sensetime-scnet", 5) if source == "scnet" else ("old", 4)
            endpoint = endpoints[dest]
            with (self.subTest(source=source, dest=dest),
                  patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL=dest, SKILLCOME_PARALLEL_ROLLOUT="1"),
                  patch.multiple(azure_openai, TARGET_ENDPOINT=endpoint, OPTIMIZER_ENDPOINT=endpoint + "/",
                                 TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible")):
                if source != "apicz":
                    os.environ["SKILLCOME_RESUME_SOURCE_CHANNEL"] = source
                dst, _, got, _ = self.train(f"{source}-{dest}", parent, step,
                                            target_model=target, optimizer_model=target, **opts)
                info = read(dst / "resume.json")
                audit = info[f"{dest}_migration"]
                self.assertEqual(info["retained_steps"], step - 1)
                self.assertEqual(audit["declared_source_channel"], None if source == "apicz" else source)
                self.assertEqual(audit["destination_endpoint"], endpoint)
                self.assertEqual(audit["destination"]["target_model"], target)
                self.assertEqual(got["token_summary"], expected["token_summary"])
                self.assertEqual(read(dst / "phase_token_usage.json"), read(old / "phase_token_usage.json"))

    def test_scnet_non_event_replay(self):
        apicz = "https://apicz.boyuerichdata.com/v1"
        scnet = "https://api.scnet.cn/api/llm/v1"
        sensetime = "https://token.sensetime.com/api/v1"
        for original, plain, dest, endpoint in (
            ("z-ai/glm-5.3-flash", "GLM-5.3-Flash", "apicz", apicz),
            ("GLM-5.3-Flash-Event", "GLM-5.3-Flash", "scnet", scnet),
            ("deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash-1017", "apicz", apicz),
            ("deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash-1017", "sensetime", sensetime),
        ):
            with self.subTest(model=plain, dest=dest), patch.dict(os.environ):
                key = plain + "-" + dest
                old, _, expected, _ = self.train(key, target_model=original, optimizer_model=original)
                self.separate_receipts(old)
                parent = old
                for channel, url, source, target, step in (
                    ("scnet", scnet, original, plain, 4), (dest, endpoint, plain, original, 5),
                ):
                    with (patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL=channel,
                                     SKILLCOME_RESUME_SOURCE_CHANNEL=dest if channel == "scnet" else "scnet"),
                          patch.multiple(azure_openai, TARGET_ENDPOINT=url, OPTIMIZER_ENDPOINT=url,
                                         TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible")):
                        parent, _, got, _ = self.train(f"{key}-{channel}-{step}", parent.name, step,
                                                       target_model=target, optimizer_model=target)
                    audit = read(parent / "resume.json")[f"{channel}_migration"]
                    self.assertEqual(audit["declared_source_channel"], dest if channel == "scnet" else "scnet")
                    self.assertEqual(audit["destination_endpoint"], url)
                    for field in ("target_model", "optimizer_model"):
                        self.assertEqual(audit["source"][field], source)
                        self.assertEqual(audit["destination"][field], target)
                        self.assertEqual(read(parent / "config.json")[field], target)
                    self.assertEqual(got["token_summary"], expected["token_summary"])

    def test_scnet_glm_switch_is_explicit_and_strict(self):
        from skillopt.engine.resume import Rollback

        plain, event = "GLM-5.3-Flash", "GLM-5.3-Flash-Event"
        old, *_ = self.train("old", target_model=plain, optimizer_model=plain, workers=24, analyst_workers=24)
        dst = self.root / "new"
        cfg = dict(read(old / "config.json"), target_model=event, optimizer_model=event, out_root=str(dst))
        os.environ.update(SKILLCOME_RESUME_FROM=str(old), SKILLCOME_RESUME_STEP="4",
                          LLM_TRACE_DIR=str(dst / "traces"))

        def reject(reason, **changes):
            with self.assertRaisesRegex(ValueError, reason):
                Rollback(dst).prepare({**cfg, **changes}, None, None, None, None, None)
            self.assertFalse(dst.exists())

        reject("configuration mismatch")
        endpoint = "https://api.scnet.cn/api/llm/v1"
        with (patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL="scnet"),
              patch.multiple(azure_openai, TARGET_ENDPOINT=endpoint, OPTIMIZER_ENDPOINT=endpoint,
                             TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible")):
            reject("unsupported scnet migration for target_model", target_model=plain, optimizer_model=plain)
            reject("optimizer_model", optimizer_model=plain)
            reject("workers", workers=12)
            with patch.dict(os.environ, SKILLCOME_RESUME_SOURCE_CHANNEL="apicz"):
                reject("source channel")
            with patch.object(azure_openai, "TARGET_ENDPOINT", endpoint + "/wrong"):
                reject("endpoint for target")

    def test_deepseek_is_explicit_and_strict(self):
        self.check_fixed_migration("scnet", "deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash-1017-Event",
                                   "https://api.scnet.cn/api/llm/v1")

    def test_scnet_is_explicit_and_strict(self):
        self.check_fixed_migration("scnet", "z-ai/glm-5.3-flash", "GLM-5.3-Flash-Event",
                                   "https://api.scnet.cn/api/llm/v1")

    def test_apicz_is_explicit_and_strict(self):
        self.check_fixed_migration("apicz", "GLM-5.3-Flash-Event", "z-ai/glm-5.3-flash",
                                   "https://apicz.boyuerichdata.com/v1")

    def check_fixed_migration(self, destination, source, target, endpoint):
        from skillopt.engine.resume import Rollback

        old, *_ = self.train("old", target_model=source, optimizer_model=source, workers=24, analyst_workers=24)
        os.environ["SKILLCOME_RESUME_CHANNEL"] = destination
        with self.assertRaisesRegex(ValueError, "both"):
            self.train("no-source")
        dst = self.root / "new"
        os.environ.update(SKILLCOME_RESUME_FROM=str(old), SKILLCOME_RESUME_STEP="4",
                          LLM_TRACE_DIR=str(dst / "traces"))
        cfg = dict(read(old / "config.json"), target_model=target, optimizer_model=target, out_root=str(dst))

        def reject(reason, **changes):
            with self.assertRaisesRegex(ValueError, reason):
                Rollback(dst).prepare({**cfg, **changes}, None, None, None, None, None)
            self.assertFalse(dst.exists())

        with patch.dict(os.environ):
            del os.environ["SKILLCOME_RESUME_CHANNEL"]
            reject("configuration mismatch")
        for channel in ("", "1", "unknown", "scnet,siliconflow"):
            with self.subTest(channel=channel), patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL=channel):
                reject("must be siliconflow, scnet, apicz or sensetime")
        with patch.dict(os.environ, SKILLCOME_RESUME_CHANNEL="siliconflow"):
            reject("target_model")
        with patch.multiple(azure_openai, TARGET_ENDPOINT=endpoint, OPTIMIZER_ENDPOINT=endpoint,
                            TARGET_DEPLOYMENT=target, OPTIMIZER_DEPLOYMENT=target,
                            TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible"):
            if source == "deepseek-v4.1-flash-1017":
                for role in ("TARGET", "OPTIMIZER"):
                    with patch.object(azure_openai, f"{role}_DEPLOYMENT", source):
                        reject("deployment")
                reject("target_model", target_model="GLM-5.3-Flash-Event", optimizer_model="GLM-5.3-Flash-Event")
                with patch("skillopt.engine.resume._read", return_value=cfg):
                    reject("target_model")
            with patch.dict(os.environ, SKILLCOME_RESUME_SOURCE_CHANNEL=destination):
                reject("source channel")
            reject("target_model", target_model="GLM-5.3-Flash-Other")
            if destination == "scnet":
                reject("optimizer_model", optimizer_model=target.removesuffix("-Event"))
                reject("target_model", target_model=target + "-Event")
                with patch.dict(os.environ):
                    del os.environ["SKILLCOME_RESUME_CHANNEL"]
                    reject("configuration mismatch", target_model=target.removesuffix("-Event"),
                           optimizer_model=target.removesuffix("-Event"))
            if source.endswith("-Event"):
                reject("target_model", target_model=source.removesuffix("-Event"))
                previous = dict(cfg, target_model=source, optimizer_model=source.removesuffix("-Event"))
                with patch("skillopt.engine.resume._read", return_value=previous):
                    reject("optimizer_model")
            reject("optimizer_model", optimizer_model="zai-org/GLM-5.3-Flash")
            with patch("skillopt.engine.resume._read", return_value=dict(cfg, target_model="unrelated")):
                reject("target_model")
            with patch.object(azure_openai, "TARGET_ENDPOINT", endpoint + "/wrong"):
                reject("endpoint for target")
            with patch.object(azure_openai, "OPTIMIZER_ENDPOINT", "https://api.siliconflow.cn/v1"):
                reject("endpoint for optimizer")
            reject("workers", workers=12)
            reject("analyst_workers", analyst_workers=12)
            reject("seed", seed=999)
            reject("sql_timeout", sql_timeout=1)
            reject("selection_early_stop_batch", selection_early_stop_batch=123)
            reject("selection_budget_multiplier", selection_budget_multiplier=4)

    def test_siliconflow_is_explicit_and_strict(self):
        from skillopt.engine.resume import Rollback

        old_model, new_model = "z-ai/glm-5.3-flash", "zai-org/GLM-5.3-Flash"
        endpoint = "https://api.siliconflow.cn/v1"
        old, *_ = self.train("old", target_model=old_model, optimizer_model=old_model,
                             workers=2, analyst_workers=2)
        os.environ["SKILLCOME_RESUME_CHANNEL"] = "siliconflow"
        with self.assertRaisesRegex(ValueError, "both"):
            self.train("no-source")
        dst = self.root / "new"
        os.environ.update(SKILLCOME_RESUME_FROM=str(old), SKILLCOME_RESUME_STEP="4",
                          LLM_TRACE_DIR=str(dst / "traces"))
        cfg = dict(read(old / "config.json"), target_model=new_model, optimizer_model=new_model,
                   workers=24, analyst_workers=24, out_root=str(dst))

        def reject(reason, **changes):
            with self.assertRaisesRegex(ValueError, reason):
                Rollback(dst).prepare({**cfg, **changes}, None, None, None, None, None)
            self.assertFalse(dst.exists())

        with patch.dict(os.environ):
            del os.environ["SKILLCOME_RESUME_CHANNEL"]
            reject("configuration mismatch")
            reject("workers", target_model=old_model, optimizer_model=old_model)
        with patch.multiple(azure_openai, TARGET_ENDPOINT=endpoint, OPTIMIZER_ENDPOINT=endpoint,
                            TARGET_AUTH_MODE="openai_compatible", OPTIMIZER_AUTH_MODE="openai_compatible"):
            reject("target_model", target_model=old_model)
            reject("optimizer_model", optimizer_model="another-model")
            with patch("skillopt.engine.resume._read", return_value=dict(cfg, workers=2, analyst_workers=2)):
                reject("target_model")
            with patch.dict(os.environ, SKILLCOME_RESUME_SOURCE_CHANNEL="unknown"):
                reject("source channel")
            reject("workers", workers=0)
            reject("analyst_workers", analyst_workers=True)
            reject("seed", seed=999)
            reject("sampling_mode", sampling_mode="fixed_random")
            reject("edit_budget", edit_budget=99)
            reject("exec_timeout", exec_timeout=1)
            with patch.object(azure_openai, "TARGET_ENDPOINT", endpoint + "/wrong"):
                reject("endpoint for target")
            with patch.object(azure_openai, "OPTIMIZER_AUTH_MODE", "azure_cli"):
                reject("endpoint for optimizer")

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
