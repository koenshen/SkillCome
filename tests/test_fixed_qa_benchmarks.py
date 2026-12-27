"""Fixed QA benchmark identity, normal CLI routing and archived launch modes."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import train
from scripts.fixed_splits import check_final_test_ids, register_fixed_splits
from skillopt.envs.searchqa.adapter import SearchQAAdapter

ROOT = Path(__file__).resolve().parents[1]


class FixedQATest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "fixed"
        self.manifests = self.root / "manifests"
        self.manifests.mkdir()
        expected = {}
        for part in ("train", "val", "test"):
            folder = self.data / part
            folder.mkdir(parents=True)
            raw = json.dumps([{"id": f"{part}{i}", "question": "Who?", "answers": ["Ada"],
                               "context": "[DOC] Ada"} for i in range(2)]).encode()
            (folder / "items.json").write_bytes(raw)
            expected[part] = {"count": 2, "sha256": hashlib.sha256(raw).hexdigest()}
        for benchmark in ("triviaqa", "hotpotqa"):
            (self.manifests / f"{benchmark}.json").write_text(json.dumps(expected))
        replacement = patch("scripts.fixed_splits.MANIFEST_DIR", self.manifests)
        replacement.start()
        self.addCleanup(replacement.stop)

    def test_cli_uses_own_benchmark_name_and_native_searchqa_adapter(self):
        for benchmark in ("triviaqa", "hotpotqa"):
            with self.subTest(benchmark=benchmark):
                out = self.root / benchmark

                def complete(cfg, adapter):
                    self.assertIsInstance(adapter, SearchQAAdapter)
                    self.assertEqual(cfg["env"], "searchqa")
                    self.assertEqual(cfg["benchmark"], benchmark)
                    self.assertEqual(cfg["train_size"], 1600)
                    self.assertEqual((cfg["num_epochs"], cfg["batch_size"], cfg["rollouts_per_item"]), (4, 10, 8))
                    self.assertEqual((cfg["workers"], cfg["max_completion_tokens"], cfg["rewrite_max_completion_tokens"]),
                                     (24, 131072, 131072))
                    self.assertTrue((ROOT / cfg["skill_init"]).is_file())
                    self.assertIn(benchmark, cfg["skill_init"])
                    self.assertTrue(cfg["eval_test"])
                    for stage in ("test_eval_baseline", "test_eval"):
                        (out / stage).mkdir()
                        (out / stage / "results.jsonl").write_text('{"id":"test1"}\n{"id":"test0"}\n')
                    return type("Completed", (), {"train": lambda self: {}})()

                argv = ["train.py", "--benchmark", benchmark,
                        "--config", str(ROOT / f"configs/group_method/{benchmark}.yaml"),
                        "--target-model", "qa-model", "--split-dir", str(self.data),
                        "--out-root", str(out), "--cfg-options", "workers=24",
                        "max_completion_tokens=131072", "rewrite_max_completion_tokens=131072"]
                with patch.object(sys, "argv", argv), patch.object(train, "ReflACTTrainer", side_effect=complete):
                    self.assertEqual(train.main(), 0)
                manifest = json.loads((out / "split_manifest.json").read_text())
                self.assertEqual(manifest["benchmark"], benchmark)
                self.assertEqual(manifest["splits"]["test"]["count"], 2)

    def test_bird_cli_checks_db_before_training_and_verifies_both_test_sheets(self):
        db_root = self.root / "db"
        database = db_root / "fixture" / "fixture.sqlite"
        database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("create table T (n integer)")
        reference = {}
        for part in ("train", "val", "test"):
            data = json.dumps([{"id": part, "db_id": "fixture", "SQL": "select count(*) from T",
                                "question": "How many?", "prompt": "Schema T(n); how many?"}]).encode()
            (self.data / part / "items.json").write_bytes(data)
            reference[part] = {"count": 1, "sha256": hashlib.sha256(data).hexdigest()}
        (self.manifests / "bird.json").write_text(json.dumps(reference))
        out = self.root / "bird"
        argv = ["train.py", "--benchmark", "bird", "--config", str(ROOT / "configs/group_method/bird.yaml"),
                "--target-model", "offline", "--split-dir", str(self.data), "--out-root", str(out),
                "--cfg-options", f"db_root={db_root}", "selection_early_stop=true",
                "train_early_stop=true", "train_early_stop_rho=0.75"]
        from skillopt.envs.bird.adapter import BirdAdapter
        def complete(cfg, adapter):
            self.assertIsInstance(adapter, BirdAdapter)
            self.assertEqual(cfg["benchmark"], cfg["env"])
            self.assertEqual((cfg["train_size"], cfg["steps_per_epoch"], cfg["num_epochs"]), (834, 21, 4))
            self.assertEqual(cfg["rollouts_per_item"], 8)
            self.assertEqual(adapter.db_root, str(db_root))
            self.assertTrue(cfg["train_early_stop"])
            self.assertEqual(float(cfg["train_early_stop_rho"]), 0.75)
            self.assertEqual(json.loads((out / "split_manifest.json").read_text())["db_root"], str(db_root.resolve()))
            for stage in ("test_eval_baseline", "test_eval"):
                (out / stage).mkdir()
                (out / stage / "results.jsonl").write_text('{"id":"test","hard":1}\n')
            return type("Completed", (), {"train": lambda self: {}})()
        with patch.object(sys, "argv", argv), patch.object(train, "ReflACTTrainer", side_effect=complete) as trainer:
            self.assertEqual(train.main(), 0)
            database.unlink()
            with self.assertRaises(FileNotFoundError):
                train.main()
            self.assertEqual(trainer.call_count, 1)

    def test_wrong_split_and_reused_or_incomplete_output(self):
        out = self.root / "run"
        ids = register_fixed_splits("triviaqa", self.data, out)
        with self.assertRaisesRegex(ValueError, "another benchmark"):
            register_fixed_splits("hotpotqa", self.data, out)
        (out / "test_eval_baseline").mkdir()
        (out / "test_eval_baseline" / "results.jsonl").write_text('{"id":"test0"}\n{"id":"test0"}\n')
        with self.assertRaisesRegex(ValueError, "exactly once"):
            check_final_test_ids(out, ids)
        path = self.data / "val" / "items.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "differs from the fixed split"):
            register_fixed_splits("triviaqa", self.data, out)

    def test_script_passes_each_mode_to_normal_train_cli(self):
        shim = self.root / "argv"
        shim.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        shim.chmod(0o700)
        env = {**os.environ, "PYTHON_BIN": str(shim), "SKILLCOME_SPLIT_DIR": str(self.data),
               "SKILLCOME_RUNS_ROOT": str(self.root / "runs"), "OPENAI_COMPATIBLE_API_KEY": "offline",
               "OPENAI_COMPATIBLE_BASE_URL": "https://example.invalid", "OPENAI_COMPATIBLE_MODEL": "offline/model",
               "SKILLOPT_WORKERS": "24", "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "131072",
               "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "131072"}
        for benchmark in ("triviaqa", "hotpotqa", "searchqa", "bird"):
            for mode in ("full", "mild", "rho075", "rho050", "fixed_random", "rts025"):
                with self.subTest(benchmark=benchmark, mode=mode):
                    folder = self.root / "runs" / benchmark
                    env["SKILLCOME_RUNS_ROOT"] = str(folder)
                    env.pop("SEARCHQA_SPLIT_DIR", None)
                    env.pop("SEARCHQA_RUNS_ROOT", None)
                    env.pop("SKILLCOME_FIXED_KEEP_RATIO", None)
                    env["SKILLCOME_SEED"] = "43"
                    wrapper = ["train_searchqa_fixed.sh", mode] if benchmark == "searchqa" else [
                        "train_fixed.sh", benchmark, mode]
                    cmd = ["bash", str(ROOT / "examples" / wrapper[0]), *wrapper[1:]]
                    stdout = subprocess.check_output(cmd, cwd=ROOT, text=True, env=env)
                    args = json.loads(stdout.splitlines()[-1])
                    self.assertEqual(args[:2], ["-u", "scripts/train.py"])
                    self.assertEqual(args[args.index("--benchmark") + 1], benchmark)
                    self.assertEqual(Path(args[args.index("--out-root") + 1]).parent, folder)
                    self.assertIn("workers=24", args)
                    self.assertIn("max_completion_tokens=131072", args)
                    self.assertIn("rewrite_max_completion_tokens=131072", args)
                    self.assertEqual("selection_early_stop=true" in args, mode != "full")
                    self.assertEqual("selection_early_stop_batch=4" in args, mode != "full")
                    self.assertEqual("train_early_stop=true" in args, mode.startswith("rho"))
                    self.assertIn("seed=43", args)
                    self.assertEqual("sampling_mode=fixed_random" in args, mode in ("fixed_random", "rts025"))
                    self.assertEqual("fixed_keep_ratio=0.25" in args, mode == "rts025")
                    self.assertEqual("fixed_budget=cumulative" in args, mode == "rts025")
                    self.assertEqual("fixed_keep_ratio=0.5" in args, mode == "fixed_random")
                    if mode in ("fixed_random", "rts025"):
                        self.assertIn("train_early_stop=false", args)
                    if mode.startswith("rho"):
                        self.assertIn("train_early_stop_rho=" + {"rho075": "0.75", "rho050": "0.5"}[mode], args)
                    self.assertEqual("train_size=400" in args, benchmark == "searchqa")
