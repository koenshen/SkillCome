"""Offline coverage of SkillCome's final slow update on an early stop and a restart."""
import io
import os
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from skillopt.config import flatten_config, load_config
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.optimizer.slow_update import extract_slow_update_field
from skillopt.utils import skill_hash


class EarlyStopFinalizationTests(unittest.TestCase):
    def test_preserve_guidance_after_no_content_and_interrupted_finalization(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            split = tmp / "split"
            for part, n in (("train", 12), ("val", 4), ("test", 4)):
                path = split / part / "items.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps([
                    {"id": f"{part}{i}", "question": f"Q{i}", "answers": ["yes"], "context": "A fact."}
                    for i in range(n)
                ]))
            cfg = flatten_config(load_config(str(root / "configs/group_method/searchqa.yaml")))
            cfg.update(env="searchqa", split_dir=str(split), out_root=str(tmp / "out"),
                       skill_init=str(root / "skillopt/envs/searchqa/skills/initial.md"),
                       train_size=12, num_epochs=4, steps_per_epoch=3, batch_size=1,
                       group_relative_enabled=False, group_hypothesis_bank_enabled=False,
                       failure_hypothesis_bank_enabled=False, group_dual_memory_enabled=False,
                       train_early_stop=True, train_early_stop_rho=0.65, train_early_stop_k=2,
                       train_early_stop_min_steps=3, selection_early_stop=True,
                       slow_update_samples=2, eval_test=True)
            adapter = SearchQAAdapter(split_dir=str(split), split_mode="split_dir")
            tested = []

            def rollout(items, skill, out_dir, **kwargs):
                dest = Path(out_dir)
                dest.mkdir(parents=True, exist_ok=True)
                if dest.name == "test_eval":
                    tested.append(skill)
                rows = [dict(id=x["id"], hard=1, soft=1., question=x["question"],
                             predicted_answer="yes", agent_ok=True, n_turns=1) for x in items]
                (dest / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                return rows

            def run():
                with patch.object(adapter, "rollout", side_effect=rollout), patch.object(adapter, "reflect", return_value=[]), redirect_stdout(io.StringIO()):
                    return ReflACTTrainer(dict(cfg), adapter).train()

            out = Path(cfg["out_root"])
            old_replace = os.replace

            def interrupt_before_receipt(src, dest):
                if Path(dest).name == "early_stop_finalization.json":
                    raise RuntimeError("simulated interruption")
                old_replace(src, dest)

            with patch("skillopt.engine.trainer.run_slow_update",
                       side_effect=[{"slow_update_content": "Keep paired evidence."}, None]) as slow, \
                 patch("skillopt.engine.trainer.run_meta_skill", return_value=None) as meta:
                with patch("skillopt.engine.trainer.os.replace", side_effect=interrupt_before_receipt):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        run()
                receipt = out / "early_stop_finalization.json"
                self.assertFalse(receipt.exists())
                summary = run()
                marker = json.loads(receipt.read_text())
                # The last paid epoch had evidence but produced no new slow guidance.
                self.assertEqual((marker["step"], marker["epoch"], marker["at_epoch_boundary"]), (8, 3, False))
                self.assertEqual(marker["slow_action"], "no_content")
                self.assertEqual(marker["before_hashes"], marker["after_hashes"])
                self.assertEqual(marker["after_hashes"]["best"], skill_hash(tested[-1]))
                self.assertEqual(tested[-1], (out / "best_skill.md").read_text())
                self.assertEqual(extract_slow_update_field(tested[-1]), "Keep paired evidence.")
                self.assertEqual(summary["stopped_at"], 8)
                self.assertEqual((slow.call_count, meta.call_count), (2, 1))
                written_ns = receipt.stat().st_mtime_ns
                run()
                self.assertEqual((slow.call_count, meta.call_count), (2, 1))
                self.assertEqual(written_ns, receipt.stat().st_mtime_ns)
                self.assertEqual(tested[0], tested[-1])
                self.assertEqual(len(json.loads((out / "history.json").read_text())), 8)
