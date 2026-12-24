"""Offline scheduling and equivalence tests. No external model calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from openai.types.chat import ChatCompletion

from skillopt.envs.bird import rollout as bird
from skillopt.envs.bird.adapter import BirdAdapter
from skillopt.envs.searchqa import rollout as qa
from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.group_relative.rollout import run_grouped_rollout, select_ordinary_reflect_results
from skillopt.model import azure_openai as api
from skillopt.model.sensetime_quota import SenseTimeQuotaExhausted


FLAG = "SKILLCOME_PARALLEL_ROLLOUT"


class ParallelRolloutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(FLAG, None)
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def sample(self, adapter, folder, items, **opts):
        return run_grouped_rollout(
            adapter=adapter, env_manager=items, skill_content="unchanged", out_dir=str(self.root / folder),
            rollouts_per_item=8, **opts,
        )

    def test_default_keeps_serial_path(self):
        adapter = SearchQAAdapter()
        order = []

        def record(items, skill, directory, **kwargs):
            order.append(Path(directory).name)
            self.assertFalse(hasattr(adapter, "_rollout_executor"))
            return [dict(id="x", hard=1)]
        with patch.dict(sys.modules, {"skillopt.group_relative.parallel_rollout": None}), \
                patch.object(adapter, "rollout", side_effect=record):
            for value in (None, "0"):
                if value:
                    os.environ[FLAG] = value
                self.sample(adapter, "serial", [dict(id="x")])
                self.assertEqual(order, [f"repeat_{i:02d}" for i in range(8)])
                order.clear()

    def test_first_wave_then_bounded_pool_and_retry(self):
        for backend, adapter in ((bird, BirdAdapter(db_root=str(self.root), workers=3)),
                                 (qa, SearchQAAdapter(workers=3))):
            with self.subTest(backend=backend.__name__):
                os.environ[FLAG] = "1"
                lock = threading.Lock()
                ready = threading.Event()
                started, finished, active = [], [], set()
                items = [{"id": s} for s in ("B", "A")]
                peak = 0

                def solve(item, output, skill, *args, **kwargs):
                    nonlocal peak
                    tag = Path(output).name
                    key = (tag, item["id"])
                    with lock:
                        started.append((key, skill, len(finished)))
                        active.add(key)
                        peak = max(peak, len(active))
                        if len(active) == 3:
                            ready.set()
                    if tag.startswith("repeat_") and tag != "repeat_00":
                        ready.wait(3)
                    with lock:
                        active.remove(key)
                        finished.append(key)
                    invalid = item["id"] == "A" and tag in ("repeat_01", "repeat_02", "repeat_03")
                    return dict(id=item["id"], hard=int(not invalid), agent_ok=not invalid)

                opts = dict(max_extra_attempts_per_item=4, min_valid_rollouts=6)
                folder = backend.__name__
                with patch.object(backend, "process_one", new=solve):
                    result = self.sample(adapter, folder, items, **opts)
                    self.assertEqual(peak, 3)
                    self.assertTrue(ready.is_set())
                    self.assertTrue(all(skill == "unchanged" for _, skill, _ in started))
                    self.assertTrue(all(n >= 2 for _, _, n in started[2:]))
                    self.assertTrue(all(k[0] == "repeat_00" for k, _, _ in started[:2]))
                    self.assertEqual(started[-1], (("retry_00", "A"), "unchanged", 16))
                    self.assertEqual(len(set(finished)), 17)
                    self.assertEqual(result.stats["extra_attempts"], 1)
                    self.assertEqual(result.stats["groups_meeting_min_valid"], 2)
                    self.assertEqual([r["repeat_idx"] for r in result.all_results],
                                     [j for j in range(8) for _ in items] + [8])
                    again = self.sample(adapter, folder, items, **opts)
                    self.assertEqual(again, result)
                    self.assertEqual(len(started), 17)
                    self.assertFalse(hasattr(adapter, "_rollout_executor"))

    def test_out_of_order_waves_preserve_first_appearance_and_representatives(self):
        adapter = SearchQAAdapter(workers=4)
        second_finished = threading.Event()
        finished = []

        def wave(items, skill, directory, **kwargs):
            j = int(Path(directory).name[-2:])
            if j == 1 and os.environ.get(FLAG) == "1":
                self.assertTrue(second_finished.wait(3))
            finished.append(j)
            if j == 2:
                second_finished.set()
            order = ("Z", "A", "B") if j == 0 else ("A", "B", "Z")
            return [dict(id=i, hard=j % 2, agent_ok=True) for i in order]

        items = [dict(id=k) for k in ("B", "Z", "A")]
        with patch.object(adapter, "rollout", side_effect=wave):
            serial = self.sample(adapter, "order", items)
            finished.clear()
            second_finished.clear()
            os.environ[FLAG] = "1"
            parallel = self.sample(adapter, "order", items)
        self.assertEqual(finished[0], 0)
        self.assertLess(finished.index(2), finished.index(1))
        self.assertEqual(serial, parallel)
        self.assertEqual([g["group_id"] for g in parallel.groups], ["Z", "A", "B"])

        def select(grouped):
            return select_ordinary_reflect_results(valid_results=grouped.valid_results,
                                                   groups=grouped.groups, seed=42)
        self.assertEqual(select(serial), select(parallel))

    def test_trace_and_token_usage_and_partial_repeat(self):
        adapter = SearchQAAdapter(workers=2)
        os.environ[FLAG] = "1"
        os.environ["LLM_TRACE_DIR"] = str(self.root / "traces")
        client = Mock(base_url="https://example.invalid/v1")
        client.chat.completions.create.return_value = ChatCompletion(
            id="mock", model="mock", object="chat.completion", created=1,
            usage=dict(prompt_tokens=13, completion_tokens=7, total_tokens=20),
            choices=[dict(index=0, finish_reason="stop", message=dict(
                role="assistant", content="<answer>Paris</answer>", reasoning_content="offline"))],
        )
        items = [dict(id=k, question=k, answers=["Paris"]) for k in ("X", "Y")]
        partial = self.root / "qa/repeat_05"
        partial.mkdir(parents=True)
        (partial / "results.jsonl").write_text('{"id":"X","hard":1,"agent_ok":true}\n')
        with (patch.object(api, "get_target_client", return_value=client),
              patch.object(api, "tracker", api.TokenTracker()),
              patch.object(api, "TARGET_DEPLOYMENT", "mock"),
              patch.object(qa, "is_target_exec_backend", return_value=False),
              patch.object(qa, "chat_target", api.chat_target)):
            result = self.sample(adapter, "qa", items)
            self.assertEqual(len(result.valid_results), 16)
            self.assertEqual(api.get_token_summary()["_total"]["total_tokens"], 15 * 20)
        records = list(map(json.loads, (self.root / "traces/target.jsonl").read_text().splitlines()))
        self.assertEqual(len(records), 15)
        self.assertEqual(len({r["call_id"] for r in records}), 15)
        self.assertEqual(sum(r["usage"]["total_tokens"] for r in records), 300)
        self.assertTrue(all(r["response"]["reasoning_content"] == "offline" for r in records))
        self.assertEqual(len({r["trajectory_dir"] for r in result.all_results}), 16)

    def test_quota_exhaustion_propagates(self):
        os.environ[FLAG] = "1"
        adapter = SearchQAAdapter(workers=2)

        def stop(item, folder, *args, **kwargs):
            if Path(folder).name == "repeat_02":
                raise SenseTimeQuotaExhausted(1)
            return dict(id="one", hard=1, agent_ok=True)

        with patch.object(qa, "process_one", new=stop), self.assertRaises(SenseTimeQuotaExhausted):
            self.sample(adapter, "quota", [dict(id="one")])
        self.assertFalse((self.root / "quota/groups.json").exists())
        self.assertFalse(hasattr(adapter, "_rollout_executor"))

    def test_expired_result_cannot_reenter_group_or_free_a_live_worker(self):
        """Expire one task while it is running. Reuse its slot only on actual return."""
        from skillopt.group_relative.parallel_rollout import shared_workers
        from skillopt.model.sensetime_quota import RolloutTimer

        os.environ[FLAG] = "1"
        adapter = SearchQAAdapter(workers=2)
        released = threading.Event()
        submitted = threading.Event()
        expired = threading.Event()
        complete = threading.Event()
        timeline = []
        lock = threading.Lock()

        class TestTimer(RolloutTimer):
            def run(self, fn, item, folder, *args, **kwargs):
                self.slow = Path(folder).name == "repeat_01"
                return super().run(fn, item, folder, *args, **kwargs)

            def expired(self, now):
                if getattr(self, "slow", False) and not released.is_set():
                    expired.set()
                    return True
                return super().expired(now)

        def solve(item, folder, *args, **kwargs):
            tag = Path(folder).name
            with lock:
                timeline.append(tag)
            if tag == "repeat_01":
                submitted.set()
                released.wait(5)
                complete.set()
            return dict(id="X", hard=1, agent_ok=True)

        # Shorten only the polling interval, never the production timeout.
        def poll(futures, timeout, return_when):
            return real_wait(futures, timeout=0.01, return_when=return_when)

        from concurrent.futures import wait as real_wait
        self.addCleanup(released.set)
        with (patch.object(qa, "RolloutTimer", TestTimer),
              patch.object(qa, "wait", new=poll), patch.object(qa, "process_one", new=solve),
              shared_workers(adapter)):
            try:
                result = self.sample(adapter, "late", [dict(id="X")])
                self.assertTrue(submitted.is_set() and expired.is_set())
                self.assertFalse(complete.is_set())
                self.assertEqual(len(timeline), 8)
                self.assertEqual(result.stats["invalid_rollouts"], 1)
                self.assertEqual(result.stats["extra_attempts"], 0)
                self.assertEqual(result.all_results[1]["phase"], "timeout")
            finally:
                released.set()
            self.assertTrue(complete.wait(3))
        rows = (self.root / "late/repeat_01/results.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0])["phase"], "timeout")
