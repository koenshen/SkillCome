"""Opt-in SkillCome rollback at a completed step boundary, never in place."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from math import isclose
from pathlib import Path

from skillopt.evaluation.candidate_screen import hard_scores
from skillopt.evaluation.selection import read_results_jsonl
from skillopt.group_relative.memory import ContrastMemoryBank
from skillopt.optimizer.slow_update import inject_empty_slow_update_field, replace_slow_update_field
from skillopt.utils import compute_score, skill_hash

_TRIVIAQA_MANIFEST = Path(__file__).resolve().parents[2] / "data/fixed_manifests/triviaqa.json"


def _check(ok, message):
    if not ok:
        raise ValueError(f"Cannot resume SkillCome: {message}")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verified_triviaqa_relocation(old, cfg, src, dst):
    """Allow only a path change for the same canonical, materialized TriviaQA split."""
    try:
        reference = _read(_TRIVIAQA_MANIFEST)
        for config, run in ((old, src), (cfg, dst)):
            if (config.get("benchmark") != "triviaqa" or config.get("env") != "searchqa"
                    or config.get("split_mode") != "split_dir"
                    or Path(config["split_dir"]).name != "triviaqa_split"):
                return False
            expected = {"benchmark": "triviaqa", "split_dir": config["split_dir"], "splits": reference}
            if _read(run / "split_manifest.json") != expected:
                return False

        # SplitDataLoader reads the first sorted JSON. Never open the old machine's path.
        for part in ("train", "val", "test"):
            path = Path(cfg["split_dir"]) / part / "items.json"
            if min(glob.glob(str(path.parent / "*.json")), default=None) != str(path):
                return False
            data = path.read_bytes()
            if (hashlib.sha256(data).hexdigest() != reference[part]["sha256"]
                    or len(json.loads(data)) != reference[part]["count"]):
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _plus(left, right):
    return {k: left.get(k, 0) + right.get(k, 0) for k in left.keys() | right.keys()}


def _merge_usage(prefix, segment):
    return {s: _plus(prefix.get(s, {}), segment.get(s, {})) for s in prefix.keys() | segment.keys()}


def _validate_usage(observed, history, baseline_calls):
    minimum = {"rollout": Counter(calls=baseline_calls)}
    for record in history:
        for stage, usage in record["tokens"].items():
            minimum.setdefault(stage, Counter()).update(usage)
        if not record["tokens"]:
            minimum["rollout"]["calls"] += record["rollout_n"]
    for stage, required in minimum.items():
        _check(all(observed.get(stage, {}).get(k, 0) >= v for k, v in required.items()),
               f"incomplete {stage} receipts; check traces and original file timestamps")
    sums = Counter()
    for stage, row in observed.items():
        if stage != "_total":
            _check(row["total_tokens"] == row["prompt_tokens"] + row["completion_tokens"],
                   f"inconsistent usage for {stage}")
            sums.update(row)
    _check(sums and dict(sums) == observed.get("_total"), "invalid token totals")


def _legacy_usage(root, cutoff, suffix):
    """Older runs have no cumulative checkpoint. Count successes through the
    last retained write, including baseline, skipped steps and epoch updates.
    Never add history counters to trace counters.
    """
    trace = root / "traces"
    observed = {}
    seen = set()
    excluded = Counter()
    # Linux file mtimes can lag the userspace trace clock by one clock tick.
    end = cutoff.stat().st_mtime + 0.005
    _check((trace / "target.jsonl").is_file(), "missing original target trace")
    for role in ("target", "optimizer"):
        file = trace / f"{role}.jsonl"
        if not file.exists():
            continue
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if datetime.fromisoformat(row["timestamp"]).timestamp() > end:
                    excluded[row["stage"]] += 1
                    continue
                _check(row["call_id"] not in seen, "duplicate trace receipt")
                seen.add(row["call_id"])
                usage = row["usage"]
                prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
                _check(prompt >= 0 and completion >= 0, "invalid token usage")
                entry = dict(calls=1, prompt_tokens=prompt, completion_tokens=completion,
                             total_tokens=prompt + completion)
                stage = row["stage"]
                observed[stage] = _plus(observed.get(stage, {}), entry)
    # A copied/touched timestamp must not silently charge the discarded tail.
    for step in suffix:
        for stage, usage in step["tokens"].items():
            excluded[stage] -= usage["calls"]
    _check(all(n >= 0 for n in excluded.values()), "missing receipts or trace cutoff overlaps discarded steps")
    total = Counter()
    for usage in observed.values():
        total.update(usage)
    observed["_total"] = dict(total)
    return observed


def _check_bank(path, bank, keep):
    # Some memory-only patches have no edits and do not count in n_*_patches.
    # Check their provenance without importing any later step into the bank.
    if not path.exists():
        _check(not bank.data["hypotheses"], f"missing {path.name}")
        return
    expected = {}
    for item in _read(path)["hypotheses"]:
        occurrences = [r for r in item["occurrences"] if r["step"] <= keep]
        if not occurrences:
            continue
        changes = [r for r in item["mechanism_history"] if r["step"] > keep]
        mechanism = changes[0]["mechanism"] if changes else item["mechanism"]
        expected[item["hypothesis_id"]] = (occurrences, mechanism)
    rebuilt = {item["hypothesis_id"]: (item["occurrences"], item["mechanism"])
               for item in bank.data["hypotheses"]}
    _check(rebuilt == expected, f"inconsistent {path.name} through step {keep}")


_MIGRATION_FIELDS = ("target_model", "optimizer_model", "workers", "analyst_workers")
_GLM_DESTINATIONS = {
    "siliconflow": ("zai-org/GLM-5.3-Flash", "https://api.siliconflow.cn/v1"),
    "scnet": ("GLM-5.3-Flash-Event", "https://api.scnet.cn/api/llm/v1"),
    "apicz": ("z-ai/glm-5.3-flash", "https://apicz.boyuerichdata.com/v1"),
}
_DEEPSEEK_DESTINATIONS = {
    "sensetime": ("deepseek-v4.1-flash-1017", "https://token.sensetime.com/api/v1"),
    "apicz": ("deepseek-v4.1-flash-1017", "https://apicz.boyuerichdata.com/v1"),
    "scnet": ("DeepSeek-V4.1-Flash-1017-Event", "https://api.scnet.cn/api/llm/v1"),
}

_SCNET_ALIASES = {
    "GLM-5.3-Flash-Event": "GLM-5.3-Flash",
    "DeepSeek-V4.1-Flash-1017-Event": "DeepSeek-V4.1-Flash-1017",
}


def _matches_model(channel, actual, expected):
    # Aliases are only for route selection. Both roles must retain the exact requested ID.
    return actual == expected or (channel == "scnet" and actual == _SCNET_ALIASES[expected])


def _channel_migration(old, cfg, channel):
    """Allow only the selected route. Never serialize credentials or arbitrary URLs."""
    from skillopt.model import azure_openai

    source = old.get("target_model")
    # SenseTime and APICZ serve the same DeepSeek ID. Older checkpoints omit URLs.
    source_channels = {name for name, (model, _) in _DEEPSEEK_DESTINATIONS.items()
                       if _matches_model(name, source, model)}
    deepseek = bool(source_channels)
    if deepseek:
        source_channels.discard(channel)
        _check(channel in _DEEPSEEK_DESTINATIONS and bool(source_channels),
               f"unsupported {channel} migration for target_model")
        expected, endpoint = _DEEPSEEK_DESTINATIONS[channel]
    else:
        _check(channel in _GLM_DESTINATIONS, f"unsupported {channel} migration for target_model")
        source_channel = "scnet" if channel == "apicz" else "apicz"
        if channel == "scnet" and (source, cfg.get("target_model")) in (
            ("GLM-5.3-Flash", "GLM-5.3-Flash-Event"),
            ("GLM-5.3-Flash-Event", "GLM-5.3-Flash"),
        ):
            source_channel = "scnet"
        source_channels = {source_channel}
        _check(_matches_model(source_channel, source, _GLM_DESTINATIONS[source_channel][0]),
               f"unsupported {channel} migration for target_model")
        expected, endpoint = _GLM_DESTINATIONS[channel]
    target = cfg.get("target_model")
    _check(_matches_model(channel, target, expected), f"unsupported {channel} migration for target_model")
    for role in ("target", "optimizer"):
        field = f"{role}_model"
        _check(old.get(field) == source and cfg.get(field) == target,
               f"unsupported {channel} migration for {field}")
        # Inspect the resolved client settings: role-specific endpoints can override
        # the shared endpoint and legacy config.json files usually omit both.
        if deepseek:
            deployment = azure_openai.TARGET_DEPLOYMENT if role == "target" else azure_openai.OPTIMIZER_DEPLOYMENT
            _check(deployment == target, f"unexpected {channel} deployment for {role}")
        client = azure_openai._role_config(role)
        _check(cfg.get(f"{role}_backend") == "openai_chat"
               and client["auth_mode"] in ("openai_compatible", "compat", "openai")
               and client["endpoint"].rstrip("/") == endpoint,
               f"expected {channel} OpenAI-compatible endpoint for {role}")
    for name in ("workers", "analyst_workers"):
        _check(all(type(c.get(name)) is int and c[name] > 0 for c in (old, cfg)),
               f"{name} must be a positive integer")
    # A legacy run may have set the source URL only in its environment.
    # Keep the operator's declaration separate from verified runtime settings.
    declared = os.environ.get("SKILLCOME_RESUME_SOURCE_CHANNEL")
    _check(declared is None or declared in source_channels,
           f"expected source channel in {sorted(source_channels)}")
    return {
        "source": {k: old[k] for k in _MIGRATION_FIELDS},
        "declared_source_channel": declared,
        "destination": {k: cfg[k] for k in _MIGRATION_FIELDS},
        "destination_endpoint": endpoint,
    }


class Rollback:
    def __init__(self, output):
        src = os.environ.get("SKILLCOME_RESUME_FROM", "").strip()
        step = os.environ.get("SKILLCOME_RESUME_STEP", "").strip()
        _check(src and step.isdecimal() and int(step) > 0,
               "set both SKILLCOME_RESUME_FROM and SKILLCOME_RESUME_STEP (first step to redo)")
        self.channel = os.environ.get("SKILLCOME_RESUME_CHANNEL")
        _check(self.channel is None or self.channel in _GLM_DESTINATIONS
               or self.channel in _DEEPSEEK_DESTINATIONS,
               "SKILLCOME_RESUME_CHANNEL must be siliconflow, scnet, apicz or sensetime")
        self.keep = int(step) - 1
        self.src = Path(src).expanduser().resolve(strict=True)
        self.dst = Path(output).resolve()
        _check(self.src.is_dir() and self.src != self.dst and self.src not in self.dst.parents
               and self.dst not in self.src.parents, "use a separate output directory")
        if self.dst.exists():
            _check(all(p.is_file() and not p.is_symlink() and p.name in
                       {"commit.txt", "run.log", "split_manifest.json"} for p in self.dst.iterdir()),
                   "use a fresh output directory")
        trace = os.environ.get("LLM_TRACE_DIR")
        if trace:
            _check(Path(trace).resolve() == self.dst / "traces", "use the new output's traces directory")
        self.cache = {}
        self.inherited = {}
        self.scheduler_steps = 0

    def _retain(self, relative):
        path = self.src / relative
        _check(path.is_file() and self.src in path.resolve().parents, f"missing or unsafe {relative}")
        dest = self.dst / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        return path

    def _groups(self, folder, record, sampler, failure, contrast, current):
        step = record["step"]
        key = f"step_{step:04d}:batch_00"
        _, assignment = sampler.select(key)
        _check([assignment] == record["sampling_batches"], f"sampling at step {step}")
        groups = _read(self._retain(folder / "rollout/groups.json"))
        _check(len(groups) == len(assignment["item_ids"])
               and {str(g["group_id"]) for g in groups} == set(assignment["item_ids"]),
               f"group IDs at step {step}")
        sampler.record_groups(key, groups)
        _check(sampler.summary() == record["sampling_summary"], f"sampler state at step {step}")

        # An empty edit list can still carry a hypothesis. Replay raw patches,
        # not merged edits or the most recent (possibly speculative) memory.
        failed = sorted((self.src / folder / "patches").glob("minibatch_fail_*.json"),
                        key=lambda p: (p.stat().st_mtime_ns, p.name))
        mixed = [g for g in groups if g["group_type"] == "mixed"]
        pairs = sorted((self.src / folder / "contrast_patches").glob("group_contrast_*.json"))
        _check(len(failed) >= record["n_failure_patches"] and len(pairs) >= record["n_contrast_patches"],
               f"missing reflection patches at step {step}")
        for path in failed:
            patch = _read(self._retain(path.relative_to(self.src)))
            failure.integrate(patch, group_ids=patch.get("group_ids", []), step=step)
        for path in pairs:
            idx = int(path.stem.rsplit("_", 1)[1])
            _check(idx < len(mixed), f"unknown contrast group at step {step}")
            patch = _read(self._retain(path.relative_to(self.src)))
            contrast.integrate(patch, group_id=str(mixed[idx]["group_id"]), step=step,
                               skill_hash_value=skill_hash(current))

    def _epoch(self, cfg, epoch, cutoff):
        if cfg.get("use_slow_update"):
            cutoff = self._retain(f"slow_update/epoch_{epoch:02d}/slow_result.json")
            slow = _read(cutoff)
            if epoch == 1 and slow["action"] == "inject_placeholder":
                self.current = inject_empty_slow_update_field(self.current)
                self.origin = "slow_update_placeholder_epoch_01"
            elif epoch > 1 and slow["action"] == "force_accept":
                self.current = replace_slow_update_field(self.current, slow["slow_update_content"])
                self.best = replace_slow_update_field(self.best, slow["slow_update_content"])
                self.origin = f"slow_update_epoch_{epoch:02d}"
                if cfg.get("selection_early_stop"):
                    self.inherited[skill_hash(self.current)] = self.score
                else:
                    self.cache[skill_hash(self.current)] = (self.score, 0.0)
            else:
                _check(slow["action"] == "no_content", f"invalid slow update at epoch {epoch}")
            if cfg.get("record_slow_update_variants"):
                folder = Path(f"slow_update_variants/epoch_{epoch:02d}")
                for name in ("current_before.md", "current_after.md", "best_before.md",
                             "best_after.md", "variant_manifest.json"):
                    self._retain(folder / name)
                _check((self.src / folder / "best_after.md").read_text() == self.best,
                       f"best skill after epoch {epoch}")
        if cfg.get("use_meta_skill"):
            cutoff = self._retain(f"meta_skill/epoch_{epoch:02d}/meta_skill_result.json")
            meta = _read(cutoff)
            _check(meta["action"] in ("skip_first_epoch", "no_content") or
                   (meta["action"] == "write_meta_skill" and meta.get("meta_skill_content")),
                   f"invalid meta skill at epoch {epoch}")
        return cutoff

    def prepare(self, cfg, initial, panel, sampler, failure, scheduler):
        old = _read(self.src / "config.json")
        migration = _channel_migration(old, cfg, self.channel) if self.channel else None
        allowed = {"out_root"}
        if migration:
            allowed.update(("target_model", "optimizer_model"))
            if self.channel == "siliconflow":
                allowed.update(("workers", "analyst_workers"))
        if old.get("selection_budget_multiplier", 1) == cfg.get("selection_budget_multiplier", 1):
            allowed.add("selection_budget_multiplier")
        diff = sorted(k for k in old.keys() | cfg.keys() if k not in allowed
                      and not k.endswith("api_key") and old.get(k) != cfg.get(k))
        relocated = diff == ["split_dir"] and _verified_triviaqa_relocation(old, cfg, self.src, self.dst)
        _check(not diff or relocated, f"configuration mismatch: {diff}")
        _check(cfg["env"] in ("searchqa", "bird") and sampler is not None and failure is not None
               and cfg.get("group_dual_memory_enabled") and cfg["accumulation"] == 1
               and cfg["lr_control_mode"] == "fixed" and cfg["skill_update_mode"] == "patch"
               and not cfg.get("train_early_stop") and not cfg.get("steps_per_epoch_schedule")
               and cfg.get("selection_eval_repeats", 1) == 1 and cfg.get("gate_metric", "hard") == "hard"
               and not cfg.get("selection_baseline_results_path"), "unsupported training configuration")
        _check(self.keep <= cfg["total_steps"], "step beyond training plan")
        if not relocated and (self.dst / "split_manifest.json").exists():
            _check(_read(self.dst / "split_manifest.json") == _read(self.src / "split_manifest.json"),
                   "fixed split mismatch")
        _check(self._retain("skills/skill_v0000.md").read_text() == initial, "initial skill changed")
        cutoff = self._retain("selection_eval_baseline/results.jsonl")
        baseline = read_results_jsonl(str(cutoff))
        ids = {str(x["id"]) for x in panel}
        _check(len(ids) == len(panel) and ids == hard_scores(baseline).keys(), "baseline dev IDs")
        self.cache[skill_hash(initial)] = compute_score(baseline)
        self.score = best_score = self.cache[skill_hash(initial)][0]
        self.current = self.best = initial
        self.origin = best_origin = "initial_skill"
        best_step = 0
        contrast = ContrastMemoryBank(str(self.dst / "memory/contrast_hypothesis_bank.json"))
        recorded = _read(self.src / "history.json") if (self.src / "history.json").exists() else []
        history = recorded[:self.keep]
        _check(len(history) == self.keep, "requested step is beyond available history")
        size = cfg["steps_per_epoch"]
        for j, record in enumerate(history, 1):
            folder = Path(f"steps/step_{j:04d}")
            cutoff = self._retain(folder / "step_record.json")
            _check(_read(cutoff) == record, f"history differs from step {j}")
            epoch = (j - 1) // size + 1
            _check(record["step"] == j and record["epoch"] == epoch, f"step index {j}")
            self._groups(folder, record, sampler, failure, contrast, self.current)
            action = record["action"]
            if action != "skip_no_patches":
                _check(action in ("reject", "accept", "accept_new_best", "accept_flat"), f"action at {j}")
                self.scheduler_steps += 1
                _check(record["edit_budget"] == scheduler.get_lr(self.scheduler_steps), f"budget at {j}")
                digest = _read(self._retain(folder / "trajectory_digest.json"))
                _check(digest["step"] == j and digest["action"] == action, f"digest at {j}")
                candidate = self._retain(folder / "candidate_skill.md").read_text()
                key = skill_hash(candidate)
                _check(key == record["candidate_hash"], f"candidate at {j}")
                detail = record.get("selection_early_stop", {})
                if detail.get("source") == "new" or (not detail and key not in self.cache):
                    answers = self._retain(folder / "selection_eval/results.jsonl")
                    observations = read_results_jsonl(str(answers))
                    scores = hard_scores(observations)
                    _check(scores.keys() <= ids and len(scores) == detail.get("n_observed", len(ids)),
                           f"dev panel at step {j}")
                    if detail.get("complete", True):
                        measured = compute_score(observations)
                        _check(len(scores) == len(ids) and all(isclose(m, record[k]) for m, k in
                               zip(measured, ("selection_hard", "selection_soft"))), f"dev score at step {j}")
                    else:
                        _check(sum(scores.values()) == detail["correct_count"] and action == "reject",
                               f"dev prefix at step {j}")
                if record.get("selection_hard") is not None:
                    self.cache[key] = (record["selection_hard"], record["selection_soft"])
                if action != "reject":
                    self.current, self.origin = candidate, f"step_{j:04d}"
                if action == "accept_new_best":
                    self.best, best_origin, best_step = candidate, self.origin, j
            _check(record["best_step"] == best_step and record.get("current_origin", self.origin) == self.origin
                   and record.get("best_origin", best_origin) == best_origin, f"skill lineage at step {j}")
            self.score, best_score = record["current_score"], record["best_score"]
            if j % size == 0 or j == cfg["total_steps"]:
                cutoff = self._epoch(cfg, epoch, cutoff)
            _check(self._retain(f"skills/skill_v{j:04d}.md").read_text() == self.current,
                   f"skill snapshot at step {j}")

        _check_bank(self.src / "memory/failure_hypothesis_bank.json", failure, self.keep)
        _check_bank(self.src / "memory/contrast_hypothesis_bank.json", contrast, self.keep)
        usage_file = self.src / "resume_usage" / f"step_{self.keep:04d}.json"
        if usage_file.is_file():
            self.usage = _read(usage_file)
            method = "checkpoint"
        else:
            _check(not (self.src / "resume.json").exists(), "missing usage checkpoint; use earlier source")
            self.usage = _legacy_usage(self.src, cutoff, recorded[self.keep:])
            method = "legacy_trace"
        _validate_usage(self.usage, history, sum(bool(r.get("agent_ok")) for r in baseline))
        phase = self.src / "phase_token_usage.json"
        if phase.is_file():
            measured = _read(phase)["train_dev"]
            _check(all(self.usage["_total"][k] <= v for k, v in measured.items()), "prefix exceeds train_dev")
            if self.keep == cfg["total_steps"]:
                _check(self.usage["_total"] == measured, "train_dev total mismatch")
        self.info = dict(source=str(self.src), first_redone_step=self.keep + 1, retained_steps=self.keep,
                         scheduler_steps=self.scheduler_steps, retained_train_dev=self.usage["_total"],
                         accounting=method)
        if migration:
            self.info[f"{self.channel}_migration"] = migration
        if method == "legacy_trace":
            self.info["trace_cutoff_file"] = str(cutoff.relative_to(self.src))
            self.info["trace_cutoff_mtime_ns"] = cutoff.stat().st_mtime_ns
        state = dict(last_completed_step=self.keep, current_score=self.score, current_origin=self.origin,
                     best_score=best_score, best_origin=best_origin, best_step=best_step,
                     inherited_gate_scores=self.inherited)
        _write(self.dst / "history.json", history)
        _write(self.dst / "runtime_state.json", state)
        _write(self.dst / "resume.json", self.info)
        (self.dst / "best_skill.md").write_text(self.best, encoding="utf-8")
        return history, state

    def checkpoint(self, step, usage):
        _write(self.dst / "resume_usage" / f"step_{step:04d}.json", _merge_usage(self.usage, usage))

    def combined(self, usage):
        return _merge_usage(self.usage, usage)
