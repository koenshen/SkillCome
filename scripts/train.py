#!/usr/bin/env python3
"""Launch group-relative skill optimization with dual memory."""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fixed_splits import check_final_test_ids, register_fixed_splits  # noqa: E402
from skillopt.config import flatten_config, load_config  # noqa: E402
from skillopt.engine import ReflACTTrainer  # noqa: E402


ADAPTERS = {
    "bird": "skillopt.envs.bird.adapter:BirdAdapter",
    "alfworld": "skillopt.envs.alfworld.adapter:ALFWorldAdapter",
    "docvqa": "skillopt.envs.docvqa.adapter:DocVQAAdapter",
    "livemathematicianbench": "skillopt.envs.livemathematicianbench.adapter:LiveMathematicianBenchAdapter",
    "officeqa": "skillopt.envs.officeqa.adapter:OfficeQAAdapter",
    "openmath": "skillopt.envs.openmath.adapter:OpenMathAdapter",
    "searchqa": "skillopt.envs.searchqa.adapter:SearchQAAdapter",
    "spreadsheetbench": "skillopt.envs.spreadsheetbench.adapter:SpreadsheetBenchAdapter",
}


QA_BENCHMARKS = {"triviaqa", "hotpotqa"}


def adapter_for(name: str, cfg: dict):
    module_name, class_name = ADAPTERS[name].split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: cfg[k] for k in accepted if k in cfg})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True, choices=sorted(ADAPTERS.keys() | QA_BENCHMARKS))
    p.add_argument("--config", required=True)
    p.add_argument(
        "--optimizer-model",
        default=os.environ.get("OPTIMIZER_MODEL", "DeepSeek-V4-Pro"),
        help="Model that analyzes trajectories and edits the skill.",
    )
    p.add_argument(
        "--target-model",
        required=True,
        help="Frozen model that executes benchmark rollouts.",
    )
    p.add_argument("--split-dir", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--reasoning", default="medium")
    p.add_argument("--data-root", default="")
    p.add_argument("--cfg-options", nargs="*", default=[])
    args = p.parse_args()

    env_name = "searchqa" if args.benchmark in QA_BENCHMARKS else args.benchmark
    structured = load_config(args.config)
    cfg = flatten_config(structured)
    cfg.update(
        {
            "env": env_name,
            "model_backend": "azure_openai",
            "optimizer_model": args.optimizer_model,
            "target_model": args.target_model,
            "optimizer_backend": "openai_chat",
            "target_backend": "openai_chat",
            "reasoning_effort": args.reasoning,
            "split_mode": "split_dir",
            "split_dir": str(Path(args.split_dir).resolve()),
            "out_root": str(Path(args.out_root).resolve()),
            "max_completion_tokens": 16384,
        }
    )
    if args.data_root:
        cfg["data_root"] = str(Path(args.data_root).resolve())
    for item in args.cfg_options:
        key, value = item.split("=", 1)
        if key == "optimizer.selection_budget_multiplier":
            key = "selection_budget_multiplier"
        if value.lower() in {"true", "false"}:
            value = value.lower() == "true"
        else:
            try:
                value = int(value)
            except ValueError:
                pass
        cfg[key] = value
    if ("SKILLCOME_RESUME_FROM" in os.environ or "SKILLCOME_RESUME_STEP" in os.environ
            or os.environ.get("SKILLCOME_RESUME_SILICONFLOW", "0") != "0"):
        # Validate before register_fixed_splits writes anything into out_root.
        from skillopt.engine.resume import Rollback
        Rollback(cfg["out_root"])
    test_ids = None
    if args.benchmark in QA_BENCHMARKS or args.benchmark == "bird":
        cfg["benchmark"] = args.benchmark
        test_ids = register_fixed_splits(
            args.benchmark, Path(cfg["split_dir"]), Path(cfg["out_root"]),
            db_root=Path(cfg["db_root"]) if args.benchmark == "bird" else None,
        )
    adapter = adapter_for(env_name, cfg)
    summary = ReflACTTrainer(cfg, adapter).train()
    if summary is None:
        return 1
    if test_ids is not None and cfg["eval_test"] and cfg["test_env_num"] == 0:
        check_final_test_ids(Path(cfg["out_root"]), test_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
