"""Run independent repeat waves on a single bounded pool of solver workers."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

from skillopt.model.sensetime_quota import SenseTimeQuotaExhausted


@contextmanager
def shared_workers(adapter):
    """Let late requests occupy their original slot until they actually return."""
    if getattr(adapter, "_rollout_executor", None) is not None:
        yield
        return

    if not getattr(adapter, "supports_shared_rollouts", False):
        raise ValueError("Parallel rollouts require a SearchQA or BIRD adapter")
    pool = ThreadPoolExecutor(max_workers=adapter.workers, thread_name_prefix="solver")
    adapter._rollout_executor = pool
    quota_exhausted = False
    try:
        yield
    except SenseTimeQuotaExhausted:
        quota_exhausted = True
        raise
    finally:
        del adapter._rollout_executor
        pool.shutdown(wait=quota_exhausted, cancel_futures=True)


def parallel_repeats(adapter, env_manager, skill, out_dir, repeats, use_eval_feedback):
    """Only the coordinators overlap. Each wave still owns its files and timers."""
    def wave(index):
        folder = os.path.join(out_dir, f"repeat_{index:02d}")
        print(f"      [group rollout] repeat={index + 1}/{repeats} out={folder}", flush=True)
        return adapter.rollout(env_manager, skill, folder, use_eval_feedback=use_eval_feedback)

    with shared_workers(adapter):
        # First appearance determines group order, including sequential contrast.
        first = wave(0)
        results = {0: first}
        if repeats > 1:
            # Coordinators wait for their own batch. Never run them on the solver
            # pool: doing so would deadlock when there are fewer slots than waves.
            with ThreadPoolExecutor(max_workers=min(repeats - 1, adapter.workers),
                                    thread_name_prefix="repeat") as coordinators:
                futures = {coordinators.submit(wave, j): j for j in range(1, repeats)}
                for future in as_completed(futures):
                    results[futures[future]] = future.result()

    # Concatenate in the same order as the serial loop, never in arrival order.
    return [results[j] for j in range(repeats)]
