"""Training early stop from paired SearchQA dev observations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrainingStopConfig:
    rho: float = 0.75
    delta: float = 0.5
    k: int = 3
    min_steps: int = 10
    lam: float = 0.6

    def __post_init__(self):
        if not 0 <= self.rho <= 1 or not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("Expected rho in [0, 1] and a finite nonnegative delta")
        if self.k < 1 or self.min_steps < 0 or not 0 < self.lam <= 1:
            raise ValueError("Expected positive patience, nonnegative min_steps, and lambda in (0, 1]")

    @classmethod
    def from_cfg(cls, cfg: dict) -> TrainingStopConfig:
        return cls(
            rho=float(cfg.get("train_early_stop_rho", 0.75)),
            delta=float(cfg.get("train_early_stop_delta", 0.5)),
            k=int(cfg.get("train_early_stop_k", 3)),
            min_steps=int(cfg.get("train_early_stop_min_steps", 10)),
            lam=float(cfg.get("train_early_stop_lambda", 0.6)),
        )

    def threshold_step(self, total_steps: int) -> int:
        return max(self.min_steps, math.ceil(self.rho * total_steps))


@dataclass
class TrainingStopState:
    n_obs: int = 0
    ema: float = 0.0
    cusum: float = 0.0
    flat_steps: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> TrainingStopState:
        state = cls(**value)
        if (state.n_obs < 0 or not 0 <= state.flat_steps <= state.n_obs
                or not math.isfinite(state.cusum) or state.cusum < 0 or not math.isfinite(state.ema)):
            raise ValueError("Invalid saved training early-stop state")
        return state


def observe_step(
    state: TrainingStopState,
    cfg: TrainingStopConfig,
    *,
    step: int,
    total_steps: int,
    candidate_scores: dict[str, int] | None,
    reference_scores: dict[str, int],
) -> dict:
    """Update evidence once per saved step; None denotes a skip or cache hit."""
    if step != state.n_obs + 1 or not 1 <= step <= total_steps:
        raise ValueError(f"Expected the next training step, got {step} after {state.n_obs}")
    d = u = n = 0
    if candidate_scores is not None:
        if not candidate_scores or not candidate_scores.keys() <= reference_scores.keys():
            raise ValueError("Observed candidate IDs must form a nonempty subset of the complete reference")
        for key, score in candidate_scores.items():
            reference = reference_scores[key]
            if score not in (0, 1) or reference not in (0, 1):
                raise ValueError(f"Expected binary dev scores for {key}")
            d += int(score) - int(reference)
            u += int(score != reference)
        n = len(candidate_scores)

    z = d / math.sqrt(u) if u else 0.0
    state.ema = cfg.lam * z + (1 - cfg.lam) * state.ema
    state.cusum = max(0.0, state.cusum + z - cfg.delta)
    state.flat_steps = state.flat_steps + 1 if state.cusum == 0 else 0
    state.n_obs = step
    threshold = cfg.threshold_step(total_steps)
    return {
        "step": step, "planned_steps": total_steps, "threshold_step": threshold,
        "rho": cfg.rho, "delta": cfg.delta, "patience": cfg.k, "min_steps": cfg.min_steps,
        "n": n, "d": d, "u": u, "z": z, "fresh_evaluation": candidate_scores is not None,
        "partial": 0 < n < len(reference_scores), "state": state.to_dict(),
        "stop": threshold <= step < total_steps and state.flat_steps >= cfg.k,
    }
