"""Candidate validation with a strict binary-score gate and evidence-based ordering."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from skillopt.utils import compute_score


def hard_scores(rows: list[dict]) -> dict[str, int]:
    """A scored failure has a hard score of zero; a missing observation has no score."""
    scores = {}
    for row in rows:
        key = str(row["id"])
        hard = row["hard"]
        if key in scores or hard not in (0, 1):
            raise ValueError(f"Duplicate ID or invalid binary hard score for {key}")
        scores[key] = int(hard)
    return scores


class DevHistory:
    def __init__(self):
        self.counts: dict[str, tuple[int, int]] = {}
        self._panel_ids: frozenset[str] | None = None

    def observe(self, rows: list[dict]) -> None:
        """Call once per new evaluation, using only the actually answered prefix."""
        scores = hard_scores(rows)
        if self._panel_ids is not None and not scores.keys() <= self._panel_ids:
            raise ValueError("Unexpected IDs in dev observations")
        for key, hard in scores.items():
            correct, seen = self.counts.get(key, (0, 0))
            self.counts[key] = (correct + hard, seen + 1)

    def order(self, items: list[dict]) -> list[dict]:
        ids = frozenset(str(item["id"]) for item in items)
        if not ids or len(ids) != len(items):
            raise ValueError("Expected a nonempty dev panel with unique IDs")
        if not self.counts.keys() <= ids or (self._panel_ids is not None and ids != self._panel_ids):
            raise ValueError("Dev panel differs from the one used to build difficulty history")
        self._panel_ids = ids

        def success_rate(item):
            correct, seen = self.counts.get(str(item["id"]), (0, 1))
            return correct / seen

        return sorted(items, key=success_rate)


@dataclass
class ScreenResult:
    rows: list[dict]
    n_total: int
    cutoff_count: int
    correct_count: int
    hard: float | None
    soft: float | None

    @property
    def n_observed(self) -> int:
        return len(self.rows)

    @property
    def complete(self) -> bool:
        return self.n_observed == self.n_total

    @property
    def stopped(self) -> bool:
        return not self.complete

    @property
    def upper_count(self) -> int:
        return self.correct_count + self.n_total - self.n_observed

    @property
    def upper_bound(self) -> float:
        return self.upper_count / self.n_total

    def to_record(self) -> dict:
        return {
            "complete": self.complete, "stopped": self.stopped,
            "n_total": self.n_total, "n_observed": self.n_observed,
            "correct_count": self.correct_count, "cutoff_count": self.cutoff_count,
            "upper_count": self.upper_count, "upper_bound": self.upper_bound,
            "hard": self.hard, "soft": self.soft,
        }


def _write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_completed_rows(folder: Path, ids: list[str]) -> list[dict]:
    """Recover the adapter's flushed rows and repair only a torn final JSONL record."""
    path = folder / "results.jsonl"
    if not path.exists():
        return []
    prior = []
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                stream.truncate(start)
                break
            prior.append(row)
            if not line.endswith(b"\n"):
                stream.write(b"\n")
    if not hard_scores(prior).keys() <= set(ids):
        raise ValueError(f"Unexpected previous answers in {folder}")
    return prior


def screen_candidate(*, adapter, items: list[dict], skill_content: str, current_score: float,
                     history: DevHistory, out_dir: str | Path, batch_size: int = 4) -> ScreenResult:
    """Return an exact score on a full sheet or a rejection certificate on a partial one.

    This function does not change difficulty history. The caller incorporates rows
    after the candidate is recorded and never incorporates cache hits twice.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Dev screening batch size must be a positive integer")
    if not math.isfinite(current_score) or not 0 <= current_score <= 1:
        raise ValueError("Dev screening needs a fully measured strict hard-score threshold")
    ordered = history.order(items)
    n = len(items)
    cutoff = round(current_score * n)
    if not math.isclose(cutoff / n, current_score, rel_tol=0, abs_tol=1e-12):
        raise ValueError("The threshold must be a hard EM or EX average from this validation panel")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "screen_inputs.json"
    signature = {
        "skill_sha256": hashlib.sha256(skill_content.encode()).hexdigest(),
        "dev_sha256": hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "order": [str(item["id"]) for item in ordered],
        "cutoff_count": cutoff, "batch_size": batch_size,
    }
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError(f"Cannot resume a screen with different inputs in {root}")
    else:
        if (root / "batches").exists() or (root / "results.jsonl").exists():
            raise ValueError(f"Unidentified earlier evaluation in {root}")
        _write_json(manifest, signature)

    rows = []
    batches = []
    correct = 0
    for offset in range(0, n, batch_size):
        batch = ordered[offset:offset + batch_size]
        ids = [str(item["id"]) for item in batch]
        folder = root / "batches" / f"{offset // batch_size + 1:04d}"
        # The native adapter resumes each batch in its own predictions/results directory.
        answers = read_completed_rows(folder, ids)
        if len(answers) != len(batch):
            answers = adapter.rollout(batch, skill_content, str(folder))
        scores = hard_scores(answers)
        if set(scores) != set(ids):
            raise ValueError(f"Missing or unexpected dev answers in {folder}")
        if any(not math.isfinite(row["soft"]) or not 0 <= row["soft"] <= 1 for row in answers):
            raise ValueError(f"Invalid validation soft score in {folder}")
        by_id = {str(row["id"]): row for row in answers}
        rows.extend(by_id[key] for key in ids)
        correct += sum(scores.values())
        upper = correct + n - len(rows)
        batches.append({"n_observed": len(rows), "correct_count": correct, "upper_count": upper})
        if upper <= cutoff:
            break

    hard = soft = None
    if len(rows) == n:
        by_id = {str(row["id"]): row for row in rows}
        hard, soft = compute_score([by_id[str(item["id"])] for item in items])
    result = ScreenResult(rows, n, cutoff, correct, hard, soft)
    temp = root / "results.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(root / "results.jsonl")
    _write_json(root / "screen.json", {**result.to_record(), "batches": batches})
    return result
