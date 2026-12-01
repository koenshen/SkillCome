"""SkillCome's observed validation history and rejection certificates."""
from __future__ import annotations

from pathlib import Path

from skillopt.evaluation.candidate_screen import DevHistory, hard_scores, screen_candidate
from skillopt.evaluation.selection import read_results_jsonl
from skillopt.utils import compute_score


class SelectionEvidence:
    def __init__(self, items, baseline_path, seed_hash):
        self.items = items
        self.ids = {str(item["id"]) for item in items}
        rows = read_results_jsonl(str(baseline_path))
        baseline = hard_scores(rows)
        if not self.ids or len(self.ids) != len(items) or self.ids != baseline.keys():
            raise ValueError("Initial dev answers must match the fixed dev panel exactly")
        self.history = DevHistory()
        self.history.observe(rows)
        self.full_sheets = {seed_hash: baseline}
        self.reference_hash = seed_hash
        self.baseline_scores = compute_score(rows)
        self.certificates = {}

    def _remember(self, key, rows, detail):
        scores = hard_scores(rows)
        if not scores or not scores.keys() <= self.ids or len(scores) != detail["n_observed"]:
            raise ValueError("Invalid observed dev prefix")
        if detail["complete"]:
            if scores.keys() != self.ids:
                raise ValueError("Incomplete dev sheet recorded as complete")
            self.full_sheets[key] = scores
        else:
            self.certificates[key] = detail
        self.history.observe(rows)
        return scores

    def restore(self, record, root):
        detail = record.get("selection_early_stop")
        if detail is None:
            if record["action"] not in ("skip_no_patches", "skip_no_rewrite"):
                raise ValueError("Missing dev screening record on resume")
            return
        key = record["candidate_hash"]
        if detail["source"] == "new":
            path = Path(root) / "steps" / f"step_{record['step']:04d}" / "selection_eval" / "results.jsonl"
            self._remember(key, read_results_jsonl(str(path)), detail)
        if record["action"] in ("accept", "accept_new_best"):
            self.set_reference(key)

    def set_reference(self, key):
        if key not in self.full_sheets:
            raise ValueError("An accepted candidate must have a full measured dev sheet")
        self.reference_hash = key

    def assess(self, *, adapter, skill, key, threshold, exact_cache, inherited, folder, batch_size):
        """Return hard, soft, fresh observations, provenance, and optional inexact feedback."""
        if key in exact_cache:
            hard, soft = exact_cache[key]
            return hard, soft, None, {"source": "exact_cache", "complete": True, "new_items": 0}, None
        if key in inherited and inherited[key] <= threshold:
            # Native slow updates inherit the incumbent score without answering the dev set.
            score = inherited[key]
            return None, None, None, {"source": "inherited", "inherited_score": score, "new_items": 0}, (
                f"{score:.4f} (inherited; no new dev evaluation)"
            )
        previous = self.certificates.get(key)
        if previous is not None and previous["upper_bound"] <= threshold:
            detail = dict(previous, source="bound_cache", new_items=0)
            return None, None, None, detail, self._bound_feedback(detail)
        result = screen_candidate(adapter=adapter, items=self.items, skill_content=skill,
                                  current_score=threshold, history=self.history, out_dir=folder, batch_size=batch_size)
        detail = dict(result.to_record(), source="new", new_items=result.n_observed)
        scores = self._remember(key, result.rows, detail)
        if result.complete:
            exact_cache[key] = (result.hard, result.soft)
        return result.hard, result.soft, scores, detail, None if result.complete else self._bound_feedback(detail)

    @staticmethod
    def _bound_feedback(detail):
        return (f"<= {detail['upper_count']}/{detail['n_total']} "
                f"(upper bound, {detail['n_observed']} dev items answered)")
