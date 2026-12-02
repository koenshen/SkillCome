"""Identity and test-coverage checks for the fixed benchmark runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "data/fixed_manifests"


def register_fixed_splits(benchmark: str, split_dir: Path, out_root: Path) -> set[str]:
    reference = json.loads((MANIFEST_DIR / f"{benchmark}.json").read_text())
    test_ids: set[str] = set()
    for part in ("train", "val", "test"):
        path = split_dir / part / "items.json"
        data = path.read_bytes()
        expected = reference[part]
        if hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"{benchmark} {part} differs from the fixed split: {path}")
        rows = json.loads(data)
        ids = {str(row["id"]) for row in rows}
        if len(ids) != len(rows) or len(ids) != expected["count"]:
            raise ValueError(f"Unexpected count or duplicate IDs in {path}")
        if part == "test":
            test_ids = ids

    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "split_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["benchmark"] != benchmark or previous["splits"] != reference:
            raise ValueError(f"Output belongs to another benchmark or fixed split: {out_root}")
    elif (out_root / "config.json").exists():
        raise ValueError(f"Cannot resume a run with unknown benchmark identity: {out_root}")
    else:
        saved = {"benchmark": benchmark, "split_dir": str(split_dir.resolve()), "splits": reference}
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(saved, indent=2) + "\n")
        temp.replace(manifest)
    return test_ids


def check_final_test_ids(out_root: Path, test_ids: set[str]) -> None:
    for stage in ("test_eval_baseline", "test_eval"):
        path = out_root / stage / "results.jsonl"
        with path.open() as answers:
            ids = [str(json.loads(row)["id"]) for row in answers]
        if len(ids) != len(test_ids) or set(ids) != test_ids:
            raise ValueError(f"{stage} did not cover the {len(test_ids)} fixed test IDs exactly once")
