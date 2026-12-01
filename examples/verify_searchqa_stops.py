"""Small paid wiring check for SkillCome's SearchQA early stopping, without running training or test."""
import argparse
import json
import os
from pathlib import Path

from skillopt.envs.searchqa.adapter import SearchQAAdapter
from skillopt.evaluation.candidate_screen import DevHistory, screen_candidate
from skillopt.evaluation.selection import read_results_jsonl
from skillopt.model import configure_azure_openai, get_token_summary, set_optimizer_deployment, set_target_deployment
from skillopt.optimizer.slow_update import extract_slow_update_field, replace_slow_update_field, run_slow_update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Completed SkillCome reference run")
    parser.add_argument("--out", type=Path, required=True, help="New diagnostic output directory")
    args = parser.parse_args()
    cfg = json.loads((args.source / "config.json").read_text())
    source_sheet = read_results_jsonl(str(args.source / "selection_eval_baseline/results.jsonl"))
    scores = {r["id"]: r for r in source_sheet}
    dev = json.loads((Path(cfg["split_dir"]) / "val/items.json").read_text())
    # Fix a tiny measured gate and exercise the reject branch. No benchmark score is inferred.
    panel = []
    for wanted, n in [(0, 1), (1, 7)]:
        subset = [item for item in dev if scores[item["id"]]["agent_ok"] and scores[item["id"]]["hard"] == wanted]
        if len(subset) < n:
            raise ValueError("Reference sheet does not support the diagnostic panel")
        panel.extend(subset[:n])
    model = os.environ["OPENAI_COMPATIBLE_MODEL"]
    configure_azure_openai(endpoint=os.environ["OPENAI_COMPATIBLE_BASE_URL"],
                           api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"], auth_mode="openai_compatible")
    os.environ["OPENAI_COMPATIBLE_TOKEN_PARAM"] = "max_tokens"
    set_optimizer_deployment(model)
    set_target_deployment(model)
    adapter = SearchQAAdapter(workers=int(os.environ["SKILLOPT_WORKERS"]),
                              max_completion_tokens=int(os.environ["TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"]))
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    history = DevHistory()
    history.observe([scores[item["id"]] for item in panel])
    candidate = "For this diagnostic candidate, always return <answer>verification-token</answer>."
    screen = screen_candidate(adapter=adapter, items=panel, skill_content=candidate, current_score=7/8,
                              history=history, out_dir=args.out / "dev", batch_size=4)
    if not screen.stopped or not all(r["agent_ok"] for r in screen.rows):
        raise RuntimeError("The diagnostic candidate did not produce an error-free early rejection")
    # Use only archived TRAIN trajectories to exercise the real optimizer and update the protected section.
    pair_file = args.source / "slow_update/epoch_02/comparison_pairs.json"
    pairs = json.loads(pair_file.read_text())[:2]
    if not pairs:
        raise ValueError("Missing training evidence for the slow-update check")
    seed = (args.source / "skills/skill_v0000.md").read_text()
    slow = run_slow_update(seed, [], [], [], prev_skill=seed, comparison_pairs=pairs)
    if not slow or not slow.get("slow_update_content"):
        raise RuntimeError("The slow optimizer did not return new guidance")
    final = replace_slow_update_field(seed, slow["slow_update_content"])
    if extract_slow_update_field(final) != slow["slow_update_content"].strip():
        raise RuntimeError("Written guidance does not match the optimizer output")
    (args.out / "verified_skill.md").write_text(final)
    report = dict(model=model, screening=screen.to_record(), slow_update_nonempty=True, usage=get_token_summary())
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
