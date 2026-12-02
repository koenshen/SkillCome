# SkillCome: Group Contrast Skill Optimization with Dual Memory

<p align="center">
  <a href="https://arxiv.org/abs/2609.37128"><img src="https://img.shields.io/badge/arXiv-2609.37128-b31b1b.svg?logo=arxiv&amp;logoColor=white" alt="arXiv:2609.37128" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
</p>

This is the official code repository for our paper
**SkillCome: Group Contrast Skill Optimization with Dual Memory**.

## Overview

SkillCome optimizes reusable natural-language skills from grouped agent
rollouts. Instead of reflecting on trajectories independently, it compares
successful and failed executions of the same task to identify the behavioral
differences that determine success. Two persistent memories carry these
findings across optimization steps.

<p align="center">
  <img src="assets/skillcome_overview.png" width="100%" alt="Overview of SkillCome" />
</p>

## Environment

SkillCome requires Python 3.10 or later. Create an environment and install the
package with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Copy the environment template and configure an OpenAI-compatible endpoint:

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env`. `TARGET_MODEL` and
`OPTIMIZER_MODEL` may be set to different model identifiers.

For ALFWorld, install the optional text-environment dependencies:

```bash
pip install -e '.[alfworld]'
```

## Dataset

Prepared benchmark splits are provided under [`data/`](data/). The table below
describes the released SkillCome configurations rather than the full upstream
corpora.

ALFWorld assets are compressed; extract them once before training or evaluation:

```bash
tar -xzf data/alfworld/alfworld_assets.tar.gz -C data/alfworld
export ALFWORLD_DATA="$PWD/data/alfworld/assets"
```


## Training

The included launcher reproduces the Qwen3.6 SpreadsheetBench SkillCome setup:

```bash
bash examples/train_qwen36_spreadsheetbench.sh
```

The launcher exposes the principal experimental settings as environment
variables, including batch size, number of grouped rollouts, rollout budget,
worker counts, token limit, validation size, and slow-update control. For
example:

```bash
TARGET_MODEL=Qwen3.6-35B-A3B \
OPTIMIZER_MODEL=DeepSeek-V4-Pro \
WORKERS=4 \
ANALYST_WORKERS=4 \
bash examples/train_qwen36_spreadsheetbench.sh
```

Training outputs include the deployable skill and both auditable memories:

```text
outputs/qwen_spreadsheet/best_skill.md
outputs/qwen_spreadsheet/memory/contrast_hypothesis_bank.json
outputs/qwen_spreadsheet/memory/failure_hypothesis_bank.json
```

Benchmark-specific configurations are available in
[`configs/group_method/`](configs/group_method/).

## Evaluation

Evaluate the released Qwen3.6 SpreadsheetBench skill with:

```bash
bash examples/test_qwen36_spreadsheetbench.sh
```

The full test split is used by default. For a quick smoke test:

```bash
TEST_ENV_NUM=5 bash examples/test_qwen36_spreadsheetbench.sh
```

To evaluate another released skill, set `SKILL` and select the matching
benchmark configuration and data paths in the launcher.


## Released Checkpoints

Released skills of Qwen3.8-Flash-Next and Qwen3.6-35B-A3B are under [`checkpoints/`](checkpoints/).


## Acknowledgements

SkillCome builds on the training and evaluation framework of
[SkillOpt](https://github.com/microsoft/SkillOpt) and [SkillOpt-Lite](https://github.com/EvolvingLMMs-Lab/SkillOpt-Lite). We thank the authors and the benchmark creators for releasing their code and data.

## Citation

If you find this repository useful, please cite our paper.

```bibtex
@article{li2026skillcome,
  title={SkillCome: Group Contrast Skill Optimization with Dual Memory},
  author={Li, Haolin and Hong, Feng and Li, Ang and Fu, Chilin and Wu, Weichang and Zhang, Ya and Wang, Yanfeng and Zhang, Xiaolu and Yao, Jiangchao},
  journal={arXiv preprint arXiv:2609.37128},
  year={2026}
}
```


## Fixed SearchQA baseline on CPU

From the repository root, activate a SkillCome environment and export the six
service settings below. Set the API key in the calling shell.

```bash
export OPENAI_COMPATIBLE_BASE_URL='https://tokenhub.sensetime.com/v1'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
# OPENAI_COMPATIBLE_API_KEY must already be exported.
bash examples/train_searchqa_fixed.sh
```

The launcher reads the existing 400/200/1,400 train/dev/test split at
`/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`. The native
coverage schedule runs 40 updates with 10 training questions and eight rollouts
per question. It evaluates the initial and dev-best skills on the test set.
Results are written to a fresh `~/searchqa-original-runs/skillcome_<model>_<timestamp>`
directory (Asia/Shanghai time). Set `PYTHON_BIN`, `SEARCHQA_SPLIT_DIR` or
`SEARCHQA_RUNS_ROOT` to select another interpreter, split location or output
parent directory. The launcher uses the repository’s `.venv/bin/python` if available,
then the active `python` on PATH.

In OpenAI-compatible mode each role's exported output limit takes precedence
over the requested stage limit, including ranking, reflection and full rewrites.
Omit a role's limit when using the ordinary training entry point to retain the
original per-stage budgets.

## Fixed SearchQA run on 2026-12-01 (Asia/Shanghai)

- Runtime commit `baa1464`; CPU output `/mnt/sdd3/xuancheng/searchqa-original-runs/skillcome_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_094843`.
- tmux socket `trivia-evo2-20261126_170926`, session `searchqa-full-skillcome-20261201_094843`.
- This run uses the repository's own uv environment with CPython 3.11.15, openai 3.24.0 and httpx 0.28.1. To reproduce it from the repository root, run `uv venv --python 3.11.15 .venv` and `uv pip install --python .venv/bin/python -e '.[dev]' 'openai==3.24.0' 'httpx==0.28.1'`.
- With the six service settings above exported, the session runs `PYTHONUNBUFFERED=1 bash examples/train_searchqa_fixed.sh`. The fixed split contains 400/200/1,400 tasks and the original coverage schedule yields 40 updates. Both roles use `deepseek-v4.1-flash-1017/huoshan_L/sfc`, output budgets of 131072, and 24 question workers.
- For this fresh run, `phase_token_usage.json` saves training plus development usage before the initial skill test begins; the initial and best skill test deltas are saved after each test completes.

## Fixed SearchQA early-stop modes

The fixed-data launcher accepts one mode. Each run evaluates its initial and final selected skill on the complete held-out test split. The same six service settings, question split, group rollouts, and model budgets apply to every mode.

| Command | Candidate validation | Training |
|---|---|---|
| `bash examples/train_searchqa_fixed.sh full` | Full dev | Full 40 steps (default) |
| `bash examples/train_searchqa_fixed.sh mild` | Hard questions first, batches of four | Full 40 steps |
| `bash examples/train_searchqa_fixed.sh rho075` | Same as mild | May stop from step 30 |
| `bash examples/train_searchqa_fixed.sh rho050` | Same as mild | May stop from step 20 |

Candidate EM must strictly improve on the in-place skill. After each batch of four, the candidate is rejected if its observed correct answers plus all unanswered questions cannot exceed that threshold. A rejected partial sheet reports an upper bound to the optimizer. An accepted candidate has complete EM and F1.

Training compares the current candidate's observed dev answers with the latest fully measured reference. Its paired gain `z` is net improvements divided by the square root of the number of changed verdicts. A skip, cache hit, or zero changed verdicts gives zero. Each saved step updates `cusum = max(0, cusum + z - delta)`. Training may stop after three consecutive zero values once it reaches `max(10, ceil(rho * total_steps))`. Both arms use `delta=0.5`; rho varies between arms. The trainer runs its final slow update at the stopping boundary using training evidence and evaluates the resulting deployed text.

A fresh early-stop directory ends in `_mild`, `_rho075`, or `_rho050`. The root `phase_token_usage.json` separates training plus dev (including final slow-update work) from each held-out evaluation.

The API wiring check uses an eight-question diagnostic panel from a completed SkillCome run and two archived training comparisons for a real slow update. With the same environment exported, run `python -m examples.verify_searchqa_stops --source /path/to/completed-skillcome-run --out /path/to/new-check-directory`. It calls the paid model and keeps the test split closed.

CPU verification on 2026-12-01 at 16:15 (Asia/Shanghai), implementation `37770cb`. The diagnostic candidate answered one of the first four dev questions correctly, so its upper bound was 5/8 against a measured reference of 7/8. The optimizer produced a nonempty slow-update section using two archived training comparisons. All five API calls returned HTTP 200 with `max_tokens=131072` and `finish_reason=stop`. Usage was 5,789 input tokens and 3,568 output tokens. The output is `/mnt/sdd3/xuancheng/skillcome-api-checks/deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_161546_276408_dev_slow`; this check has no held-out test score.

## Fixed TriviaQA and HotpotQA

From this repository on the CPU, export the same six DeepSeek settings as for
fixed SearchQA, including 24 workers and both 131072-token output limits. Examples:

```bash
bash examples/train_fixed.sh triviaqa full
bash examples/train_fixed.sh hotpotqa mild
bash examples/train_fixed.sh triviaqa rho075
bash examples/train_fixed.sh hotpotqa rho050
```

Both benchmarks accept all four modes. Each has its own initial skill, run
directory and pinned train/dev/test files (1,600/200/1,000). SkillCome uses its
own single-turn QA adapter, original document order, 6,000-character context
limit, normalized multi-reference EM and token F1. HotpotQA scores the answer.
Training covers 10 question IDs per update, with 8 rollouts per ID: 160 steps in
four epochs. `mild` screens candidates in blocks of 4 dev IDs; `rho075` and
`rho050` also allow training to stop from steps 120 and 80. Testing scores the
initial and dev-best skills after training. Both test results must contain all
1,000 unique IDs.

The fixed split defaults to `/mnt/sdd3/xuancheng/code/github/SkillOpt/data/<benchmark>_split`.
Use `SKILLCOME_SPLIT_DIR` for an identical copy or `SKILLCOME_RUNS_ROOT` for another
output parent. Full runs use a fresh model- and timestamp-labelled directory
under `~/<benchmark>-original-runs/`. Each contains the code revision,
`split_manifest.json`, effective `config.json`, training history, initial
and final test answers in `test_eval_baseline/` and `test_eval/`, and the
training-plus-dev LLM usage in `phase_token_usage.json`.

## Fixed BIRD

From this SkillCome checkout, use the same DeepSeek configuration as the fixed
QA runs (24 workers and 131072-token limits). All four commands train the
original group-relative method with dual memory and epoch-end slow updates:

```bash
bash examples/train_fixed.sh bird full
bash examples/train_fixed.sh bird mild
bash examples/train_fixed.sh bird rho075
bash examples/train_fixed.sh bird rho050
```

SkillCome reads the fixed BIRD files (834 train, 200 dev, 500 test) and opens
the 11 reference SQLite databases read-only. To use a relocated copy, set
`SKILLCOME_SPLIT_DIR` and `BIRD_DB_ROOT`. The model sees the stored BIRD user
prompt and current skill. Predictions and reference queries share a 30-second
execution deadline. Equal sets of result rows score EX=1. Group reflection and
slow updates have the sampled SQL answers and their execution outcomes as training evidence.

The full budget is 84 updates in four epochs. SkillCome samples ten question
IDs per update and requests eight answers per ID. Dev screening in the three
early-stop modes uses single-pass EX, a strict improvement gate, and batches of
four distinct IDs. The training stop can trigger from step 63 or 42 in the
two aggressive modes. After training, both the initial skill and the dev-best
skill answer the fixed 500-question test. Results under `~/bird-original-runs/`
include `test_eval_baseline/results.jsonl`, `test_eval/results.jsonl`,
`summary.json` (baseline_test_ex and test_ex), and `phase_token_usage.json`
(separate training/dev and test LLM tokens).
