#!/usr/bin/env bash
# Train SkillCome and evaluate the initial and best skills on a fixed benchmark.
set -euo pipefail
umask 077

benchmark=${1:-}
mode=${2:-full}
if [[ $# -gt 2 || ! $benchmark =~ ^(searchqa|triviaqa|hotpotqa|bird)$ || ! $mode =~ ^(full|mild|rho075|rho050|fixed_random|rts025)$ ]]; then
  echo "Usage: $0 {searchqa|triviaqa|hotpotqa|bird} [full|mild|rho075|rho050|fixed_random|rts025]" >&2
  exit 2
fi

: "${OPENAI_COMPATIBLE_BASE_URL:?Set OPENAI_COMPATIBLE_BASE_URL}"
: "${OPENAI_COMPATIBLE_API_KEY:?Set OPENAI_COMPATIBLE_API_KEY}"
: "${OPENAI_COMPATIBLE_MODEL:?Set OPENAI_COMPATIBLE_MODEL}"
: "${OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS:?Set OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS}"
: "${TARGET_OPENAI_COMPATIBLE_MAX_TOKENS:?Set TARGET_OPENAI_COMPATIBLE_MAX_TOKENS}"
: "${SKILLOPT_WORKERS:?Set SKILLOPT_WORKERS}"
for var in OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS TARGET_OPENAI_COMPATIBLE_MAX_TOKENS SKILLOPT_WORKERS; do
  [[ ${!var} =~ ^[1-9][0-9]*$ ]] || { echo "$var must be a positive integer" >&2; exit 2; }
done

if [[ -n ${SKILLCOME_SEED:-} && ! $SKILLCOME_SEED =~ ^[0-9]+$ ]]; then
  echo "SKILLCOME_SEED must be a nonnegative integer" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${PYTHON_BIN:-.venv/bin/python}"
if [[ -z ${PYTHON_BIN:-} && ! -x .venv/bin/python ]]; then
  py=python
fi
command -v "$py" >/dev/null || { echo "Python interpreter not found: $py" >&2; exit 1; }
split="${SKILLCOME_SPLIT_DIR:-/mnt/sdd3/xuancheng/code/github/SkillOpt/data/${benchmark}_split}"
runs="${SKILLCOME_RUNS_ROOT:-$HOME/${benchmark}-original-runs}"
if [[ $benchmark == searchqa ]]; then
  split="${SEARCHQA_SPLIT_DIR:-$split}"
  runs="${SEARCHQA_RUNS_ROOT:-$runs}"
fi
for part in train val test; do
  [[ -r "$split/$part/items.json" ]] || { echo "Missing $split/$part/items.json" >&2; exit 1; }
done

export AZURE_OPENAI_AUTH_MODE=openai_compatible
export AZURE_OPENAI_ENDPOINT="$OPENAI_COMPATIBLE_BASE_URL"
export AZURE_OPENAI_API_KEY="$OPENAI_COMPATIBLE_API_KEY"
for role in OPTIMIZER TARGET; do
  export "${role}_AZURE_OPENAI_AUTH_MODE=$AZURE_OPENAI_AUTH_MODE"
  export "${role}_AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT"
  export "${role}_AZURE_OPENAI_API_KEY=$AZURE_OPENAI_API_KEY"
done
export OPENAI_COMPATIBLE_TOKEN_PARAM=max_tokens

tag=$(printf '%s' "$OPENAI_COMPATIBLE_MODEL" | LC_ALL=C tr -c 'A-Za-z0-9_.-' '-')
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
out="$runs/skillcome_${tag}_${stamp}"
if [[ $mode != full ]]; then
  out="${out}_${mode}"
fi
mkdir -p "$runs"
mkdir "$out"
git rev-parse HEAD > "$out/code_revision.txt"
echo "$benchmark output: $out"
options=("workers=$SKILLOPT_WORKERS"
         "max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"
         "rewrite_max_completion_tokens=$OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS")
if [[ $benchmark == searchqa ]]; then
  options+=(train_size=400)
elif [[ $benchmark == bird && -n ${BIRD_DB_ROOT:-} ]]; then
  options+=("db_root=$BIRD_DB_ROOT")
fi
if [[ $mode != full ]]; then
  options+=(selection_early_stop=true selection_early_stop_batch=4)
fi
if [[ -n ${SKILLCOME_SEED:-} ]]; then
  options+=("seed=$SKILLCOME_SEED")
fi
case "$mode" in
  rts025)
    # The legacy fixed_random mode still rounds each individual batch up.
    options+=(sampling_mode=fixed_random fixed_keep_ratio=0.25 fixed_budget=cumulative train_early_stop=false)
    ;;
  fixed_random)
    options+=(sampling_mode=fixed_random "fixed_keep_ratio=${SKILLCOME_FIXED_KEEP_RATIO:-0.5}" train_early_stop=false)
    ;;
  rho075) options+=(train_early_stop=true train_early_stop_rho=0.75) ;;
  rho050) options+=(train_early_stop=true train_early_stop_rho=0.5) ;;
esac
exec "$py" -u scripts/train.py \
  --benchmark "$benchmark" --config "configs/group_method/$benchmark.yaml" \
  --split-dir "$split" --out-root "$out" \
  --target-model "$OPENAI_COMPATIBLE_MODEL" --optimizer-model "$OPENAI_COMPATIBLE_MODEL" \
  --reasoning '' --cfg-options "${options[@]}"
