# SkillCome · SearchQA、TriviaQA 与 BIRD

> [!WARNING]
> **统一数据划分要求**
>
> 所有对照实验必须使用 SkillOpt 的固定数据划分，确保题目 ID、顺序和内容一致。
>
> | Benchmark | Train | Val (Dev) | Test |
> |---|---:|---:|---:|
> | SearchQA | 400 | 200 | 1,400 |
> | TriviaQA | 1,600 | 200 | 1,000 |
> | BIRD | 834 | 200 | 500 |
>
> **禁止使用本仓库的 `data/searchqa/split/` 进行对照实验。** 该目录保留了原始版本的划分（200 / 200 / 1,400），题目与当前对照实验不同。
>
> 请按下方实验命令运行，从 `SkillOpt/data/` 下的 `searchqa_split/`、`triviaqa_split/` 和 `bird_split/` 读取对应数据。

从每题的多次作答中比较成功与失败，更新 skill。训练结束后，在同一套 test 上评估初始 skill 和 dev 选出的最佳 skill。

## 1. 通用配置与特殊设置

在本机执行 `ssh cpu`，下列命令按顺序在同一个 Bash 终端中运行。使用 CPU 仓库内已配置的 `.venv/bin/python`（CPU 上为 Python 3.11.15）。只读取 `SkillOpt/data` 中已准备好的固定数据，各阶段均使用本仓库的实现。

| 任务参数 | Train / Dev / Test | 总步数 | Test 指标 |
|---|---|---:|---|
| `searchqa` | 400 / 200 / 1,400 | 40 | EM、F1 |
| `triviaqa` | 1,600 / 200 / 1,000 | 160 | EM、F1 |
| `bird` | 834 / 200 / 500 | 84 | EX |

| 策略参数 | 每步训练取题 | Dev |
|---|---|---|
| `full` | 原版，每步 10 题 | 完整验证 |
| `esv` | 全量 | ESV，每 4 题检查一次能否提前拒绝 |
| `rts025` | 严格 25%，按累计预算交替取 2、3 题 | ESV，每 4 题检查一次能否提前拒绝 |
| `rts050` | 固定 50%，每步 5 题 | 同上 |

- 每道入选题计划生成 8 次作答。四种策略都保留原有更新步数，关闭整段训练早停。BIRD 最后一批补齐至 10 个位置。
- 训练种子依次用 `42`、`43`、`44`。同一轮对照用相同的 `seed`，固定数据划分不变。4 个 epoch 合起来覆盖一次完整训练题单，RTS 在各批次中取子集。
- `SKILLOPT_WORKERS=24` 同时设置答题和反思并发。BIRD 通过 `--cfg-options sql_timeout=300` 覆盖默认的 30 秒。

## 2. 选择模型并输入密钥

`OPENAI_COMPATIBLE_MODEL` 可选 `deepseek-v4.1-flash-1017` 或 `z-ai/glm-5.3-flash`。两个角色的输出上限均为 131,072 tokens。

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
export OPENAI_COMPATIBLE_MODEL="deepseek-v4.1-flash-1017"
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
TRACE=1
```

输入聊天网关密钥，输入时不回显。

```bash
read -rsp 'LLM API key: ' OPENAI_COMPATIBLE_API_KEY; echo; export OPENAI_COMPATIBLE_API_KEY
```

Trace 可选，使用上述网关时建议开启。`TRACE=1` 让下方函数为每组单独设置 `LLM_TRACE_DIR`，设为 `TRACE=0` 可关闭。Trace 包括输入、回答和接口实际返回的推理内容与 token 用量，分享前请检查敏感信息。

## 3. 定义启动命令

在当前终端复制一次下方代码。它只定义 `run_skillcome`，第 4 步才会启动实验。直接调用 [scripts/train.py](scripts/train.py)，同时覆盖反思并发、BIRD 超时和输出目录。启动前检查三个数据文件是否存在，TriviaQA 和 BIRD 在训练入口另行核对固定清单。

<details>
<summary>展开并复制 run_skillcome 的 Bash 定义</summary>

```bash
run_skillcome() (
  BENCH=${1:-} ARM=${2:-} SEED=${3:-}
  [[ ( $# == 3 || $# == 4 ) && $SEED =~ ^(42|43|44)$ ]] || { echo "用法：run_skillcome 任务 策略 42|43|44 [选择倍率]"; exit 1; }
  case "$BENCH" in
    searchqa) SIZE=400 ;;
    triviaqa) SIZE=1600 ;;
    bird) SIZE=834 ;;
    *) echo "任务可选 searchqa、triviaqa、bird"; exit 1 ;;
  esac
  case "$ARM" in
    full)   OPTS=(selection_early_stop=false sampling_mode=all) ;;
    esv)    OPTS=(selection_early_stop=true sampling_mode=all) ;;
    rts025) OPTS=(selection_early_stop=true sampling_mode=fixed_random fixed_keep_ratio=0.25 fixed_budget=cumulative) ;;
    rts050) OPTS=(selection_early_stop=true sampling_mode=fixed_random fixed_keep_ratio=0.5) ;;
    *) echo "策略可选 full、esv、rts025、rts050"; exit 1 ;;
  esac
  if [[ $# == 4 ]]; then
    [[ $4 =~ ^[1-9][0-9]*$ ]] || { echo "选择倍率须为正整数"; exit 1; }
    OPTS+=("selection_budget_multiplier=$4")
    ARM="${ARM}_selx$4"
  fi
  : "${OPENAI_COMPATIBLE_API_KEY:?请先输入聊天网关密钥}"
  : "${OPENAI_COMPATIBLE_MODEL:?请先执行第 2 节的配置命令}"
  ROOT="${SKILLCOME_CODE_ROOT:-/mnt/sdd3/xuancheng/code/github}"
  REPO="$ROOT/SkillCome"
  SPLIT="${SKILLCOME_SPLIT_DIR:-$ROOT/SkillOpt/data/${BENCH}_split}"
  PY="$REPO/.venv/bin/python"
  cd "$REPO" || exit 1
  [[ -x "$PY" ]] || { echo "找不到 $PY"; exit 1; }
  for part in train val test; do
    [[ -r "$SPLIT/$part/items.json" ]] || { echo "缺少 $SPLIT/$part/items.json"; exit 1; }
  done
  if [[ $BENCH == bird ]]; then
    OPTS+=("db_root=${SKILLCOME_BIRD_DB_ROOT:-$ROOT/bird-text-to-sql-260820/data_dev/dev_databases}" sql_timeout=300)
  fi

  # 与 examples/train_fixed.sh 使用相同的 OpenAI 兼容协议映射。
  export AZURE_OPENAI_AUTH_MODE=openai_compatible
  export AZURE_OPENAI_ENDPOINT="$OPENAI_COMPATIBLE_BASE_URL"
  export AZURE_OPENAI_API_KEY="$OPENAI_COMPATIBLE_API_KEY"
  for role in OPTIMIZER TARGET; do
    export "${role}_AZURE_OPENAI_AUTH_MODE=$AZURE_OPENAI_AUTH_MODE"
    export "${role}_AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT"
    export "${role}_AZURE_OPENAI_API_KEY=$AZURE_OPENAI_API_KEY"
  done
  export OPENAI_COMPATIBLE_TOKEN_PARAM=max_tokens
  unset OPENAI_COMPATIBLE_DISABLE_THINKING

  MODEL_TAG="${OPENAI_COMPATIBLE_MODEL//\//-}"
  STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  RUNS="${SKILLCOME_RUNS_ROOT:-/mnt/sdd3/xuancheng/${BENCH}-original-runs}"
  NAME="skillcome_${BENCH}_${MODEL_TAG}_w${SKILLOPT_WORKERS}_seed$SEED"
  if [[ $BENCH == bird ]]; then NAME="${NAME}_sql300"; fi
  NAME="${NAME}_${STAMP}_$ARM"
  RESULT_DIR="$RUNS/$NAME"
  SESSION="skillcome-${BENCH}-${MODEL_TAG//./-}-${STAMP}-s${SEED}-$ARM"
  mkdir -p "$RUNS" && mkdir -m 700 "$RESULT_DIR" || exit 1
  git rev-parse HEAD > "$RESULT_DIR/commit.txt" || exit 1
  unset LLM_TRACE_DIR
  if [[ ${TRACE:-0} == 1 ]]; then export LLM_TRACE_DIR="$RESULT_DIR/traces"; fi

  cmd=("$PY" -Bu scripts/train.py --benchmark "$BENCH" --config "configs/group_method/$BENCH.yaml"
    --split-dir "$SPLIT" --out-root "$RESULT_DIR"
    --target-model "$OPENAI_COMPATIBLE_MODEL" --optimizer-model "$OPENAI_COMPATIBLE_MODEL"
    --reasoning '' --cfg-options "seed=$SEED" "train_size=$SIZE" batch_size=10 num_epochs=4
    "workers=$SKILLOPT_WORKERS" "analyst_workers=$SKILLOPT_WORKERS"
    "max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"
    "rewrite_max_completion_tokens=$OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS"
    "selection_early_stop_batch=${SKILLCOME_DEV_BATCH:-4}" train_early_stop=false eval_test=true test_env_num=0 "${OPTS[@]}")
  tmux -L "$SESSION" new-session -d -s "$SESSION" -c "$REPO" bash -c '
    out=$1
    shift
    "$@" > "$out/run.log" 2>&1
    rc=$?
    echo "$rc" > "$out/exit.code"
    exit "$rc"
  ' _ "$RESULT_DIR" "${cmd[@]}" || exit 1
  printf '结果目录  %s\n日志  tail -f %s/run.log\n会话  tmux -L %s attach -t %s\n' \
    "$RESULT_DIR" "$RESULT_DIR" "$SESSION" "$SESSION"
)
```

</details>

## 4. 启动一组并核对结果

格式为 `run_skillcome 任务 策略 训练种子`。下面一行只启动一个独立的 tmux 会话，训练结束后自动评测 test。

```bash
run_skillcome searchqa full 42
```

例如，用同一训练种子跑两种采样率，分别执行 `run_skillcome searchqa rts025 42` 和 `run_skillcome searchqa rts050 42`。换任务与种子的示例为 `run_skillcome bird rts025 43`。

记下打印的结果目录。`commit.txt` 记录代码版本，`run.log` 记录进度。`exit.code` 为 `0` 时再核对测试题数和指标。启用 Trace 后，答题和优化调用分别保存在 `traces/target.jsonl` 和 `traces/optimizer.jsonl`。

| 相对结果目录的路径 | 内容 |
|---|---|
| `summary.json`、`history.json` | QA 的 `test_hard` 与 `test_soft` 分别对应 EM 和 F1，BIRD 使用 `test_ex`。逐步记录见 `history.json` |
| `phase_token_usage.json` | `train_dev` 为训练与验证用量，前测和后测分别记录 |
| `test_eval_baseline/results.jsonl` | 初始 skill 的逐题结果 |
| `test_eval/results.jsonl` | 最佳 skill 的逐题结果 |

### 4.1 可选：只扩大编辑选择预算

第 3 节的函数可接收第四个参数，省略或填 `1` 沿用原预算。以下两组均启用 ESV，一组保留 25% 训练样本，另一组使用全部训练样本。`full` 仍表示全量训练和完整验证。

```bash
run_skillcome searchqa rts025 42 4
run_skillcome searchqa esv 42 4
```

直接调用 `scripts/train.py` 时，在 `--cfg-options` 后追加 `selection_budget_multiplier=4`。YAML 中对应 `optimizer.selection_budget_multiplier`。倍率须为正整数，放大时使用固定、非自主的调度方式。

倍率在调度取整前作用于选择上限。默认余弦调度从 4 降到 2，2×、4×、8× 分别为 8→4、16→8、32→16。普通反思每个小批次和对比反思每个混合组仍各自最多生成 4 条建议。不同倍率使用独立结果目录，续跑时保持倍率一致。可在 `history.json` 中核对每次选择的 `edit_budget`、`n_edits_merged` 和 `n_edits_ranked`。

## 5. 可选：从指定训练步恢复

默认不设置这两个变量，普通训练和原有的同目录重启流程保持不变。要重做某一步，请先确认原进程已经停止，再用第 3 节的函数启动到独立的新目录。以下示例保留第 1–33 步，从第 34 步的第一轮采样开始，跑满 84 步后自动评测 test。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=34
  TRACE=1
  run_skillcome bird full 42
)
```

- 步号从 1 开始，以**首次受影响的步骤**为准。若只需重新测 test，可用总步数加一。若上一轮末尾的慢更新或 Meta Skill 未完整落盘，请从该轮最后一个训练步重做。
- 适用于本仓库的分组双记忆 QA / BIRD 配置（普通 patch、固定调度、单批累积、无训练级早停），包括全量、ESV 与固定随机采样。模型标识、数据、种子、并发、超时、编辑与采样设置沿用原实验。脚本不修改原目录。目标目录必须独立且为空，允许启动器写入的 `commit.txt`、`run.log` 和划分清单。
- 恢复会回放有效步骤的分组、反思记忆、编辑预算、验证历史和轮末结果。部分完成的步骤及其后续输出均不沿用。新旧 Trace 分段保留，按新目录的 `resume.json` 中的 `source` 和 `first_redone_step` 追溯。迁移时保留各段原目录和文件时间。
- 旧实验须保留原始 Trace 和原始时间戳。历史阶段没有逐步累计计数时，通过截至有效步骤（含轮末更新）的 Trace 回算，并与步内计数交叉核对。迟到回执可能带来边界误差。显式续跑后另存 `resume_usage/` 累计计数，供下一次恢复。若要回退到更早一段，请指定该段的源目录。
- `phase_token_usage.json` 的 `train_dev` 和 `summary.json` 的 `token_summary` 已包含有效历史消耗，不要再次累加旧目录。前后测只计新进程，`segment_token_summary` 和耗时仅含本次运行。重做步骤在旧进程产生的费用不计入有效实验成本。

#### TriviaQA 跨服务器续跑

同一套固定划分更换存放路径时，设置 `SKILLCOME_SPLIT_DIR` 指向新机器的 `triviaqa_split`，无需额外开关。请保留旧结果目录中的 `config.json`、`split_manifest.json`、训练记录和原始 Trace 及其时间戳。新旧数据目录都须名为 `triviaqa_split`，无需挂载旧机器的数据路径。

恢复时会核对两份清单与各自配置中的路径，并按[仓库清单](data/fixed_manifests/triviaqa.json)检查新目录下 train、val、test 的题数和 SHA-256。每个划分中按文件名排序后首个 JSON 必须是 `items.json`。此例外仅用于 TriviaQA 的显式跨目录恢复，其他参数和渠道的校验规则保持不变。

例如，沿用 APICZ 的 TriviaQA Original、seed 43 和原并发 2，保留前 119 步并从第 120 步重做。先按第 2 节设置密钥及输出上限，在同一终端定义第 3 节的函数，替换示例中的旧结果目录。

```bash
(
  export SKILLCOME_CODE_ROOT=/data/xuancheng/github
  export SKILLCOME_SPLIT_DIR=/data/xuancheng/datasets/triviaqa_split
  export SKILLCOME_RUNS_ROOT=/data/xuancheng/outputs-acl-2027/triviaqa/skillcome/glm-5.3-flash
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=120
  unset SKILLCOME_RESUME_CHANNEL SKILLCOME_RESUME_SOURCE_CHANNEL
  export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
  export OPENAI_COMPATIBLE_MODEL="z-ai/glm-5.3-flash"
  export SKILLOPT_WORKERS=2 SKILLCOME_DEV_BATCH=4
  TRACE=1
  run_skillcome triviaqa full 43
)
```

### 5.1 跨渠道续跑与超算 GLM 模型 ID 切换

用一个环境变量 `SKILLCOME_RESUME_CHANNEL` 选择本次迁移的目标渠道。必须同时指定 `SKILLCOME_RESUME_FROM` 和 `SKILLCOME_RESUME_STEP`。答题和优化器须使用相同的原模型 ID，迁移时同时切换到目标模型和端点。

| SKILLCOME_RESUME_CHANNEL | 原模型 ID | 新模型 ID | 两个角色的实际端点 | 并发校验 |
|---|---|---|---|---|
| 不设置 | 任意 | 保持当前模型 | 沿用原渠道配置 | 保持原并发 |
| `siliconflow` | `z-ai/glm-5.3-flash` | `zai-org/GLM-5.3-Flash` | `https://api.siliconflow.cn/v1` | 可调整为正整数 |
| `scnet` | `z-ai/glm-5.3-flash` | `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` | `https://api.scnet.cn/api/llm/v1` | 保持原并发 |
| `scnet` | `GLM-5.3-Flash` | `GLM-5.3-Flash-Event`（也支持反向切换） | `https://api.scnet.cn/api/llm/v1` | 保持原并发 |
| `apicz` | `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` | `z-ai/glm-5.3-flash` | `https://apicz.boyuerichdata.com/v1` | 保持原并发 |
| `scnet` | `deepseek-v4.1-flash-1017` | `DeepSeek-V4.1-Flash-1017` 或 `DeepSeek-V4.1-Flash-1017-Event` | `https://api.scnet.cn/api/llm/v1` | 保持原并发 |
| `sensetime` | `DeepSeek-V4.1-Flash-1017` 或 `DeepSeek-V4.1-Flash-1017-Event` 或 APICZ 的 `deepseek-v4.1-flash-1017` | `deepseek-v4.1-flash-1017` | `https://token.sensetime.com/api/v1` | 保持原并发 |
| `apicz` | `DeepSeek-V4.1-Flash-1017` 或 `DeepSeek-V4.1-Flash-1017-Event` 或商汤的 `deepseek-v4.1-flash-1017` | `deepseek-v4.1-flash-1017` | `https://apicz.boyuerichdata.com/v1` | 保持原并发 |

SkillCome 在超算互联网（SCNet）迁移时接受表中的两种 ID 写法。请按目标量包实际开放的名称设置 `OPENAI_COMPATIBLE_MODEL`，两个角色须完全一致，不能混用带后缀与不带后缀的 ID。沿用 `SKILLCOME_RESUME_CHANNEL=scnet`，无需新开关。请求和 `resume.json` 均保留实际选用的名称，不会自动改写或回退。切回 APICZ（或 DeepSeek 切回商汤）时也能识别这两种超算来源。

同渠道且模型 ID 不变时，执行 `unset SKILLCOME_RESUME_CHANNEL`。空字符串、多个渠道或未知值都会报错。旧命令中的 `SKILLCOME_RESUME_SILICONFLOW=1` 已停用，请先取消旧变量并改用 `SKILLCOME_RESUME_CHANNEL=siliconflow`。可选的 `SKILLCOME_RESUME_SOURCE_CHANNEL` 用于追溯。GLM 从超算互联网切回 APICZ 或在超算互联网内部切换 ID 时可声明 `scnet`，从 APICZ 迁出时可声明 `apicz`。

#### 超算互联网内切换 GLM 量包

仅支持 `GLM-5.3-Flash` 和 `GLM-5.3-Flash-Event` 双向切换。将 `SKILLCOME_RESUME_FROM` 指向最近一段超算结果目录，`SKILLCOME_RESUME_STEP` 填需要重做的第一步。从普通版切到 Event 版时，保留原实验参数，使用新量包对应的密钥，并在原启动命令中设置以下变量。

```bash
export SKILLCOME_RESUME_CHANNEL=scnet
export SKILLCOME_RESUME_SOURCE_CHANNEL=scnet
export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
export OPENAI_COMPATIBLE_MODEL="GLM-5.3-Flash-Event"
```

反向切换时把模型名改为 `GLM-5.3-Flash`。也可执行 `unset SKILLCOME_RESUME_SOURCE_CHANNEL` 省略来源声明，不能沿用 `apicz`。

#### 超算互联网请求速率限制

只有当主机为 `api.scnet.cn`、HTTP 状态码为 429 且消息包含 `Request Rate Reaches Maximum Limit` 时，SkillCome 才会自动等待并重发同一请求。该规则适用于答题、反思和编辑等模型调用，无需设置新开关。

- 从首次命中限流开始，每个请求最多等待 6 小时。前 3 次等待分别在 15–30、30–60、60–120 秒内随机取值，之后为 90–180 秒。若服务端的 `Retry-After`（秒数或 HTTP 日期）要求等待更久，则优先遵守该时间，仍受 6 小时上限约束。
- 限流等待不消耗普通重试次数，只暂停受影响题目的整题计时。SQL 执行超时保持原值。请求恢复后只记录一次成功调用的用量和 Trace。日志中的 `SCNET RATE LIMIT`、`SCNET RATE RECOVERED` 和 `SCNET RATE EXHAUSTED` 分别表示等待、恢复和到期。到期仍未恢复时，当前实验以退出码 1 结束，限流不会被计为答错。
- 其他 429（例如 `Token Plan quota has been exceeded`）、鉴权失败和其他渠道沿用原有处理逻辑。商汤的 400001 额度等待仍为每 180 秒一次，最多 120 轮。

#### DeepSeek 从商汤切换到超算互联网

商汤和 APICZ 的 DeepSeek 模型 ID 相同，旧配置可能没有保存端点。可按原实验记录声明来源 `sensetime` 或 `apicz`，从超算互联网切回时可声明 `scnet`。程序会核对两个角色的目标模型和实际端点。使用原渠道继续时，请清除之前的来源声明。商汤额度错误的 6 小时等待逻辑仅适用于商汤端点。

先确认旧进程已停止、目标渠道支持对应模型，再按第 2、3 节设置输出上限并定义 `run_skillcome`。以下示例保留 BIRD RTS 25%、8× 编辑预算、seed 44 的前 79 步，从第 80 步重做。请按原配置替换路径、步号、并发、Dev 检查批量和编辑倍率，保留旧目录及原始 Trace。换回商汤或切换到 APICZ 时，按上表替换目标渠道、端点、模型 ID 及密钥，并更新或取消来源声明。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=80
  export SKILLCOME_RESUME_CHANNEL=scnet
  export SKILLCOME_RESUME_SOURCE_CHANNEL=sensetime
  export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
  export OPENAI_COMPATIBLE_MODEL="DeepSeek-V4.1-Flash-1017"
  read -rsp 'SCNet API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export SKILLCOME_CODE_ROOT=/data/xuancheng/github
  export SKILLCOME_SPLIT_DIR=/data/xuancheng/datasets/bird_split
  export SKILLCOME_BIRD_DB_ROOT=/data/xuancheng/datasets/bird/dev_databases
  export SKILLCOME_RUNS_ROOT=/data/xuancheng/outputs-acl-2027/bird/skillcome/deepseek-v4.1-flash-1017
  export SKILLCOME_DEV_BATCH=24
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome bird rts025 44 8
)
```

#### SiliconFlow

迁移信息写入 `resume.json` 的 `siliconflow_migration`。

先按第 2、3 节设置输出上限并定义 `run_skillcome`。以下示例保留 TriviaQA Original、Seed 44 的前 128 步，从第 129 步继续至第 160 步，随后自动测 Test。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=129
  export SKILLCOME_RESUME_CHANNEL=siliconflow
  export SKILLCOME_RESUME_SOURCE_CHANNEL=apicz
  export OPENAI_COMPATIBLE_BASE_URL="https://api.siliconflow.cn/v1"
  export OPENAI_COMPATIBLE_MODEL="zai-org/GLM-5.3-Flash"
  read -rsp 'SiliconFlow API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome triviaqa full 44
)
```

#### GLM 从 APICZ 切换到超算互联网（SCNet）

请选择支持 `GLM-5.3-Flash` 或 `GLM-5.3-Flash-Event` 且允许批量 API 调用的量包。原始目录须保留 Trace 与时间戳。迁移时保留原来的 `workers`、`analyst_workers`、数据路径、采样和编辑预算等设置。渠道变化可能影响模型输出、延迟和超时率。

先按第 3 节重新定义 `run_skillcome`。以下示例使用 BIRD Original、seed 44，保留前 3 步，从第 4 步重新采样。替换旧结果目录后再运行。示例使用 `/data` 下的目录布局，其他机器请按旧 `config.json` 和本机仓库位置调整。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/previous_run"
  export SKILLCOME_RESUME_STEP=4
  export SKILLCOME_RESUME_CHANNEL=scnet
  export SKILLCOME_RESUME_SOURCE_CHANNEL=apicz
  export OPENAI_COMPATIBLE_BASE_URL="https://api.scnet.cn/api/llm/v1"
  export OPENAI_COMPATIBLE_MODEL="GLM-5.3-Flash"
  read -rsp 'SCNet API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLCOME_CODE_ROOT=/data/github
  export SKILLCOME_SPLIT_DIR=/data/datasets/bird_split
  export SKILLCOME_BIRD_DB_ROOT=/data/datasets/bird/dev_databases
  export SKILLCOME_RUNS_ROOT=/data/experiments/bird
  export SKILLCOME_DEV_BATCH=4
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome bird full 44
)
```

`SKILLCOME_DEV_BATCH` 对应旧配置的 `selection_early_stop_batch`，与并发数和训练批量分别校验。若旧 BIRD RTS 实验使用 24，需设为 24，选择对应的 `rts025` 或 `rts050`，并分别填写该组的源目录和首次受影响步号。第 3 节函数的路径和 Dev 批量在未指定时沿用原默认值。

#### GLM 从超算互联网切回 APICZ

确认 SCNet 进程已停止，保留各段结果和 Trace。恢复源应指向最近一段 SCNet 结果目录，保留其中的 `resume_usage/`。例如 BIRD Original、seed 44 在 SCNet 上完成第 17 步，第 18 步首次受到额度影响，可在定义第 3 节的 `run_skillcome` 后按下例恢复。请按原配置替换路径、策略、Dev 批量和步号。

```bash
(
  export SKILLCOME_RESUME_FROM="/absolute/path/to/scnet_run"
  export SKILLCOME_RESUME_STEP=18
  export SKILLCOME_RESUME_CHANNEL=apicz
  export SKILLCOME_RESUME_SOURCE_CHANNEL=scnet
  export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
  export OPENAI_COMPATIBLE_MODEL="z-ai/glm-5.3-flash"
  read -rsp 'APICZ API key: ' OPENAI_COMPATIBLE_API_KEY || exit 1
  echo
  export OPENAI_COMPATIBLE_API_KEY
  export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
  export SKILLCOME_CODE_ROOT=/data/github
  export SKILLCOME_SPLIT_DIR=/data/datasets/bird_split
  export SKILLCOME_BIRD_DB_ROOT=/data/datasets/bird/dev_databases
  export SKILLCOME_RUNS_ROOT=/data/experiments/bird
  export SKILLCOME_DEV_BATCH=4
  export SKILLOPT_WORKERS=24
  export SKILLCOME_PARALLEL_ROLLOUT=1
  TRACE=1
  run_skillcome bird full 44
)
```

启动后核对新目录 `resume.json` 中的 `first_redone_step`、`retained_steps` 和对应的 `apicz_migration`、`scnet_migration`、`sensetime_migration` 或 `siliconflow_migration`。迁移记录包含新旧模型、并发和目标端点，不记录密钥。新 Trace 分段写入新目录，旧结果保持原样。

## 6. 可选：首轮完成后并行采样

仅当 `SKILLCOME_PARALLEL_ROLLOUT=1` 时启用。沿用第 3 节的函数及原有 `SKILLOPT_WORKERS`，无需另设并发数。例如在 BIRD 上启用一次：

```bash
(
  export SKILLCOME_PARALLEL_ROLLOUT=1
  run_skillcome bird full 42
)
```

- 适用于 BIRD 和 SearchQA 系列。先独立完成 `repeat_00`，再并行调度 `repeat_01` 至 `repeat_07`。每组共用一个答题线程池，24 个 workers 表示最多同时执行 24 个答题任务。排队时间不计入整题超时。已超时但仍在返回的请求继续占用线程，迟到的结果不替换已记录的超时。
- 每轮仍独立保存答卷，汇总按轮次编号，同一轮内沿用原有的返回顺序。基础轮次全部结束后，按原规则补采。反思、双重记忆、Dev 和 Test 的阶段顺序不变。实际请求延迟、同轮返回顺序及超时情况可能影响反思输入和 token 消耗。
- 可与第 5 节的整步恢复组合。在同一个子 Shell 中设置恢复变量和并行开关即可。执行模式写入 `run.log`，不改变算法配置的恢复校验。未设置开关或设置为 `0` 时按原版逐轮执行。
