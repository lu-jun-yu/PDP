#!/bin/bash
# =============================================================
#  一次性脚本：利用已完成的 RQ3 run_id=0，补跑 run_id=1..7。
#
#  脚本会从 results/RQ3_{DAPO,GSPO} 中最新的完整单次结果
#  details_*.json 恢复 r8 断点，再调用 eval_RQ3.sh 的原生断点
#  续跑能力补齐 8 次。最终的 *_original_test_r8_* 目录与直接
#  NUM_REPEATS=8 评测生成的目录内容一致。
#
#  默认顺序跑两个算法（共用 GPU 0）：
#    bash scripts/eval_RQ3_finish_8_repeats.sh
#    GPUS=2,3 bash scripts/eval_RQ3_finish_8_repeats.sh
#
#  用不同 GPU 并行跑两个算法：
#    PARALLEL_ALGORITHMS=1 DAPO_GPUS=0 GSPO_GPUS=1 \
#      bash scripts/eval_RQ3_finish_8_repeats.sh
#
#  只检查计划，不写断点也不启动评测：
#    DRY_RUN=1 bash scripts/eval_RQ3_finish_8_repeats.sh
#
#  如果首次评测时覆盖过下列参数，补跑时也应传入相同值：
#    DATA_PATH, SPLIT, SEED, PROMPT_VARIANT, MAX_MODEL_LEN,
#    MAX_TOKENS, GPU_UTIL, BATCH_SIZE, DTYPE
# =============================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

MODEL_NAME="${MODEL_NAME:-Qwen3-8B}"
SEED="${SEED:-42}"
PROMPT_VARIANT="${PROMPT_VARIANT:-original}"
DATA_PATH="${DATA_PATH:-data/PDP-Bench}"
SPLIT="${SPLIT:-test}"
CHECKPOINT_BASE="${CHECKPOINT_BASE:-checkpoints}"
RESULTS_BASE="${RESULTS_BASE:-results}"
EXPECTED_SAMPLES="${EXPECTED_SAMPLES:-4630}"
BATCH_SIZE="${BATCH_SIZE:-0}"

DEFAULT_GROUPS="balanced DNP-40 DNP-55 SNP-40 SNP-55 IENP-40 IENP-55"
RQ3_GROUPS="${RQ3_GROUPS:-$DEFAULT_GROUPS}"
ALGORITHMS="${ALGORITHMS:-DAPO GSPO}"

GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
DAPO_GPUS="${DAPO_GPUS:-$GPUS}"
GSPO_GPUS="${GSPO_GPUS:-$GPUS}"
PARALLEL_ALGORITHMS="${PARALLEL_ALGORITHMS:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "$PROMPT_VARIANT" != "original" ]]; then
    echo "错误: 这个一次性脚本只用于合并当前 original 结果。"
    exit 1
fi
if [[ "$SPLIT" != "test" ]]; then
    echo "错误: 这个一次性脚本只用于合并当前 test split 结果。"
    exit 1
fi
if [[ "$PARALLEL_ALGORITHMS" != "0" && "$PARALLEL_ALGORITHMS" != "1" ]]; then
    echo "错误: PARALLEL_ALGORITHMS 只能是 0 或 1。"
    exit 1
fi
for gpu_setting in "$DAPO_GPUS" "$GSPO_GPUS"; do
    if [[ ! "$gpu_setting" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "错误: GPU 设置必须是逗号分隔的编号，当前值: $gpu_setting"
        exit 1
    fi
done

for algorithm in $ALGORITHMS; do
    if [[ "$algorithm" != "DAPO" && "$algorithm" != "GSPO" ]]; then
        echo "错误: ALGORITHMS 仅支持 DAPO/GSPO，当前值: $algorithm"
        exit 1
    fi
done

if [[ ! "$EXPECTED_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
    echo "错误: EXPECTED_SAMPLES 必须是正整数，当前值: $EXPECTED_SAMPLES"
    exit 1
fi
if [[ ! "$BATCH_SIZE" =~ ^[0-9]+$ ]]; then
    echo "错误: BATCH_SIZE 必须是非负整数，当前值: $BATCH_SIZE"
    exit 1
fi

has_model_weights() {
    local dir="$1"
    [[ -f "$dir/model.safetensors" ]] \
        || [[ -f "$dir/model.safetensors.index.json" ]] \
        || [[ -f "$dir/pytorch_model.bin" ]] \
        || [[ -f "$dir/pytorch_model.bin.index.json" ]]
}

resolve_model_path() {
    local run_dir="$1"
    if has_model_weights "$run_dir"; then
        printf '%s' "$run_dir"
        return 0
    fi

    local sub step
    local latest="" latest_step=-1
    for sub in "$run_dir"/checkpoint-*/; do
        [[ -d "$sub" ]] || continue
        sub="${sub%/}"
        step="${sub##*-}"
        if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then
            latest="$sub"
            latest_step="$step"
        fi
    done
    [[ -n "$latest" ]] || return 1
    printf '%s' "$latest"
}

# 查找并严格校验已生成的 r8 结果。
find_complete_r8_result() {
    local output_dir="$1" model_basename="$2"
    python - "$output_dir" "$model_basename" "$PROMPT_VARIANT" "$SPLIT" "$EXPECTED_SAMPLES" <<'PY'
import json
import sys
from pathlib import Path

output_dir, model_name, variant, split, expected_text = sys.argv[1:]
expected = int(expected_text)
root = Path(output_dir)
prefix = f"{model_name}_{variant}_{split}_r8_"

def is_complete(directory: Path) -> bool:
    files = sorted(directory.glob("details_*.json"))
    if not files or not (directory / "metrics.md").is_file():
        return False
    keys = set()
    count = 0
    try:
        for path in files:
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                return False
            for row in rows:
                key = (int(row["sample_index"]), int(row["run_id"]))
                if key in keys:
                    return False
                keys.add(key)
                count += 1
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False
    expected_keys = {(si, ri) for si in range(expected) for ri in range(8)}
    return count == expected * 8 and keys == expected_keys

candidates = sorted(
    (path for path in root.iterdir() if path.is_dir() and path.name.startswith(prefix)),
    key=lambda path: path.name,
    reverse=True,
) if root.is_dir() else []

for candidate in candidates:
    if is_complete(candidate):
        print(candidate)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

# 查找完整的单次结果；返回的正是 prepare_r8_checkpoint 使用的来源。
find_complete_r1_result() {
    local output_dir="$1" model_basename="$2"
    python - "$output_dir" "$model_basename" "$PROMPT_VARIANT" "$EXPECTED_SAMPLES" <<'PY'
import json
import sys
from pathlib import Path

output_dir, model_name, variant, expected_text = sys.argv[1:]
expected = int(expected_text)
root = Path(output_dir)
prefix = f"{model_name}_{variant}_"

def is_complete_single(directory: Path) -> bool:
    files = sorted(directory.glob("details_*.json"))
    if not files or not (directory / "metrics.md").is_file():
        return False
    indexes = set()
    count = 0
    try:
        for path in files:
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                return False
            for row in rows:
                si = int(row["sample_index"])
                ri = int(row.get("run_id", 0))
                if ri != 0 or si in indexes:
                    return False
                indexes.add(si)
                count += 1
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False
    return count == expected and indexes == set(range(expected))

candidates = sorted(
    (path for path in root.iterdir() if path.is_dir() and path.name.startswith(prefix)),
    key=lambda path: path.name,
    reverse=True,
) if root.is_dir() else []

for candidate in candidates:
    if is_complete_single(candidate):
        print(candidate)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

# 用单次结果中的 4630 条 run_id=0 恢复 r8 checkpoint。
# 如果上次补跑中断，会保留已有的 run_id=1..7 记录。
prepare_r8_checkpoint() {
    local source_dir="$1" checkpoint_file="$2"
    python - "$source_dir" "$EXPECTED_SAMPLES" "$checkpoint_file" "$DRY_RUN" <<'PY'
import json
import os
import sys
from pathlib import Path

source_text, expected_text, checkpoint_text, dry_run_text = sys.argv[1:]
expected = int(expected_text)
checkpoint = Path(checkpoint_text)
dry_run = dry_run_text == "1"
source = Path(source_text)

def load_single_run(directory: Path):
    files = sorted(directory.glob("details_*.json"))
    if not files or not (directory / "metrics.md").is_file():
        return None
    by_index = {}
    try:
        for path in files:
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                return None
            for row in rows:
                si = int(row["sample_index"])
                ri = int(row.get("run_id", 0))
                if ri != 0 or si in by_index:
                    return None
                by_index[si] = row
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    if set(by_index) != set(range(expected)):
        return None
    return by_index

run_zero = load_single_run(source)
if run_zero is None:
    raise SystemExit(f"错误: 单次结果不完整: {source}")

completed = {}
if checkpoint.is_file():
    with checkpoint.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (int(row["sample_index"]), int(row.get("run_id", 0)))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise SystemExit(f"错误: {checkpoint}:{line_no} 无法解析: {exc}")
            si, ri = key
            if not (0 <= si < expected and 0 <= ri < 8):
                raise SystemExit(f"错误: {checkpoint}:{line_no} 包含越界键 {key}")
            completed[key] = row

# 单次结果是 run_id=0 的权威来源。
for si, source_row in run_zero.items():
    row = dict(source_row)
    row.pop("index", None)
    row["sample_index"] = si
    row["run_id"] = 0
    completed[(si, 0)] = row

preserved = sum(1 for _, ri in completed if ri != 0)
print(f"  单次结果: {source}")
print(f"  恢复 run_id=0: {expected} 条；保留已补跑记录: {preserved} 条")
if dry_run:
    print(f"  [DRY_RUN] 将写入断点: {checkpoint}")
    raise SystemExit(0)

checkpoint.parent.mkdir(parents=True, exist_ok=True)
temporary = checkpoint.with_name(f"{checkpoint.name}.tmp.{os.getpid()}")
with temporary.open("w", encoding="utf-8") as handle:
    for key in sorted(completed):
        handle.write(json.dumps(completed[key], ensure_ascii=False) + "\n")
os.replace(temporary, checkpoint)
print(f"  r8 断点: {checkpoint} ({len(completed)}/{expected * 8})")
PY
}

cleanup_r1_result() {
    local output_dir="$1" source_dir="$2"

    # 破坏性操作的最后一道边界检查：只允许删除对应 results/RQ3_* 下的子目录。
    if [[ -z "$source_dir" || ! -d "$source_dir" || "$source_dir" != "$output_dir"/* ]]; then
        echo "错误: 拒绝清理未通过路径校验的 r1 目录: $source_dir"
        return 1
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "  [DRY_RUN] r8 校验通过后将删除 r1: $source_dir"
        return 0
    fi

    rm -rf -- "$source_dir"
    echo "  [已清理] r1 结果目录已删除（不可恢复）: $source_dir"
}

run_algorithm() {
    local algorithm="$1" algorithm_gpus="$2"
    local checkpoint_root="$CHECKPOINT_BASE/RQ3_${algorithm}"
    local output_dir="$RESULTS_BASE/RQ3_${algorithm}"
    local group group_safe run_name run_dir model_path model_basename checkpoint_file
    local complete_dir single_dir

    echo
    echo "============================================================="
    echo "[算法] $algorithm | GPUs=$algorithm_gpus | 目标 repeats=8"
    echo "============================================================="

    for group in $RQ3_GROUPS; do
        group_safe="${group//-/_}"
        run_name="RQ3_${algorithm}_${MODEL_NAME}_${group_safe}_seed${SEED}_${PROMPT_VARIANT}"
        run_dir="$checkpoint_root/$run_name"

        if [[ ! -d "$run_dir" ]]; then
            echo "错误: checkpoint 目录不存在: $run_dir"
            return 1
        fi
        if ! model_path="$(resolve_model_path "$run_dir")"; then
            echo "错误: 未在 $run_dir 中找到模型权重"
            return 1
        fi
        model_basename="$(basename "$model_path")"
        checkpoint_file="$output_dir/${model_basename}_${PROMPT_VARIANT}_${SPLIT}_r8_checkpoint.jsonl"

        echo
        echo "[$algorithm/$group] 检查并恢复 run_id=0"
        if complete_dir="$(find_complete_r8_result "$output_dir" "$model_basename")"; then
            echo "  [跳过评测] 已有完整 r8 结果: $complete_dir"
            if single_dir="$(find_complete_r1_result "$output_dir" "$model_basename")"; then
                cleanup_r1_result "$output_dir" "$single_dir"
            else
                echo "  r1 结果目录已不存在，无需清理。"
            fi
            continue
        fi

        if ! single_dir="$(find_complete_r1_result "$output_dir" "$model_basename")"; then
            echo "错误: $output_dir 中未找到 $model_basename 的完整 r1 结果"
            return 1
        fi
        prepare_r8_checkpoint "$single_dir" "$checkpoint_file"
        if [[ "$DRY_RUN" == "1" ]]; then
            cleanup_r1_result "$output_dir" "$single_dir"
            continue
        fi

        ALGORITHM="$algorithm" \
        GPUS="$algorithm_gpus" \
        MODEL_NAME="$MODEL_NAME" \
        SEED="$SEED" \
        PROMPT_VARIANT="$PROMPT_VARIANT" \
        CHECKPOINT_ROOT="$checkpoint_root" \
        OUTPUT_DIR="$output_dir" \
        DATA_PATH="$DATA_PATH" \
        SPLIT="$SPLIT" \
        NUM_REPEATS=8 \
        BATCH_SIZE="$BATCH_SIZE" \
        RQ3_GROUPS="$group" \
            bash scripts/eval_RQ3.sh

        if complete_dir="$(find_complete_r8_result "$output_dir" "$model_basename")"; then
            echo "  [校验通过] $complete_dir"
            cleanup_r1_result "$output_dir" "$single_dir"
        else
            echo "错误: $algorithm/$group 评测结束，但未找到完整 r8 结果"
            return 1
        fi
    done
}

echo "RQ3 补跑配置:"
echo "  algorithms:       $ALGORITHMS"
echo "  groups:           $RQ3_GROUPS"
echo "  samples/split:    $EXPECTED_SAMPLES [$SPLIT]"
echo "  target repeats:   8 (run_id=0 复用，run_id=1..7 补跑)"
echo "  batch_size:       $BATCH_SIZE (0=全量提交)"
echo "  DAPO GPUs:        $DAPO_GPUS"
echo "  GSPO GPUs:        $GSPO_GPUS"
echo "  parallel:         $PARALLEL_ALGORITHMS"
echo "  dry_run:          $DRY_RUN"

if [[ "$PARALLEL_ALGORITHMS" == "1" ]]; then
    if [[ "$ALGORITHMS" != "DAPO GSPO" ]]; then
        echo "错误: 并行模式要求 ALGORITHMS=\"DAPO GSPO\"。"
        exit 1
    fi
    IFS=',' read -r -a dapo_gpu_list <<< "$DAPO_GPUS"
    IFS=',' read -r -a gspo_gpu_list <<< "$GSPO_GPUS"
    for dapo_gpu in "${dapo_gpu_list[@]}"; do
        for gspo_gpu in "${gspo_gpu_list[@]}"; do
            if [[ "$dapo_gpu" == "$gspo_gpu" ]]; then
                echo "错误: 并行模式下两个算法的 GPU 不能重叠: $dapo_gpu"
                exit 1
            fi
        done
    done

    run_algorithm DAPO "$DAPO_GPUS" &
    dapo_pid=$!
    run_algorithm GSPO "$GSPO_GPUS" &
    gspo_pid=$!

    overall_status=0
    wait "$dapo_pid" || overall_status=1
    wait "$gspo_pid" || overall_status=1
    if [[ "$overall_status" -ne 0 ]]; then
        echo "错误: 至少一个算法补跑失败，可直接重跑本脚本续传。"
        exit 1
    fi
else
    for algorithm in $ALGORITHMS; do
        if [[ "$algorithm" == "DAPO" ]]; then
            run_algorithm "$algorithm" "$DAPO_GPUS"
        else
            run_algorithm "$algorithm" "$GSPO_GPUS"
        fi
    done
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo
    echo "[DRY_RUN 完成] 没有写入断点，也没有启动评测。"
else
    echo
    echo "[全部完成] DAPO/GSPO 已补齐 8 次重复，并生成原生 r8 汇总结果。"
fi
