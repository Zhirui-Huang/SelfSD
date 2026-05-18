#!/usr/bin/env bash
# Profile vLLM EAGLE3 speculative decoding using torch profiler (Approach B).
#
# This script captures per-phase timing (Draft, Forward, Sample, Preprocess,
# Bookkeep) via record_function scopes in vLLM's execute_model().
#
# Output:
#   1. key_averages() table printed to stdout (self_cuda_time_total per scope)
#   2. TensorBoard-compatible traces in PROFILE_DIR (viewable via
#      `tensorboard --logdir $PROFILE_DIR`)
#
# Usage:
#   bash scripts/profile_eagle3.sh              # default batch=1
#   bash scripts/profile_eagle3.sh --batch 8    # profile with batch=8
#   bash scripts/profile_eagle3.sh --batch 32   # profile with batch=32

set -euo pipefail

# ── Parse CLI args ───────────────────────────────────────────────────────────
BATCH_SIZE=16

cd eval/benchmarks

# ── Configuration ────────────────────────────────────────────────────────────
MODEL="Qwen/Qwen3-14B"
DRAFT_MODEL="AngelSlim/Qwen3-14B_eagle3"
DATASET="aime24"
NUM_SPECULATIVE_TOKENS=3
TEMPERATURE=0.6
TOP_P=1.0
PROMPT_TYPE="qwen3-math-thinking"
SPLIT="test"

# Batch control: use NUM_TEST_SAMPLE to set the number of concurrent requests.
# REPEAT_DATASET duplicates the same prompts; NUM_TEST_SAMPLE picks distinct ones.
# For profiling, we use NUM_TEST_SAMPLE=BATCH_SIZE so vLLM sees that many
# requests simultaneously, and set vllm_max_num_seqs to match.
NUM_TEST_SAMPLE="${BATCH_SIZE}"
REPEAT_DATASET=1
VLLM_MAX_NUM_SEQS="${BATCH_SIZE}"

# GPU selection
export CUDA_VISIBLE_DEVICES="0"

# ── Torch profiler env vars ──────────────────────────────────────────────────
PROFILE_DIR="outputs/qwen3_14b_eagle3_profile_traces_bs${BATCH_SIZE}"
mkdir -p "${PROFILE_DIR}"

export VLLM_TORCH_PROFILER_DIR="${PROFILE_DIR}"
# Activate record_function scopes so "Draft", "Forward", "Sample" etc.
# appear as named regions in the trace
export VLLM_CUSTOM_SCOPES_FOR_PROFILING=1

# ── Other vLLM env vars (match eval_vllm_eagle3.sh) ─────────────────────────
export PYTHONOPTIMIZE=1
export ENABLE_INTRA_NODE_COMM=1
export VLLM_DISABLE_COMPILE_CACHE=1

# ── Run ──────────────────────────────────────────────────────────────────────
echo "=== EAGLE3 Profiling ==="
echo "Model:          ${MODEL}"
echo "Draft model:    ${DRAFT_MODEL}"
echo "Dataset:        ${DATASET} (repeat=${REPEAT_DATASET})"
echo "Batch size:     ${BATCH_SIZE} (num_test_sample=${NUM_TEST_SAMPLE}, max_num_seqs=${VLLM_MAX_NUM_SEQS})"
echo "GPU:            CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Spec tokens:    ${NUM_SPECULATIVE_TOKENS}"
echo "Profile dir:    ${PROFILE_DIR}"
echo "========================"

python -O math_eval.py \
  --use_vllm \
  --model_name_or_path "${MODEL}" \
  --prompt_type "${PROMPT_TYPE}" \
  --split "${SPLIT}" \
  --start 0 \
  --end -1 \
  --data_names "${DATASET}" \
  --temperature "${TEMPERATURE}" \
  --num_test_sample "${NUM_TEST_SAMPLE}" \
  --n_sampling 1 \
  --top_p "${TOP_P}" \
  --repeat_dataset "${REPEAT_DATASET}" \
  --apply_chat_template \
  --enable_thinking \
  --save_outputs \
  --output_dir "profile_eagle3" \
  --overwrite \
  --vllm_enable_eagle3 \
  --vllm_draft_model_path "${DRAFT_MODEL}" \
  --vllm_eagle3_num_speculative_tokens "${NUM_SPECULATIVE_TOKENS}" \
  --vllm_gpu_memory_utilization 0.88 \
  --vllm_enable_torch_profiler \
  --vllm_max_num_seqs "${VLLM_MAX_NUM_SEQS}" \
  --max_tokens_per_call 64 \

echo ""
echo "=== Profiling complete ==="
echo "Traces saved to: ${PROFILE_DIR}"
echo "View with: tensorboard --logdir ${PROFILE_DIR}"
