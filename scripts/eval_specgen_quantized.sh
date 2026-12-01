#!/usr/bin/env bash

# Run Quantized SpecGen (W4A16) on models × datasets using eval/benchmarks/math_eval.py.
# Usage: CUDA_VISIBLE_DEVICES=0 bash eval_specgen_quantized.sh
#   or:  bash eval_specgen_quantized.sh --gpus 0

# Activate conda environment
# eval "$(conda shell.bash hook)"
# conda activate test

# Parse --gpus argument
GPUS_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPUS_ARG="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

cd eval/benchmarks

export PYTHONOPTIMIZE=1
export ENABLE_INTRA_NODE_COMM=1

MODELS=(
  "Qwen/Qwen3-1.7B"
  # "Qwen/Qwen3-8B"
  # "Qwen/Qwen3-14B"
)

# Datasets to evaluate
DATASETS=(
  "aime24"
  # "livecodebench"
  # "olympiadbench"
)

PROMPT_TYPE="qwen3-math-thinking"
SPLIT="test"
NUM_TEST_SAMPLE=-1
TEMPERATURE=0.6

# SpecGen engine configuration
MAX_BATCH_SIZE=64
KV_CACHE="pillar"
ADMIT_POLICY="offloading"
BATCH_POLICY="greedy"
SPEC_STRIDE=8
BUDGET_RATIO=0.05
NUM_MIN_BUDGET=192
CHUNK_SIZE=256

# Quantization configuration (Phase 1: W4A16)
QUANTIZE="--quantize"
# QUANTIZE=""
QUANT_GROUP_SIZE=64

for model in "${MODELS[@]}"; do
  short_model=${model//\//_}

  # Per-model TP ranks and mem_fraction
  TP_RANKS=1
  MEM_FRACTION=0.9
  case "${model}" in
    *"1.7B"*)
      TP_RANKS=1
      MEM_FRACTION=0.8  # slightly lower due to quantization overhead (2x weights)
      DEFAULT_GPUS="0,1"
      ;;
    *"8B"*)
      TP_RANKS=2
      MEM_FRACTION=0.80
      DEFAULT_GPUS="0,1"
      ;;
    *"14B"*)
      TP_RANKS=4
      MEM_FRACTION=0.80
      DEFAULT_GPUS="0,1,2,3"
      ;;
  esac

  # GPU selection priority: --gpus arg > CUDA_VISIBLE_DEVICES env > per-model default
  if [[ -n "${GPUS_ARG}" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPUS_ARG}"
  elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${DEFAULT_GPUS}"
  fi

  for data_name in "${DATASETS[@]}"; do
    # Per-dataset repeat count
    REPEAT_DATASET=1
    case "${data_name}" in
      "aime24")
        REPEAT_DATASET=60
        ;;
      "livecodebench")
        REPEAT_DATASET=2
        ;;
      "olympiadbench")
        REPEAT_DATASET=3
        ;;
    esac

    echo "Running Quantized SpecGen (W4A16): model=${model}, dataset=${data_name}, tp_ranks=${TP_RANKS}, mem_fraction=${MEM_FRACTION}, repeat=${REPEAT_DATASET}, group_size=${QUANT_GROUP_SIZE}"

    python -O -m torch.distributed.run --standalone --nproc_per_node="${TP_RANKS}" -- math_eval.py \
      --use_specgen \
      --model_name_or_path "${model}" \
      --prompt_type "${PROMPT_TYPE}" \
      --apply_chat_template \
      --enable_thinking \
      --split "${SPLIT}" \
      --start 0 \
      --end -1 \
      --data_names "${data_name}" \
      --temperature "${TEMPERATURE}" \
      --num_test_sample "${NUM_TEST_SAMPLE}" \
      --tp_ranks "${TP_RANKS}" \
      --kv_cache "${KV_CACHE}" \
      --max_batch_size "${MAX_BATCH_SIZE}" \
      --admit_policy "${ADMIT_POLICY}" \
      --mem_fraction "${MEM_FRACTION}" \
      --spec_stride "${SPEC_STRIDE}" \
      --budget_ratio "${BUDGET_RATIO}" \
      --num_min_budget "${NUM_MIN_BUDGET}" \
      --batch_policy "${BATCH_POLICY}" \
      --repeat_dataset "${REPEAT_DATASET}" \
      --chunk_size "${CHUNK_SIZE}" \
      ${QUANTIZE} \
      --quant_group_size "${QUANT_GROUP_SIZE}" \
      --save_outputs \
      --output_dir "specgen_quantized_2bit/${short_model}" \
      --overwrite
  done
done

      # --cuda_graph \
      # --async_cpu \
