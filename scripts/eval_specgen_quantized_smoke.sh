#!/usr/bin/env bash

# Quick smoke test to verify INT4 quantization paths are activated.
# Usage: bash scripts/eval_specgen_quantized_smoke.sh --gpus 0

eval "$(conda shell.bash hook)"
conda activate test

GPUS_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS_ARG="$2"; shift 2 ;;
    *) shift ;;
  esac
done

cd eval/benchmarks

export ENABLE_INTRA_NODE_COMM=1

MODEL="Qwen/Qwen3-1.7B"
TP_RANKS=1
DEFAULT_GPUS="0"
KV_BUDGET=0.1

if [[ -n "${GPUS_ARG}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPUS_ARG}"
elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${DEFAULT_GPUS}"
fi

echo "=== Quantized SpecGen smoke test ==="
echo "Model: ${MODEL}, GPU: ${CUDA_VISIBLE_DEVICES}"

python -m torch.distributed.run --standalone --nproc_per_node="${TP_RANKS}" -- math_eval.py \
  --use_specgen \
  --model_name_or_path "${MODEL}" \
  --prompt_type "qwen3-math-thinking" \
  --apply_chat_template \
  --enable_thinking \
  --split "test" \
  --start 0 \
  --end 4 \
  --data_names "aime24" \
  --temperature 0.6 \
  --num_test_sample 1 \
  --tp_ranks "${TP_RANKS}" \
  --kv_cache "pillar" \
  --max_batch_size 4 \
  --admit_policy "offloading" \
  --mem_fraction 0.80 \
  --spec_stride 8 \
  --budget_ratio ${KV_BUDGET} \
  --num_min_budget 128 \
  --batch_policy "greedy" \
  --repeat_dataset 1 \
  --chunk_size 256 \
  --quantize \
  --quant_group_size 128 \
  --overwrite 2>&1 | tee smoke_quant.log

echo ""
echo "=== QuantizedLinear stats ==="
grep -i "QuantizedLinear" smoke_quant.log
echo ""
echo "=== Expected: eager_draft(w_quant) > 0 means INT4 draft path is active ==="
echo "===           eager_full(w_full) > 0 means full-precision verify/prefill path is active ==="
echo "===           eager_mixed > 0 means mixed draft+verify batches are handled ==="
