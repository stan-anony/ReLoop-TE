#!/usr/bin/env bash
# Launch ReLoop-TE training and evaluation with Hugging Face Accelerate.
#
# Usage examples:
#   # Normal traffic on GEANT (default settings from the paper)
#   GPU_IDS=0,1,2,3 TOPOLOGY=GEANT bash scripts/run_reloop_te.sh
#
#   # Normal traffic on Nobel (4 candidate paths per OD pair)
#   GPU_IDS=0,1,2,3 TOPOLOGY=Nobel NUM_PATHS=4 bash scripts/run_reloop_te.sh
#
#   # Link-failure evaluation using a pre-generated failure plan (test-only)
#   GPU_IDS=0 TOPOLOGY=Nobel NUM_PATHS=4 IS_TRAINING=0 ADD_FAILURES=1 \
#     NUM_FAILURES=1 PLAN_DIR=./plans/Nobel_f1 SCENARIO=failure_random_1 \
#     bash scripts/run_reloop_te.sh

set -euo pipefail

GPU_IDS="${GPU_IDS:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
NUM_GPUS=$(echo "${GPU_IDS}" | awk -F',' '{print NF}')
PORT="${PORT:-$((29500 + RANDOM % 1000))}"

TOPOLOGY="${TOPOLOGY:-GEANT}"
DATA_DIR="${DATA_DIR:-./data/${TOPOLOGY}}"
NUM_PATHS="${NUM_PATHS:-8}"
WINDOW_SIZE="${WINDOW_SIZE:-12}"
SCALE="${SCALE:-1000000000}"

IS_TRAINING="${IS_TRAINING:-1}"
NUM_ITRS="${NUM_ITRS:-3}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-60}"
PATIENCE="${PATIENCE:-12}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
LR="${LR:-1e-3}"

LLM_MODEL="${LLM_MODEL:-llama-8b}"
LLM_LAYERS="${LLM_LAYERS:-8}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
NUM_REFINE_ITERS="${NUM_REFINE_ITERS:-2}"

ADD_FAILURES="${ADD_FAILURES:-0}"
NUM_FAILURES="${NUM_FAILURES:-1}"
PLAN_DIR="${PLAN_DIR:-}"
PLAN_MODE="${PLAN_MODE:-per_tm}"

METHOD="${METHOD:-reloop_te}"
SCENARIO="${SCENARIO:-normal}"
EXP_ROOT="${EXP_ROOT:-./results}"
CKPT_DIR="${CKPT_DIR:-./checkpoints}"

LAUNCH_ARGS=(--mixed_precision bf16)
if (( NUM_GPUS > 1 )); then
  LAUNCH_ARGS+=(--multi_gpu)
fi
if [ -n "${PLAN_DIR}" ]; then
  set -- --plan_dir "${PLAN_DIR}" --plan_mode "${PLAN_MODE}" "$@"
fi

accelerate launch "${LAUNCH_ARGS[@]}" \
  --num_processes "${NUM_GPUS}" \
  --main_process_port "${PORT}" \
  main.py \
  --topology "${TOPOLOGY}" \
  --topology_filepath "${DATA_DIR}/topology.json" \
  --tm_filepath "${DATA_DIR}/${TOPOLOGY}.csv" \
  --num_paths "${NUM_PATHS}" \
  --window_size "${WINDOW_SIZE}" \
  --scale "${SCALE}" \
  --is_training "${IS_TRAINING}" \
  --num_itrs "${NUM_ITRS}" \
  --train_epochs "${TRAIN_EPOCHS}" \
  --patience "${PATIENCE}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --learning_rate "${LR}" \
  --llm_model "${LLM_MODEL}" \
  --llm_layers "${LLM_LAYERS}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --num_refine_iters "${NUM_REFINE_ITERS}" \
  --add_failures "${ADD_FAILURES}" \
  --num_failures "${NUM_FAILURES}" \
  --method "${METHOD}" \
  --scenario "${SCENARIO}" \
  --exp_root "${EXP_ROOT}" \
  --checkpoint_path "${CKPT_DIR}" \
  "$@"
