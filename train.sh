#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/haru${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_DEFAULT_FP_FUSION="${TRITON_DEFAULT_FP_FUSION:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
MODEL="${MODEL:-higurashi-ai/Haru-4B}"
DATA="${DATA:-/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s}"
OUTPUT="${OUTPUT:-$ROOT_DIR/runs/flow}"
STAGE="${STAGE:-flow}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
ACCUMULATION="${ACCUMULATION:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_POSITIONS="${MAX_POSITIONS:-4096}"
VALIDATION_RATIO="${VALIDATION_RATIO:-0.001}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
HEAD_LEARNING_RATE="${HEAD_LEARNING_RATE:-1e-5}"
AUDIO_WEIGHT="${AUDIO_WEIGHT:-1.0}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-100}"
VALIDATION_BATCHES="${VALIDATION_BATCHES:-1}"
SEED="${SEED:-42}"

if [[ ! -d "$DATA/shards" ]]; then
    echo "FlexiSLM shards directory not found: $DATA/shards" >&2
    exit 1
fi
if [[ "$STAGE" != "flow" && "$STAGE" != "distill" ]]; then
    echo "STAGE must be flow or distill" >&2
    exit 1
fi
if [[ "$STAGE" == "distill" && -z "${FLOW_CHECKPOINT:-}" ]]; then
    echo "Distillation requires FLOW_CHECKPOINT=/path/to/flow/epoch-NNNN" >&2
    exit 1
fi

train_args=(
    -m haru.training.train
    --model "$MODEL"
    --data "$DATA"
    --online-flexislm
    --validation-ratio "$VALIDATION_RATIO"
    --output "$OUTPUT"
    --tensorboard-dir "${TENSORBOARD_DIR:-$OUTPUT/tensorboard}"
    --save-interval "${SAVE_INTERVAL:-100}"
    --stage "$STAGE"
    --epochs "$EPOCHS"
    --max-positions "$MAX_POSITIONS"
    --batch-size "$BATCH_SIZE"
    --accumulation "$ACCUMULATION"
    --num-workers "$NUM_WORKERS"
    --lr "$LEARNING_RATE"
    --head-lr "$HEAD_LEARNING_RATE"
    --audio-weight "$AUDIO_WEIGHT"
    --validation-interval "$VALIDATION_INTERVAL"
    --validation-batches "$VALIDATION_BATCHES"
    --seed "$SEED"
)

if [[ "$STAGE" == "distill" ]]; then
    train_args+=(--flow-checkpoint "$FLOW_CHECKPOINT")
fi
if [[ "${GRADIENT_CHECKPOINTING:-0}" == "1" ]]; then
    train_args+=(--gradient-checkpointing)
fi
if [[ "${TRAIN_BACKBONE:-0}" == "1" ]]; then
    train_args+=(--train-backbone)
fi
if [[ "${TRAIN_AUDIO_PROJECTORS:-0}" == "1" ]]; then
    train_args+=(--train-audio-projectors)
fi
if [[ "${HEAD_ONLY:-0}" == "1" ]]; then
    train_args+=(--head-only)
fi
if [[ "${LOG_GRADIENT_NORMS:-1}" == "1" ]]; then
    train_args+=(--log-gradient-norms)
fi
if [[ -n "${LORA_RANK:-}" ]]; then
    train_args+=(--lora-rank "$LORA_RANK" --lora-alpha "${LORA_ALPHA:-16}")
fi

echo "stage=$STAGE gpus=$NPROC_PER_NODE data=$DATA output=$OUTPUT"
if (( NPROC_PER_NODE > 1 )); then
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" "${train_args[@]}" "$@"
else
    exec "$PYTHON_BIN" "${train_args[@]}" "$@"
fi
