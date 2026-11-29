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
OUTPUT="${OUTPUT:-$ROOT_DIR/runs/lora_chunk_imf_joint_r16a8}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
STAGE="${STAGE:-imf}"

if [[ -n "${IMF_FULL_INTERVAL_PROPORTION:-}" ]]; then
    echo "IMF_FULL_INTERVAL_PROPORTION was removed with the direct endpoint objective." >&2
    exit 1
fi

args=(
    -m haru.training.lora_train
    --model "$MODEL"
    --data "$DATA"
    --online-flexislm
    --output "$OUTPUT"
    --tensorboard-dir "${TENSORBOARD_DIR:-$OUTPUT/tensorboard}"
    --param-dtype "${PARAM_DTYPE:-bfloat16}"
    --stage "$STAGE"
    --teacher-steps "${TEACHER_STEPS:-16}"
    --imf-p-mean "${IMF_P_MEAN:--0.4}"
    --imf-p-std "${IMF_P_STD:-1.0}"
    --imf-fm-proportion "${IMF_FM_PROPORTION:-0.5}"
    --imf-norm-power "${IMF_NORM_POWER:-1.0}"
    --imf-norm-eps "${IMF_NORM_EPS:-0.01}"
    --epochs "${EPOCHS:-5}"
    --batch-size "${BATCH_SIZE:-4}"
    --accumulation "${ACCUMULATION:-2}"
    --num-workers "${NUM_WORKERS:-1}"
    --max-positions "${MAX_POSITIONS:-4096}"
    --validation-ratio "${VALIDATION_RATIO:-0.001}"
    --validation-interval "${VALIDATION_INTERVAL:-100}"
    --validation-batches "${VALIDATION_BATCHES:-5}"
    --save-interval "${SAVE_INTERVAL:-100}"
    --lr "${LEARNING_RATE:-5e-5}"
    --head-lr "${HEAD_LEARNING_RATE:-2e-6}"
    --head-lora-rank "${HEAD_LORA_RANK:-${LORA_RANK:-16}}"
    --head-lora-alpha "${HEAD_LORA_ALPHA:-${LORA_ALPHA:-8}}"
    --head-lora-targets "${HEAD_LORA_TARGETS:-ffn.gate_proj,ffn.up_proj,ffn.down_proj}"
    --text-weight "${TEXT_WEIGHT:-0.1}"
    --audio-weight "${AUDIO_WEIGHT:-0.9}"
    --lora-rank "${LORA_RANK:-16}"
    --lora-alpha "${LORA_ALPHA:-8}"
    --lora-dropout "${LORA_DROPOUT:-0.05}"
    --seed "${SEED:-42}"
)

if [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]]; then
    args+=(--gradient-checkpointing)
fi
if [[ "${AUDIO_HEAD_LORA:-1}" == "1" ]]; then
    args+=(--audio-head-lora)
else
    args+=(--no-audio-head-lora)
fi
if [[ "${EXPORT_MERGED:-1}" == "1" ]]; then
    args+=(--export-merged)
fi
if [[ -n "${RESUME:-}" ]]; then
    args+=(--resume "$RESUME")
fi
if [[ -n "${FLOW_CHECKPOINT:-}" ]]; then
    args+=(--flow-checkpoint "$FLOW_CHECKPOINT")
fi

if (( NPROC_PER_NODE > 1 )); then
    exec "$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" "${args[@]}" "$@"
else
    exec "$PYTHON_BIN" "${args[@]}" "$@"
fi
