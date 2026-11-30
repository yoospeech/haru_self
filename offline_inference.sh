#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/haru${PYTHONPATH:+:$PYTHONPATH}"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 INPUT.wav [OUTPUT.wav] [REFERENCE.wav] [MODEL]" >&2
    echo "MODEL may be a merged model or a LoRA adapter checkpoint." >&2
    echo "Example: $0 user.wav generated/reply.wav voice.wav runs/lora/step-00001500" >&2
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
INPUT="$1"
OUTPUT="${2:-$ROOT_DIR/generated/reply.wav}"
REFERENCE="${3:-${REFERENCE:-}}"
MODEL="${4:-${MODEL:-higurashi-ai/Haru-4B}}"
ADAPTER="${ADAPTER:-}"
DEVICE="${DEVICE:-cuda}"

# Adapter-only training checkpoints do not contain config/model/tokenizer.
# Accept one in the MODEL position and attach it to BASE_MODEL automatically.
if [[ -f "$MODEL/adapter_config.json" && -f "$MODEL/lora.safetensors" &&
      ! -f "$MODEL/model.safetensors" ]]; then
    ADAPTER="$MODEL"
    MODEL="${BASE_MODEL:-higurashi-ai/Haru-4B}"
fi

if [[ -n "${GUIDANCE_SCALE:-}" ]]; then
    GUIDANCE_SCALE="$GUIDANCE_SCALE"
elif [[ -n "$ADAPTER" ]]; then
    GUIDANCE_SCALE="1.0"
elif [[ "$MODEL" == "higurashi-ai/Haru-4B" ]]; then
    GUIDANCE_SCALE="1.5"
else
    GUIDANCE_SCALE="1.0"
fi
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_K="${TOP_K:-25}"
SEED="${SEED:-42}"
CODEC_BACKEND="${CODEC_BACKEND:-auto}"

if [[ ! -f "$INPUT" ]]; then
    echo "Input audio not found: $INPUT" >&2
    exit 1
fi
if [[ -n "$REFERENCE" && ! -f "$REFERENCE" ]]; then
    echo "Reference audio not found: $REFERENCE" >&2
    exit 1
fi
if [[ -n "$ADAPTER" &&
      ( ! -f "$ADAPTER/adapter_config.json" || ! -f "$ADAPTER/lora.safetensors" ) ]]; then
    echo "LoRA adapter files not found in: $ADAPTER" >&2
    exit 1
fi

mkdir -p "$(dirname -- "$OUTPUT")"
inference_args=(
    -m haru.run_inference
    "$INPUT"
    "$OUTPUT"
    --model "$MODEL"
    --device "$DEVICE"
    --guidance-scale "$GUIDANCE_SCALE"
    --temperature "$TEMPERATURE"
    --top-k "$TOP_K"
    --seed "$SEED"
    --codec-backend "$CODEC_BACKEND"
    --response-seconds "${RESPONSE_SECONDS:-30}"
)

if [[ -n "$REFERENCE" ]]; then
    inference_args+=(--reference "$REFERENCE")
fi
if [[ -n "$ADAPTER" ]]; then
    inference_args+=(--adapter "$ADAPTER")
fi
if [[ -n "${SYSTEM_PROMPT_FILE:-}" ]]; then
    inference_args+=(--system-prompt-file "$SYSTEM_PROMPT_FILE")
elif [[ -n "${SYSTEM_PROMPT:-}" ]]; then
    inference_args+=(--system-prompt "$SYSTEM_PROMPT")
fi
if [[ "${STEREO:-0}" == "1" ]]; then
    inference_args+=(--stereo)
fi
if [[ -n "${TRANSCRIPT:-}" ]]; then
    inference_args+=(--transcript "$TRANSCRIPT")
fi

exec "$PYTHON_BIN" "${inference_args[@]}" "${@:5}"
