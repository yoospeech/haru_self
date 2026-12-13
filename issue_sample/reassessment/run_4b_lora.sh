#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PROMPT="Treat the reference audio only as a demonstration of the speaker's voice and speaking style. Ignore its words, topic, meaning, and factual content. Do not continue, repeat, or answer based on the reference audio. Listen to the user's current audio and answer it independently and directly in English."
PYTHON_BIN=/home/ysw/Documents/anaconda3/envs/duplexgen/bin/python
export PYTHON_BIN GUIDANCE_SCALE=1.5 TEMPERATURE=0.7 TOP_K=25 SEED=42 RESPONSE_SECONDS=30
for model in base4b lora; do
  if [[ "$model" == base4b ]]; then checkpoint=higurashi-ai/Haru-4B; else checkpoint=runs/lora_chunk_imf_joint_r16a8/step-00000200; fi
  for ref in issue_sample/reassessment/????????_3s.wav issue_sample/reassessment/????????_10s.wav issue_sample/reassessment/????????_30s.wav; do
    [[ -f "$ref" ]] || continue
    stem="${ref##*/}"; stem="${stem%.wav}"
    out="issue_sample/reassessment/${model}_${stem}.wav"
    [[ -s "$out" ]] && continue
    SYSTEM_PROMPT="$PROMPT" TRANSCRIPT="${out%.wav}.jsonl" ./offline_inference.sh issue_sample/user_question.wav "$out" "$ref" "$checkpoint"
  done
done
