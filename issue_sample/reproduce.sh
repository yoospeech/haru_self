#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAMPLE_DIR="$ROOT_DIR/issue_sample"

GUIDANCE_SCALE=1.5 \
SYSTEM_PROMPT="Treat the reference audio only as a demonstration of the speaker's voice and speaking style. Ignore its words, topic, meaning, and factual content. Do not continue, repeat, or answer based on the reference audio. Listen to the user's current audio and answer it independently and directly in English." \
TRANSCRIPT="$SAMPLE_DIR/reproduced_transcript.jsonl" \
"$ROOT_DIR/offline_inference.sh" \
  "$SAMPLE_DIR/user_question.wav" \
  "$SAMPLE_DIR/reproduced_response.wav" \
  "$SAMPLE_DIR/unrelated_reference_3s.wav"
