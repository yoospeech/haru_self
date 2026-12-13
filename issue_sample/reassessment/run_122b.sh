#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
VENV=/home/ysw/Documents/anaconda3/envs/vllm_omni/bin
CONFIG="$PWD/issue_sample/reassessment/haru_122b_nvfp4.yaml"
"$VENV/vllm" serve higurashi-ai/Haru-122B-A10B-Preview-NVFP4 --omni --deploy-config "$CONFIG" --stage-init-timeout 1800 --init-timeout 2400 > issue_sample/reassessment/server_122b.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for attempt in $(seq 1 240); do
  if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -30 issue_sample/reassessment/server_122b.log >&2
    exit 1
  fi
  sleep 5
done
curl -fsS http://localhost:8000/health >/dev/null
"$VENV/python" issue_sample/reassessment/run_122b.py
