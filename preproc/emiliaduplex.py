"""Convert local EmiliaDuplex QA shards to Haru explicit-frame manifests."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from transformers import AutoTokenizer

FRAME = 3200
SR = 24000
PAD = 248076
EOP = 248071

def convert(row, tokenizer, output, max_frames):
    if row["timing_status"] != "training_aligned":
        raise ValueError("unaligned")
    if row.get("sampling_weight", 0) <= 0:
        raise ValueError("zero_sampling_weight")
    audio = row.get("audio") or {}
    if not audio.get("bytes"):
        raise ValueError("missing_audio")
    pcm, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    if sr != 16000 or pcm.shape != (row["duration_samples"], 2):
        raise ValueError("invalid_stereo_clock")
    if not np.isfinite(pcm).all():
        raise ValueError("nonfinite_audio")
    # Non-speech context cannot be represented by the existing Haru input.
    if any(e.get("clock") == "model" and e.get("role") in
           ("user_text", "user_image", "tool_response", "backend")
           for e in (row.get("events") or [])):
        raise ValueError("unsupported_context")
    pcm = resample_poly(pcm, 3, 2, axis=0).astype(np.float32)
    n = math.ceil(len(pcm) / FRAME)
    if not 2 <= n <= max_frames:
        raise ValueError("duration_limit")
    pcm = np.pad(pcm, ((0, n * FRAME - len(pcm)), (0, 0)))
    tokens = [PAD] * n
    occupied = set()
    def frame_floor(sample):
        return int(sample) * SR // (16000 * FRAME)
    def frame_ceil(sample):
        return (int(sample) * SR + 16000 * FRAME - 1) // (16000 * FRAME)
    turns = row.get("turns") or []
    if not turns:
        raise ValueError("missing_turns")
    for turn in turns:
        text = (turn.get("assistant_text") or "").strip()
        if not text:
            continue
        # The transcript may include speech removed by interruption.
        # Do not train an unverified full transcript against truncated audio.
        if turn.get("interrupting_user_onset_frame") is not None or turn.get("yield_decision_frame") is not None:
            raise ValueError("interrupted_transcript_requires_alignment")
        if not turn.get("supervised"):
            raise ValueError("unsupervised_assistant_text")
        start = frame_floor(turn["assistant_start_sample"])
        end = min(n, frame_ceil(turn["assistant_end_sample"]))
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids or start < 1 or end <= start or len(ids) > end - start:
            raise ValueError("text_frame_capacity")
        span = set(range(start - 1, end))
        if occupied & span:
            raise ValueError("overlapping_assistant_chunks")
        occupied |= span
        tokens[start - 1] = EOP
        tokens[start:start + len(ids)] = ids
    if not occupied:
        raise ValueError("no_supervised_reply")
    key = hashlib.sha256(row["session_id"].encode()).hexdigest()
    user = f"audio/{key}.user.flac"
    model = f"audio/{key}.model.flac"
    sf.write(output / user, pcm[:, 0], SR, subtype="PCM_16")
    sf.write(output / model, pcm[:, 1], SR, subtype="PCM_16")
    return dict(task="duplex", user_audio=user, model_audio=model,
                frame_token_ids=tokens, session_id=row["session_id"],
                original_session_id=row.get("original_session_id"),
                parent_session_id=row.get("parent_session_id"),
                system_prompt="You are a helpful voice assistant.",
                language=row.get("language"))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-dir", "--local_dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--config", choices=["default", "validation"], default="default")
    p.add_argument("--language", default="en")
    p.add_argument("--model", default="higurashi-ai/Haru-4B")
    p.add_argument("--limit", type=int, default=100, help="0 means all accepted sessions")
    p.add_argument("--max-frames", type=int, default=480)
    a = p.parse_args()
    if a.limit < 0 or a.max_frames < 2:
        p.error("invalid limit or max-frames")
    root = a.local_dir / ("data" if a.config == "default" else a.config) / "qa"
    shards = sorted(root.rglob("*.parquet"))
    if not shards:
        raise SystemExit(f"No QA shards in {root}")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = a.output_dir / "manifest.jsonl"
    if manifest.exists():
        raise SystemExit("Output manifest already exists; choose a new output directory")
    (a.output_dir / "audio").mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    accepted, rejected, seen = 0, {}, set()
    with manifest.open("x", encoding="utf-8") as out:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    if row.get("language") != a.language or row["session_id"] in seen:
                        continue
                    seen.add(row["session_id"])
                    try:
                        item = convert(row, tokenizer, a.output_dir, a.max_frames)
                    except (ValueError, TypeError, KeyError) as exc:
                        reason = str(exc)
                        rejected[reason] = rejected.get(reason, 0) + 1
                        continue
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    accepted += 1
                    if a.limit and accepted >= a.limit:
                        break
                if a.limit and accepted >= a.limit:
                    break
            if a.limit and accepted >= a.limit:
                break
    report = dict(accepted=accepted, rejected=rejected, config=a.config,
                  alignment="coarse_response_chunk_v1", source=str(root))
    (a.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not accepted:
        raise SystemExit("No accepted sessions")

if __name__ == "__main__":
    main()
