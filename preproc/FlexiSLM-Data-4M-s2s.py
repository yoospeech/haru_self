#!/usr/bin/env python3
"""Convert extracted FlexiSLM-Data-4M-s2s turns into a Haru aligned manifest.

The source contains a user question followed by an assistant response, not
simultaneous duplex audio. This converter builds a synchronized timeline:

    user:  [question audio][gap/silence][silence................]
    model: [silence.......][gap/silence][response audio.........]
    loss:  [false.........][false......][true...................]

It writes paired 24 kHz FLAC files and frame-level stream/loss masks consumed
by ``python -m haru.training.prepare``. Source files are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import soundfile as sf

from haru.audio import load_audio
from haru.config import HaruConfig
from haru.models.loaders import load_tokenizer, resolve_checkpoint
from haru.training.audio_filter import MAX_AUDIO_SECONDS, is_long_audio


DEFAULT_SOURCE = Path('/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s')


def validation_split(sample_id: str, ratio: float, seed: int) -> bool:
    """Assign a sample to validation reproducibly without depending on file order."""
    digest = hashlib.sha256(f'split:{seed}:{sample_id}'.encode()).digest()
    value = int.from_bytes(digest[:8], 'big') / 2**64
    return value < ratio


def frame_pad(audio: np.ndarray, frame_samples: int) -> tuple[np.ndarray, int]:
    frames = math.ceil(len(audio) / frame_samples)
    if frames < 1:
        raise ValueError('decoded audio is empty')
    padded = np.zeros(frames * frame_samples, dtype=np.float32)
    padded[:len(audio)] = audio
    return padded, frames


def place_tokens(text: str, tokenizer, pad_id: int, eop_id: int,
                 question_frames: int, gap_frames: int, response_frames: int) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError('response text produced no tokens')
    if len(ids) > response_frames:
        raise ValueError(f'{len(ids)} text tokens do not fit in {response_frames} response frames')
    response_start = question_frames + gap_frames
    tokens = [pad_id] * (response_start + response_frames)
    tokens[response_start - 1] = eop_id
    tokens[response_start:response_start + len(ids)] = [int(token) for token in ids]
    return tokens


def reference_crop(audio: np.ndarray, sample_rate: int, sample_id: str, seed: int,
                   probability: float, minimum_seconds: float, maximum_seconds: float):
    """Deterministic random crop; the original target audio remains unchanged."""
    digest = hashlib.sha256(f'{seed}:{sample_id}'.encode()).digest()
    generator = random.Random(int.from_bytes(digest[:8], 'big'))
    duration = len(audio) / sample_rate
    if duration < minimum_seconds or generator.random() >= probability:
        return None
    crop_seconds = generator.uniform(minimum_seconds, min(maximum_seconds, duration))
    crop_samples = min(len(audio), max(1, round(crop_seconds * sample_rate)))
    start = generator.randint(0, len(audio) - crop_samples)
    return audio[start:start + crop_samples], start, start + crop_samples


def convert_row(metadata_path: Path, audio_dir: Path, tokenizer, config: HaruConfig,
                gap_frames: int, max_conversation_frames: int, reference_probability: float = 1.0,
                reference_min_seconds: float = 2.0, reference_max_seconds: float = 4.0,
                seed: int = 42) -> dict:
    row = json.loads(metadata_path.read_text())
    if row.get('schema_version') != 's2s_webdataset.v2':
        raise ValueError(f"unsupported schema {row.get('schema_version')!r}")
    required = {'key', 'sample_id', 'question_text', 'response_text', 'audios'}
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f'missing metadata fields {missing}')
    key = str(row['key'])
    if key != metadata_path.stem:
        raise ValueError(f'metadata key {key!r} does not match filename')
    question_path = metadata_path.parent / f'{key}.question.wav'
    response_path = metadata_path.parent / f'{key}.response.wav'
    if not response_path.is_file():
        response_path = metadata_path.parent / f'{key}.response.mp3'
    if not question_path.is_file() or not response_path.is_file():
        raise ValueError('question or response audio is missing')
    for path in (question_path, response_path):
        if is_long_audio(path):
            raise ValueError(f'{path.name}: audio duration >= {MAX_AUDIO_SECONDS} seconds')

    question, q_frames = frame_pad(load_audio(question_path, config.sample_rate), config.frame_samples)
    response_raw = load_audio(response_path, config.sample_rate)
    crop = reference_crop(response_raw, config.sample_rate, str(row['sample_id']), seed,
                          reference_probability, reference_min_seconds, reference_max_seconds)
    response, r_frames = frame_pad(response_raw, config.frame_samples)
    total_frames = q_frames + gap_frames + r_frames
    if max_conversation_frames and total_frames > max_conversation_frames:
        raise ValueError(f'{total_frames} frames exceed limit {max_conversation_frames}')
    tokens = place_tokens(row['response_text'], tokenizer, config.pad_token_id, config.eop_token_id,
                          q_frames, gap_frames, r_frames)

    gap = np.zeros(gap_frames * config.frame_samples, dtype=np.float32)
    user = np.concatenate((question, gap, np.zeros_like(response)))
    model = np.concatenate((np.zeros_like(question), gap, response))
    user_name, model_name = f'{key}.user.flac', f'{key}.model.flac'
    prompt_name = f'{key}.prompt.flac' if crop is not None else None
    user_path, model_path = audio_dir / user_name, audio_dir / model_name
    user_temp = user_path.with_name(user_path.stem + '.tmp.flac')
    model_temp = model_path.with_name(model_path.stem + '.tmp.flac')
    prompt_path = audio_dir / prompt_name if prompt_name else None
    prompt_temp = prompt_path.with_name(prompt_path.stem + '.tmp.flac') if prompt_path else None
    try:
        sf.write(user_temp, user, config.sample_rate, format='FLAC', subtype='PCM_16')
        sf.write(model_temp, model, config.sample_rate, format='FLAC', subtype='PCM_16')
        if crop is not None:
            sf.write(prompt_temp, crop[0], config.sample_rate, format='FLAC', subtype='PCM_16')
        user_temp.replace(user_path)
        model_temp.replace(model_path)
        if crop is not None:
            prompt_temp.replace(prompt_path)
    except BaseException:
        for path in (user_temp, model_temp, prompt_temp, user_path, model_path, prompt_path):
            if path is not None:
                path.unlink(missing_ok=True)
        raise
    response_start = q_frames + gap_frames
    result = {
        'task': 'duplex',
        'user_audio': f'audio/{user_name}',
        'model_audio': f'audio/{model_name}',
        'frame_token_ids': tokens,
        # Live duplex inference feeds encoded silence on the inactive stream
        # and predicts every frame.  Preserve that contract during training so
        # PAD/model-silence targets teach the model to wait for the user.
        'frame_user_mask': [True] * total_frames,
        'frame_model_mask': [True] * total_frames,
        'frame_loss_mask': [True] * total_frames,
        'source_key': key,
        'source_sample_id': row['sample_id'],
        'question_text': row['question_text'],
        'response_text': row['response_text'],
    }
    if crop is not None:
        result.update(
            reference_audio=f'audio/{prompt_name}',
            reference_source='random_crop_included_in_full_target',
            reference_start_sample=crop[1],
            reference_end_sample=crop[2],
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='higurashi-ai/Haru-4B',
                        help='Haru checkpoint or repository used only for config/tokenizer')
    parser.add_argument('--manifest-name', default='validation.jsonl')
    parser.add_argument('--validation-ratio', type=float, default=0.0,
                        help='when greater than 0, write train.jsonl and validation.jsonl '
                             'using a deterministic sample_id split')
    parser.add_argument('--gap-frames', type=int, default=1)
    parser.add_argument('--max-conversation-frames', type=int, default=480,
                        help='0 disables the limit; leave room for the prompt under max_positions')
    parser.add_argument('--limit', type=int, default=0, help='process at most N metadata rows')
    parser.add_argument('--reference-probability', type=float, default=1.0)
    parser.add_argument('--reference-min-seconds', type=float, default=2.0)
    parser.add_argument('--reference-max-seconds', type=float, default=4.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--strict', action='store_true', help='stop on the first rejected sample')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must not already exist')
    if Path(args.manifest_name).name != args.manifest_name or not args.manifest_name.endswith('.jsonl'):
        parser.error('manifest-name must be a plain .jsonl filename')
    if args.gap_frames < 1 or args.max_conversation_frames < 0 or args.limit < 0:
        parser.error('gap-frames must be >= 1; limits cannot be negative')
    if not 0 <= args.validation_ratio < 1:
        parser.error('validation-ratio must be >= 0 and < 1')
    if (not 0 <= args.reference_probability <= 1 or args.reference_min_seconds <= 0 or
            args.reference_max_seconds < args.reference_min_seconds):
        parser.error('invalid reference probability or duration range')
    source = args.source.expanduser().resolve()
    shards = source / 'shards'
    metadata_files = sorted(shards.glob('*.json'))
    if not metadata_files:
        parser.error(f'no extracted JSON metadata found under {shards}')
    if args.limit:
        metadata_files = metadata_files[:args.limit]

    checkpoint = resolve_checkpoint(args.model)
    config = HaruConfig.from_file(checkpoint / 'config.json')
    tokenizer = load_tokenizer(str(checkpoint))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{args.output.name}.', dir=args.output.parent))
    accepted, rejected = [], []
    try:
        audio_dir = staging / 'audio'
        audio_dir.mkdir()
        for metadata_path in metadata_files:
            try:
                accepted.append(convert_row(metadata_path, audio_dir, tokenizer, config,
                                            args.gap_frames, args.max_conversation_frames,
                                            args.reference_probability, args.reference_min_seconds,
                                            args.reference_max_seconds, args.seed))
            except Exception as error:
                rejected.append({'file': metadata_path.name, 'error': str(error)})
                if args.strict:
                    raise
        if not accepted:
            raise RuntimeError('no samples were accepted')
        if args.validation_ratio:
            validation = [row for row in accepted if validation_split(
                str(row['source_sample_id']), args.validation_ratio, args.seed)]
            train = [row for row in accepted if not validation_split(
                str(row['source_sample_id']), args.validation_ratio, args.seed)]
            if not train or not validation:
                raise RuntimeError(
                    'deterministic split produced an empty train or validation manifest; '
                    'increase --limit/data size or adjust --validation-ratio')
            manifests = {'train.jsonl': train, 'validation.jsonl': validation}
        else:
            manifests = {args.manifest_name: accepted}
            train, validation = accepted, []
        for name, rows in manifests.items():
            (staging / name).write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        report = {
            'source': str(source),
            'model': args.model,
            'schema_version': 'haru_flexislm_s2s.v1',
            'alignment_method': 'response_chunk_v1',
            'reference_policy': 'deterministic_random_crop_included_in_full_target',
            'reference_probability': args.reference_probability,
            'reference_seconds': [args.reference_min_seconds, args.reference_max_seconds],
            'seed': args.seed,
            'validation_ratio': args.validation_ratio,
            'split_key': 'source_sample_id' if args.validation_ratio else None,
            'sample_rate': config.sample_rate,
            'frame_samples': config.frame_samples,
            'gap_frames': args.gap_frames,
            'max_conversation_frames': args.max_conversation_frames,
            'max_audio_seconds_exclusive': MAX_AUDIO_SECONDS,
            'examined': len(metadata_files),
            'accepted': len(accepted),
            'train': len(train),
            'validation': len(validation),
            'rejected': len(rejected),
            'rejections': rejected,
        }
        (staging / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        staging.rename(args.output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({'output': str(args.output), 'accepted': len(accepted),
                      'train': len(train), 'validation': len(validation),
                      'rejected': len(rejected)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
