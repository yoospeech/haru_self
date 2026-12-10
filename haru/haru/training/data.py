"""Pre-encoded and dataset-specific online inputs for Haru training."""
import hashlib
import json
import logging
import math
from pathlib import Path
import random

import torch
from safetensors.torch import load_file

from ..audio import load_audio
from ..prompt import build_prompt, prompt_length
from .audio_filter import MAX_AUDIO_SECONDS, is_long_audio

FIELDS = ('tokens', 'model_latents', 'user_latents', 'model_mask', 'user_mask', 'loss_mask')
FLEXISLM_SYSTEM_PROMPT = 'Some English samples.'


def validate(example, config):
    if set(example) != set(FIELDS):
        raise ValueError(f'example must contain exactly {FIELDS}')
    tokens = example['tokens']
    if tokens.ndim != 1 or len(tokens) < 2 or tokens.dtype != torch.int64:
        raise ValueError('tokens must be int64 [T], T >= 2')
    n = len(tokens)
    if (tokens < 0).any() or (tokens >= config.lm['vocab_size']).any():
        raise ValueError('token outside vocabulary')
    for key in ('model_latents', 'user_latents'):
        x = example[key]
        if x.shape != (n, config.latent_dim) or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f'{key} must be finite float [T, latent_dim]')
    for key in ('model_mask', 'user_mask', 'loss_mask'):
        if example[key].shape != (n,) or example[key].dtype != torch.bool:
            raise ValueError(f'{key} must be bool [T]')
    if example['loss_mask'][0]:
        raise ValueError('position 0 cannot be a next-frame target')
    if not example['loss_mask'][1:].any():
        raise ValueError('example has no next-frame targets')
    return example


class FrameDataset(torch.utils.data.Dataset):
    def __init__(self, directory, config, max_positions):
        self.files = sorted(Path(directory).glob('*.safetensors'))
        if not self.files:
            raise ValueError(f'no examples in {directory}')
        self.config, self.max_positions = config, max_positions

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = validate(load_file(str(self.files[index])), self.config)
        if len(sample['tokens']) > self.max_positions:
            raise ValueError(f'{self.files[index]} exceeds max_positions; segment before preprocessing')
        return sample


def _split_value(key, seed):
    digest = hashlib.sha256(f'split:{seed}:{key}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def _pad_frames(audio, frame_samples):
    frames = math.ceil(len(audio) / frame_samples)
    if frames < 1:
        raise ValueError('decoded audio is empty')
    result = torch.zeros(frames * frame_samples)
    result[:len(audio)] = torch.from_numpy(audio)
    return result, frames


class OnlineAudioDataset(torch.utils.data.Dataset):
    """Marker for datasets materialized by the shared GPU codec path."""


class FlexiSLMOnlineDataset(OnlineAudioDataset):
    """Read original FlexiSLM WAV files and construct aligned turns per epoch."""

    def __init__(self, source, config, tokenizer, max_positions, split='train',
                 validation_ratio=0.02, seed=42, gap_frames=1,
                 reference_probability=1.0, reference_min_seconds=2.0,
                 reference_max_seconds=4.0):
        if split not in ('train', 'validation'):
            raise ValueError("split must be 'train' or 'validation'")
        self.source = Path(source).expanduser().resolve()
        shards = self.source / 'shards'
        files = sorted(shards.glob('*.json'))
        if not files:
            raise ValueError(f'no extracted JSON metadata found under {shards}')
        want_validation = split == 'validation'
        self.files = [path for path in files
                      if (_split_value(path.stem, seed) < validation_ratio) == want_validation]
        before_filter = len(self.files)
        self.files = [path for path in self.files
                      if not any(is_long_audio(path.with_name(f'{path.stem}.{role}.wav'))
                                 for role in ('question', 'response'))]
        logging.getLogger(__name__).info(
            'FlexiSLM %s: excluded %d samples with audio >= %d seconds; retained %d',
            split, before_filter - len(self.files), MAX_AUDIO_SECONDS, len(self.files))
        if not self.files:
            raise ValueError(f'FlexiSLM {split} split is empty after audio duration filtering')
        self.config = config
        self.tokenizer = tokenizer
        self.max_positions = max_positions
        self.gap_frames = gap_frames
        self.reference_probability = reference_probability
        self.reference_min_seconds = reference_min_seconds
        self.reference_max_seconds = reference_max_seconds
        self.seed = seed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        metadata_path = self.files[index]
        row = json.loads(metadata_path.read_text())
        if row.get('schema_version') != 's2s_webdataset.v2':
            raise ValueError(f'{metadata_path}: unsupported schema')
        key = str(row.get('key', ''))
        if key != metadata_path.stem or not isinstance(row.get('response_text'), str):
            raise ValueError(f'{metadata_path}: invalid key or response_text')
        question_path = metadata_path.parent / f'{key}.question.wav'
        response_path = metadata_path.parent / f'{key}.response.wav'
        if not question_path.is_file() or not response_path.is_file():
            raise ValueError(f'{metadata_path}: question or response WAV is missing')
        question, question_frames = _pad_frames(
            load_audio(question_path, self.config.sample_rate), self.config.frame_samples)
        response_raw = load_audio(response_path, self.config.sample_rate)
        response, response_frames = _pad_frames(response_raw, self.config.frame_samples)
        token_ids = self.tokenizer.encode(row['response_text'], add_special_tokens=False).ids
        if not token_ids:
            raise ValueError(f'{metadata_path}: response text produced no tokens')
        if len(token_ids) > response_frames:
            raise ValueError(f'{metadata_path}: text tokens do not fit in response frames')
        # Reference selection is stable across workers and epochs.
        digest = hashlib.sha256(f'{self.seed}:{row.get("sample_id", key)}'.encode()).digest()
        generator = random.Random(int.from_bytes(digest[:8], 'big'))
        duration = len(response_raw) / self.config.sample_rate
        reference = None
        if (duration >= self.reference_min_seconds and
                generator.random() < self.reference_probability):
            seconds = generator.uniform(
                self.reference_min_seconds, min(self.reference_max_seconds, duration))
            count = min(len(response_raw), max(1, round(seconds * self.config.sample_rate)))
            start = generator.randint(0, len(response_raw) - count)
            reference = torch.from_numpy(response_raw[start:start + count].copy())

        # One complete response is a coarse chunk. Without chunk timestamps,
        # truncating its audio cannot preserve the text/audio correspondence.
        prompt_frames = prompt_length(
            self.tokenizer, FLEXISLM_SYSTEM_PROMPT,
            len(reference) if reference is not None else 0,
            False, self.config.frame_samples)
        timeline_budget = self.max_positions - prompt_frames
        response_budget = timeline_budget - self.gap_frames - 1
        if response_budget < 1:
            raise ValueError(f'{metadata_path}: max_positions leaves no room for audio')
        if response_frames > response_budget:
            raise ValueError(f'{metadata_path}: complete response chunk exceeds max_positions; '
                             'segment with audio/text chunk boundaries first')
        question_budget = timeline_budget - self.gap_frames - response_frames
        if question_frames > question_budget:
            question_frames = question_budget
            question = question[-question_frames * self.config.frame_samples:]

        response_start = question_frames + self.gap_frames
        total_frames = response_start + response_frames
        tokens = torch.full((total_frames,), self.config.pad_token_id, dtype=torch.long)
        tokens[response_start - 1] = self.config.eop_token_id
        # Contiguous text, followed by PAD while the response audio continues.
        # This turn-level fallback does not claim Haru's unpublished chunking recipe.
        tokens[response_start:response_start + len(token_ids)] = torch.tensor(token_ids)
        return {
            'tokens': tokens,
            'question': question,
            'response': response,
            'question_frames': question_frames,
            'response_frames': response_frames,
            'reference': reference,
            'system_prompt': FLEXISLM_SYSTEM_PROMPT,
            'source': str(metadata_path),
        }


class EmiliaDuplexOnlineDataset(OnlineAudioDataset):
    """Read a converted EmiliaDuplex manifest and its synchronized channels."""

    def __init__(self, source, config, max_positions):
        self.source = Path(source).expanduser().resolve()
        manifest = self.source / 'manifest.jsonl'
        if not manifest.is_file():
            raise ValueError(f'no manifest.jsonl in {self.source}')
        self.rows = []
        for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{manifest}:{line_number}: invalid JSON') from exc
            if row.get('task', 'duplex') != 'duplex':
                raise ValueError(f'{manifest}:{line_number}: expected duplex task')
            self.rows.append((line_number, row))
        if not self.rows:
            raise ValueError(f'no examples in {manifest}')
        self.config, self.max_positions = config, max_positions

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        line_number, row = self.rows[index]
        source = f'{self.source / "manifest.jsonl"}:{line_number}'
        try:
            tokens = torch.tensor(row['frame_token_ids'], dtype=torch.long)
            user_path = self.source / row['user_audio']
            model_path = self.source / row['model_audio']
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{source}: invalid online manifest row') from exc
        n = len(tokens)
        if n < 2 or n > self.max_positions:
            raise ValueError(f'{source}: frame count is outside max_positions')
        expected = n * self.config.frame_samples
        user_audio = torch.from_numpy(load_audio(user_path, self.config.sample_rate))
        model_audio = torch.from_numpy(load_audio(model_path, self.config.sample_rate))
        if len(user_audio) != expected or len(model_audio) != expected:
            raise ValueError(f'{source}: synchronized audio length does not match frame tokens')
        return {
            'tokens': tokens,
            'user_audio': user_audio,
            'model_audio': model_audio,
            'reference': None,
            'system_prompt': row.get('system_prompt', ''),
            'source': source,
        }


class OnlineCollator:
    """Keep variable-length waveforms as a list until GPU codec extraction."""

    def __call__(self, examples):
        return examples


@torch.no_grad()
def materialize_online_batch(examples, model, max_positions):
    """Encode one raw online batch on the model's codec device."""
    frame = model.config.frame_samples
    users, assistants, frame_counts = [], [], []
    for raw in examples:
        n = len(raw['tokens'])
        if 'user_audio' in raw:
            user_audio, model_audio = raw['user_audio'], raw['model_audio']
        else:
            question, response = raw['question'], raw['response']
            gap_frames = n - raw['question_frames'] - raw['response_frames']
            gap = torch.zeros(frame * gap_frames)
            user_audio = torch.cat((question, gap, torch.zeros_like(response)))
            model_audio = torch.cat((torch.zeros_like(question), gap, response))
        if len(user_audio) != n * frame or len(model_audio) != n * frame:
            raise ValueError(f"{raw['source']}: audio length does not match frame tokens")
        users.append(user_audio)
        assistants.append(model_audio)
        frame_counts.append(n)

    # Right padding is safe for the causal codec: outputs before each original
    # stream boundary do not depend on padded future samples. Two batched calls
    # replace two codec calls per example.
    max_samples = max(len(waveform) for waveform in users)
    pad = lambda waveform: torch.nn.functional.pad(waveform, (0, max_samples - len(waveform)))
    user_batch = model.codec.encode(torch.stack([pad(waveform) for waveform in users])).float()
    model_batch = model.codec.encode(torch.stack([pad(waveform) for waveform in assistants])).float()

    encoded = []
    for row, raw in enumerate(examples):
        n = frame_counts[row]
        user_latents = user_batch[row, :n]
        model_latents = model_batch[row, :n]
        if len(user_latents) != n or len(model_latents) != n:
            raise ValueError(f"{raw['source']}: codec frame count mismatch")
        prompt = build_prompt(model.config, model.codec, model.tokenizer,
                              system_prompt=raw.get('system_prompt', ''),
                              reference=raw['reference'])
        p = prompt.length
        if p + n > max_positions:
            raise ValueError(f"{raw['source']} exceeds max_positions including voice reference")
        device = model.device
        # DuplexSession always feeds both audio streams back into the model,
        # including encoded silence while the other speaker is active.  Train
        # that same timeline and supervise PAD/silence before the response so
        # an adapted head learns to wait instead of speaking over the user.
        timeline = torch.ones(n, dtype=torch.bool, device=device)
        example = {
            'tokens': torch.cat((prompt.tokens, raw['tokens'].to(device))),
            'model_latents': torch.cat((prompt.model_latents, model_latents)),
            'user_latents': torch.cat((prompt.user_latents, user_latents)),
            'model_mask': torch.cat((prompt.model_mask, timeline)),
            'user_mask': torch.cat((prompt.user_mask, timeline)),
            'loss_mask': torch.cat((torch.zeros(p, dtype=torch.bool, device=device),
                                    timeline)),
        }
        encoded.append(validate(example, model.config))
    return FrameCollator(model.config.pad_token_id, model.config.latent_dim)(encoded)


class FrameCollator:
    """Right-pad variable-length examples and return one dense batch.

    Text PAD is only storage padding where ``attention_mask`` is false. Real
    timeline PAD tokens retain a true attention/loss mask and remain targets.
    """

    def __init__(self, pad_token_id, latent_dim):
        self.pad_token_id = int(pad_token_id)
        self.latent_dim = int(latent_dim)

    def __call__(self, examples):
        if not examples:
            raise ValueError('cannot collate an empty batch')
        device = examples[0]['tokens'].device
        lengths = torch.tensor([len(x['tokens']) for x in examples], dtype=torch.long, device=device)
        batch_size, width = len(examples), int(lengths.max())
        batch = {
            'tokens': torch.full((batch_size, width), self.pad_token_id, dtype=torch.long, device=device),
            'model_latents': torch.zeros(batch_size, width, self.latent_dim, device=device),
            'user_latents': torch.zeros(batch_size, width, self.latent_dim, device=device),
            'model_mask': torch.zeros(batch_size, width, dtype=torch.bool, device=device),
            'user_mask': torch.zeros(batch_size, width, dtype=torch.bool, device=device),
            'loss_mask': torch.zeros(batch_size, width, dtype=torch.bool, device=device),
            'attention_mask': torch.zeros(batch_size, width, dtype=torch.bool, device=device),
            'lengths': lengths,
        }
        for row, (example, length) in enumerate(zip(examples, lengths.tolist())):
            for key in FIELDS:
                batch[key][row, :length] = example[key]
            batch['attention_mask'][row, :length] = True
        return batch


def make_dataloader(dataset, config, batch_size, shuffle, num_workers=0, generator=None, sampler=None):
    """Build the canonical loader used by both training and validation."""
    options = {}
    if num_workers > 0:
        # The training process has already initialized the CUDA model. Forking
        # after CUDA initialization can deadlock, so workers must start clean.
        options['multiprocessing_context'] = 'spawn'
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=(OnlineCollator() if isinstance(dataset, OnlineAudioDataset)
                    else FrameCollator(config.pad_token_id, config.latent_dim)),
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        # A loader is rebuilt by each CLI invocation and validation is short;
        # non-persistent workers also make repeated in-process runs terminate.
        persistent_workers=False,
        **options,
    )
