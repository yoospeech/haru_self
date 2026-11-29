"""Encode synchronized mono audio pairs and explicit frame text from JSONL."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..audio import load_audio
from ..models.haru import HaruModel
from ..prompt import build_prompt
from .data import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = HaruModel.from_pretrained(args.model, device=args.device, dtype=torch.float32)
    # Some oneDNN/xbyak builds reject the codec's long grouped-convolution
    # shapes on CPU. Portable PyTorch kernels are slower but reliable here.
    if model.device.type == 'cpu':
        torch.backends.mkldnn.enabled = False
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.manifest.resolve().parent
    task_counts = {}
    for index, line in enumerate(args.manifest.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        task = row.get('task', 'duplex')
        task_counts[task] = task_counts.get(task, 0) + 1
        if task == 'text_rehearsal':
            unexpected = [key for key in ('user_audio', 'model_audio', 'frame_token_ids') if key in row]
            if unexpected:
                raise ValueError(f'line {index + 1}: text_rehearsal does not accept {unexpected}')
            if not isinstance(row.get('text'), str) or not row['text']:
                raise ValueError(f'line {index + 1}: text_rehearsal requires nonempty text')
            ids = torch.tensor(model.tokenizer.encode(row['text'], add_special_tokens=False).ids,
                               dtype=torch.long, device=model.device)
            if len(ids) < 2:
                raise ValueError(f'line {index + 1}: text_rehearsal needs at least two tokens')
            n = len(ids)
            example = {
                'tokens': ids,
                'model_latents': torch.zeros(n, model.config.latent_dim, device=model.device),
                'user_latents': torch.zeros(n, model.config.latent_dim, device=model.device),
                'model_mask': torch.zeros(n, device=model.device, dtype=torch.bool),
                'user_mask': torch.zeros(n, device=model.device, dtype=torch.bool),
                'loss_mask': torch.arange(n, device=model.device) > 0,
            }
            validate(example, model.config)
            save_file({key: value.cpu().contiguous() for key, value in example.items()},
                      str(args.output / f'{index:08d}.safetensors'))
            continue
        requirements = {
            'duplex': ('user_audio', 'model_audio'),
            'asr': ('user_audio',),
            'speech_continuation': ('model_audio',),
        }
        if task not in requirements:
            raise ValueError(f'line {index + 1}: unknown task {task!r}')
        missing = [key for key in requirements[task] if not row.get(key)]
        if missing:
            raise ValueError(f'line {index + 1}: {task} requires {missing}')
        forbidden = {
            'duplex': (),
            'asr': ('model_audio',),
            'speech_continuation': ('user_audio',),
        }[task]
        present_forbidden = [key for key in forbidden if row.get(key)]
        if present_forbidden:
            raise ValueError(f'line {index + 1}: {task} does not accept {present_forbidden}')
        streams = {}
        for key in ('user_audio', 'model_audio'):
            if row.get(key):
                waveform = torch.from_numpy(load_audio(root / row[key], model.config.sample_rate))
                if not len(waveform) or not torch.isfinite(waveform).all():
                    raise ValueError(f'line {index + 1}: {key} must be finite and nonempty')
                streams[key] = waveform
        lengths = {len(waveform) for waveform in streams.values()}
        if len(lengths) != 1:
            raise ValueError(f'line {index + 1}: audio streams must have identical length')
        # Means are deterministic; do not normalize here (model.embed does that).
        encoded = {key: model.codec.encode(waveform)[0].float() for key, waveform in streams.items()}
        frame_counts = {len(latents) for latents in encoded.values()}
        if len(frame_counts) != 1:
            raise ValueError(f'line {index + 1}: encoded streams must have identical frame counts')
        n = frame_counts.pop()
        zero = torch.zeros(n, model.config.latent_dim, device=model.device)
        ul = encoded.get('user_audio', zero)
        ml = encoded.get('model_audio', zero)
        if not isinstance(row.get('frame_token_ids'), list) or any(type(x) is not int for x in row['frame_token_ids']):
            raise ValueError('frame_token_ids must be a list of integers')
        ids = torch.tensor(row['frame_token_ids'], dtype=torch.long, device=model.device)
        if ids.ndim != 1 or len(ids) != n:
            raise ValueError(f'line {index + 1}: one text token per codec frame required')
        frame_masks = {}
        defaults = {
            'frame_model_mask': 'model_audio' in streams,
            'frame_user_mask': 'user_audio' in streams,
            'frame_loss_mask': True,
        }
        for key, default in defaults.items():
            values = row.get(key)
            if values is None:
                frame_masks[key] = torch.full((n,), default, device=model.device, dtype=torch.bool)
            elif (not isinstance(values, list) or len(values) != n or
                  any(type(value) is not bool for value in values)):
                raise ValueError(f'line {index + 1}: {key} must be a bool list with one value per frame')
            else:
                frame_masks[key] = torch.tensor(values, device=model.device, dtype=torch.bool)
        if frame_masks['frame_user_mask'].any() and 'user_audio' not in streams:
            raise ValueError(f'line {index + 1}: user mask requires user_audio')
        if frame_masks['frame_model_mask'].any() and 'model_audio' not in streams:
            raise ValueError(f'line {index + 1}: model mask requires model_audio')
        if not frame_masks['frame_loss_mask'].any():
            raise ValueError(f'line {index + 1}: frame_loss_mask has no targets')
        reference = None
        if row.get('reference_audio'):
            reference = torch.from_numpy(load_audio(root / row['reference_audio'], model.config.sample_rate))
        prompt = build_prompt(model.config, model.codec, model.tokenizer,
                              row.get('system_prompt', ''), reference)
        p = prompt.length
        example = {
            'tokens': torch.cat((prompt.tokens, ids)),
            'model_latents': torch.cat((prompt.model_latents, ml)),
            'user_latents': torch.cat((prompt.user_latents, ul)),
            'model_mask': torch.cat((prompt.model_mask,
                                     frame_masks['frame_model_mask'])),
            'user_mask': torch.cat((prompt.user_mask,
                                    frame_masks['frame_user_mask'])),
            'loss_mask': torch.cat((torch.zeros(p, device=model.device, dtype=torch.bool),
                                    frame_masks['frame_loss_mask'])),
        }
        validate(example, model.config)
        save_file({k: v.cpu().contiguous() for k, v in example.items()},
                  str(args.output / f'{index:08d}.safetensors'))
    (args.output / 'provenance.json').write_text(json.dumps({
        'model': args.model,
        'manifest': str(args.manifest),
        'task_counts': task_counts,
    }, indent=2))


if __name__ == '__main__':
    main()
