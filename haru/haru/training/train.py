"""Single-device or torchrun DDP training with validation and checkpoints."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from safetensors.torch import load_file, save_file

from ..models.haru import HaruModel
from .data import (FlexiSLMOnlineDataset, FrameDataset, make_dataloader,
                   materialize_online_batch)
from .lora import apply_lora, merged_model_state
from .wrapper import HaruTrainingWrapper


def save_checkpoint(directory, wrapper, optimizer, epoch, args, rank_rngs=None,
                    optimizer_step=0, batches_seen=0):
    directory.mkdir(parents=True, exist_ok=False)
    model = wrapper.model
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(directory / 'training.safetensors'))
    metadata = {'stage': args.stage, 'epoch': epoch, 'base_model': args.model,
                'optimizer_step': optimizer_step, 'batches_seen': batches_seen,
                'train_backbone': args.train_backbone, 'teacher_steps': args.teacher_steps,
                'head_only': getattr(args, 'head_only', False),
                'train_audio_projectors': getattr(args, 'train_audio_projectors', False),
                'lora_rank': getattr(args, 'lora_rank', 0),
                'lora_alpha': getattr(args, 'lora_alpha', 16.0),
                'lora_dropout': getattr(args, 'lora_dropout', 0.0),
                'lora_targets': getattr(args, 'lora_targets', '')}
    (directory / 'training.json').write_text(json.dumps(metadata, indent=2))
    optimizer_state = {'optimizer': optimizer.state_dict(), 'epoch': epoch,
                       'optimizer_step': optimizer_step, 'batches_seen': batches_seen,
                       'rng': torch.get_rng_state(),
                       'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    if rank_rngs is not None:
        optimizer_state['rank_rngs'] = rank_rngs
    torch.save(optimizer_state, directory / 'optimizer.pt')
    if wrapper.teacher is not None:
        save_file({k: v.detach().cpu().contiguous() for k, v in wrapper.teacher.state_dict().items()},
                  str(directory / 'teacher.safetensors'))
        # Existing loaders accept this export without any source-code changes.
        save_file(merged_model_state(model), str(directory / 'model.safetensors'))
        config = asdict(model.config)
        config['head'].update(num_steps=1, guidance_scale=1.0, guidance_range=[1.0, 1.0])
        (directory / 'config.json').write_text(json.dumps(config, indent=2))
        model.tokenizer.save(str(directory / 'tokenizer.json'))


def distributed_counts(local_counts, device, world_size):
    """Return global target counts used to weight DDP's averaged gradients."""
    counts = torch.tensor(local_counts, dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return counts.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--validation-data', type=Path)
    p.add_argument('--online-flexislm', action='store_true',
                   help='read original FlexiSLM WAV/JSON files from --data during training')
    p.add_argument('--validation-ratio', type=float, default=0.02)
    p.add_argument('--gap-frames', type=int, default=1)
    p.add_argument('--reference-probability', type=float, default=1.0)
    p.add_argument('--reference-min-seconds', type=float, default=2.0)
    p.add_argument('--reference-max-seconds', type=float, default=4.0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tensorboard-dir', type=Path)
    p.add_argument('--save-interval', type=int, default=0,
                   help='save a resumable checkpoint every N optimizer steps')
    p.add_argument('--stage', choices=['flow', 'distill'], default='flow')
    p.add_argument('--flow-checkpoint', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--max-positions', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--head-lr', type=float, default=1e-5)
    p.add_argument('--audio-weight', type=float, default=1.0)
    p.add_argument('--head-gradient-clip', type=float, default=1.0)
    p.add_argument('--conditioning-gradient-clip', type=float, default=1.0)
    p.add_argument('--head-only', action='store_true',
                   help='freeze LM and audio projectors; train only the flow head')
    p.add_argument('--validation-interval', type=int, default=0,
                   help='also validate every N optimizer steps; 0 disables periodic validation')
    p.add_argument('--validation-batches', type=int, default=0,
                   help='use at most this many fixed validation batches; 0 uses all')
    p.add_argument('--log-gradient-norms', action='store_true',
                   help='report head, projector and LoRA gradient norms before clipping')
    p.add_argument('--teacher-steps', type=int, default=16)
    p.add_argument('--train-backbone', action='store_true')
    p.add_argument('--train-audio-projectors', action='store_true')
    p.add_argument('--lora-rank', type=int, default=0)
    p.add_argument('--lora-alpha', type=float, default=16.0)
    p.add_argument('--lora-dropout', type=float, default=0.0)
    p.add_argument('--lora-targets', default='q_proj,k_proj,v_proj,o_proj,in_proj_qkv,out_proj,gate_proj,up_proj,down_proj')
    p.add_argument('--gradient-checkpointing', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.save_interval < 0:
        p.error('save-interval cannot be negative')
    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter
    if min(args.epochs, args.batch_size, args.accumulation, args.teacher_steps) < 1 or args.max_positions < 2:
        p.error('epochs, batch-size, accumulation, teacher-steps must be positive; max-positions >= 2')
    if args.num_workers < 0:
        p.error('num-workers cannot be negative')
    if args.validation_interval < 0 or args.validation_batches < 0:
        p.error('validation-interval and validation-batches cannot be negative')
    if not 0 <= args.validation_ratio < 1 or args.gap_frames < 1:
        p.error('validation-ratio must be in [0, 1); gap-frames must be positive')
    if (not 0 <= args.reference_probability <= 1 or args.reference_min_seconds <= 0 or
            args.reference_max_seconds < args.reference_min_seconds):
        p.error('invalid reference probability or duration range')
    if args.online_flexislm and args.validation_data:
        p.error('--online-flexislm creates validation from --data; do not pass --validation-data')
    if min(args.lr, args.head_lr, args.audio_weight, args.head_gradient_clip,
           args.conditioning_gradient_clip) <= 0:
        p.error('learning rates, weights and gradient clips must be positive')
    if args.stage == 'distill' and not (args.flow_checkpoint or args.resume):
        p.error('distill requires --flow-checkpoint (or --resume)')
    if args.stage == 'flow' and args.flow_checkpoint:
        p.error('--flow-checkpoint is only for distill')
    if args.resume and args.flow_checkpoint:
        p.error('use resume or flow-checkpoint, not both')
    if args.stage == 'distill' and args.train_backbone:
        p.error('distill trains only the head')
    if args.lora_rank < 0 or args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1:
        p.error('invalid LoRA rank, alpha or dropout')
    if args.train_backbone and args.lora_rank:
        p.error('choose full backbone training or LoRA, not both')
    if args.head_only and (args.train_backbone or args.lora_rank or args.stage != 'flow'):
        p.error('head-only requires flow stage without train-backbone or LoRA')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    if distributed:
        if args.device == 'cuda':
            torch.cuda.set_device(local_rank)
            args.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='nccl' if str(args.device).startswith('cuda') else 'gloo')
    rank = dist.get_rank() if distributed else 0
    torch.manual_seed(args.seed)
    # FP32 trainable weights/Adam states; autocast provides BF16 compute on CUDA.
    model = HaruModel.from_pretrained(args.model, device=args.device, dtype=torch.float32)
    initial = args.resume or args.flow_checkpoint
    if initial:
        meta = json.loads((initial / 'training.json').read_text())
        expected = args.stage if args.resume else 'flow'
        if meta['stage'] != expected or meta['base_model'] != args.model:
            p.error('checkpoint stage/base model mismatch')
        lora_contract = (meta.get('lora_rank', 0), meta.get('lora_alpha', 16.0),
                         meta.get('lora_dropout', 0.0), meta.get('lora_targets', args.lora_targets))
        if lora_contract != (args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets):
            p.error('checkpoint and CLI LoRA options must match')
        if args.resume and (meta['train_backbone'] != args.train_backbone or
                            meta['teacher_steps'] != args.teacher_steps or
                            meta.get('head_only', False) != args.head_only or
                            meta.get('train_audio_projectors', False) != args.train_audio_projectors):
            p.error('resume requires the same train-backbone, head-only and teacher-steps options')
        if args.lora_rank:
            apply_lora(model.lm, args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets)
        model.load_state_dict(load_file(str(initial / 'training.safetensors')), strict=True)
    wrapper = HaruTrainingWrapper(model, args.stage, args.train_backbone, args.teacher_steps,
                                  args.head_only, args.train_audio_projectors)
    if args.lora_rank and not initial:
        apply_lora(model.lm, args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets)
    if args.lora_rank and args.stage == 'flow':
        for name, parameter in model.lm.named_parameters():
            parameter.requires_grad = name.endswith(('lora_a', 'lora_b'))
    if args.gradient_checkpointing:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    head_params = [v for v in model.head.parameters() if v.requires_grad]
    head_ids = {id(v) for v in head_params}
    conditioning_params = [v for v in wrapper.parameters()
                           if v.requires_grad and id(v) not in head_ids]
    params = head_params + conditioning_params
    parameter_groups = [{'params': head_params, 'lr': args.head_lr}]
    if conditioning_params:
        parameter_groups.append({'params': conditioning_params, 'lr': args.lr})
    optimizer = torch.optim.AdamW(parameter_groups)
    start = 0
    if args.resume:
        state = torch.load(args.resume / 'optimizer.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        start = state['epoch']
        if distributed and 'rank_rngs' in state:
            torch.set_rng_state(state['rank_rngs'][rank]['cpu'])
            if model.device.type == 'cuda':
                torch.cuda.set_rng_state(state['rank_rngs'][rank]['cuda'], model.device)
        else:
            torch.set_rng_state(state['rng'])
            if state['cuda_rng'] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state['cuda_rng'])
        if wrapper.teacher is not None:
            wrapper.teacher.load_state_dict(load_file(str(args.resume / 'teacher.safetensors')))
    if start >= args.epochs:
        p.error('--epochs is the total epoch count and must exceed the resumed epoch')
    if args.online_flexislm:
        online_options = dict(
            source=args.data, config=model.config, tokenizer=model.tokenizer,
            max_positions=args.max_positions, validation_ratio=args.validation_ratio,
            seed=args.seed, gap_frames=args.gap_frames,
            reference_probability=args.reference_probability,
            reference_min_seconds=args.reference_min_seconds,
            reference_max_seconds=args.reference_max_seconds,
        )
        train = FlexiSLMOnlineDataset(split='train', **online_options)
        validation = (FlexiSLMOnlineDataset(split='validation', **online_options)
                      if args.validation_ratio else None)
    else:
        train = FrameDataset(args.data, model.config, args.max_positions)
        validation = (FrameDataset(args.validation_data, model.config, args.max_positions)
                      if args.validation_data else None)
    train_sampler = DistributedSampler(train, num_replicas=world_size, rank=rank,
                                       shuffle=True, seed=args.seed)
    # Strided validation avoids DistributedSampler's duplicate padding, so
    # global validation metrics count every example exactly once.
    validation_sampler = list(range(rank, len(validation), world_size)) if distributed and validation else None
    train_loader = make_dataloader(train, model.config, args.batch_size, True, args.num_workers,
                                   sampler=train_sampler, generator=torch.Generator().manual_seed(args.seed + rank))
    validation_loader = (make_dataloader(validation, model.config, args.batch_size, False, args.num_workers)
                         if validation and validation_sampler is None else
                         make_dataloader(validation, model.config, args.batch_size, False, args.num_workers,
                                         sampler=validation_sampler) if validation else None)
    train_wrapper = (DistributedDataParallel(
        wrapper,
        device_ids=[local_rank] if model.device.type == 'cuda' else None,
        find_unused_parameters=True,
    ) if distributed else wrapper)
    if not args.resume:
        # Model/adapter initialization happens from the common seed above;
        # stochastic objectives use independent deterministic streams per rank.
        torch.manual_seed(args.seed + rank)
    use_amp = model.device.type == 'cuda' and torch.cuda.is_bf16_supported()
    optimizer_step = state.get('optimizer_step', 0) if args.resume else 0
    resume_batches = state.get('batches_seen', 0) if args.resume else 0
    writer = (SummaryWriter(str(args.tensorboard_dir), flush_secs=10,
                            purge_step=optimizer_step + 1 if args.resume else None)
              if rank == 0 and args.tensorboard_dir else None)
    if writer:
        writer.add_text('configuration', json.dumps(vars(args), default=str, indent=2), optimizer_step)

    def checkpoint(name, completed_epochs, batches_seen=0):
        rank_rngs = None
        if distributed:
            local_rng = {'cpu': torch.get_rng_state(),
                         'cuda': torch.cuda.get_rng_state(model.device) if model.device.type == 'cuda' else None}
            rank_rngs = [None] * world_size
            dist.all_gather_object(rank_rngs, local_rng)
        if rank == 0:
            directory = args.output / name
            save_checkpoint(directory, wrapper, optimizer, completed_epochs, args,
                            rank_rngs=rank_rngs, optimizer_step=optimizer_step,
                            batches_seen=batches_seen)
            print(json.dumps({'checkpoint': str(directory), 'optimizer_step': optimizer_step}), flush=True)
            if writer:
                writer.add_text('checkpoints/path', str(directory), optimizer_step)
                writer.flush()
        if distributed:
            dist.barrier()
    def compute(batch, synchronize_gradients=True):
        batch = {key: value.to(model.device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=use_amp):
            return (train_wrapper if synchronize_gradients else wrapper)(batch)
    def prepare_batch(batch):
        return (materialize_online_batch(batch, model, args.max_positions)
                if args.online_flexislm else batch)
    def run_validation(epoch, step, phase):
        wrapper.eval()
        totals = [0.0, 0.0]
        counts = [0, 0]
        devices = [model.device.index or 0] if model.device.type == 'cuda' else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed)
            for batch_index, batch in enumerate(validation_loader):
                if args.validation_batches and batch_index >= args.validation_batches:
                    break
                batch = prepare_batch(batch)
                values = compute(batch, synchronize_gradients=False)
                text_count = int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:]).sum())
                audio_count = int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:] &
                                   batch['model_mask'][:, 1:]).sum())
                for index, (value, count) in enumerate(zip(values, (text_count, audio_count))):
                    totals[index] += value.item() * count
                    counts[index] += count
        if distributed:
            aggregate = torch.tensor([totals[0], totals[1], counts[0], counts[1]],
                                     dtype=torch.float64, device=model.device)
            dist.all_reduce(aggregate, op=dist.ReduceOp.SUM)
            totals, counts = aggregate[:2].tolist(), [int(x) for x in aggregate[2:].tolist()]
        if not all(counts):
            raise ValueError('validation split has no text/audio targets')
        metrics = {'epoch': epoch, 'optimizer_step': step, 'validation_phase': phase,
                   'validation_text': totals[0] / counts[0],
                   'validation_audio': totals[1] / counts[1]}
        if rank == 0:
            print(json.dumps(metrics), flush=True)
            if writer:
                writer.add_scalar('validation/text_loss', metrics['validation_text'], step)
                writer.add_scalar('validation/audio_loss', metrics['validation_audio'], step)
                writer.flush()
        return metrics

    if validation_loader:
        run_validation(start, optimizer_step, 'baseline')
    for epoch in range(start, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        wrapper.train()
        seen = 0
        iterator = iter(train_loader)
        batches_seen = 0
        if epoch == start and resume_batches:
            for _ in range(resume_batches):
                skipped = next(iterator)
                seen += len(skipped) if args.online_flexislm else len(skipped['lengths'])
            batches_seen = resume_batches
        while group := list(islice(iterator, args.accumulation)):
            batches_seen += len(group)
            optimizer.zero_grad(set_to_none=True)
            text_total = audio_total = 0.0
            group_examples = 0
            if args.online_flexislm:
                target_counts = [(sum(raw['response_frames'] for raw in batch),) * 2
                                 for batch in group]
            else:
                target_counts = [
                    (int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:]).sum()),
                     int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:] &
                          batch['model_mask'][:, 1:]).sum()))
                    for batch in group
                ]
            local_text_targets = sum(count[0] for count in target_counts)
            local_audio_targets = sum(count[1] for count in target_counts)
            total_text_targets, total_audio_targets = distributed_counts(
                (local_text_targets, local_audio_targets), model.device, world_size)
            for micro_index, batch in enumerate(group):
                batch = prepare_batch(batch)
                sync = not distributed or micro_index == len(group) - 1
                context = nullcontext() if sync else train_wrapper.no_sync()
                with context:
                    text, audio = compute(batch)
                    text_targets, audio_targets = target_counts.pop(0)
                    # DDP averages gradients across ranks. Multiplying local
                    # global-target weights by world_size restores a true
                    # global target mean after that average.
                    text_weight = world_size * text_targets / total_text_targets
                    audio_weight = (world_size * audio_targets / total_audio_targets
                                    if total_audio_targets else 0.0)
                    loss = text_weight * text + args.audio_weight * audio_weight * audio
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite training loss')
                    loss.backward()
                text_total += text.detach().item() * text_weight
                audio_total += audio.detach().item() * audio_weight
                group_examples += len(batch['lengths'])
            gradient_metrics = {}
            if args.log_gradient_norms or writer:
                groups = {
                    'head_grad_norm': list(model.head.parameters()),
                    'projector_grad_norm': (list(model.model_audio_proj.parameters()) +
                                            list(model.user_audio_proj.parameters())),
                    'lora_grad_norm': [parameter for name, parameter in model.lm.named_parameters()
                                       if name.endswith(('lora_a', 'lora_b'))],
                }
                for name, parameters in groups.items():
                    squared = sum((p.grad.detach().float().square().sum()
                                   for p in parameters if p.grad is not None),
                                  torch.zeros((), device=model.device))
                    gradient_metrics[name] = squared.sqrt().item()
            torch.nn.utils.clip_grad_norm_(head_params, args.head_gradient_clip,
                                           error_if_nonfinite=True)
            if conditioning_params:
                torch.nn.utils.clip_grad_norm_(conditioning_params,
                                               args.conditioning_gradient_clip,
                                               error_if_nonfinite=True)
            optimizer.step()
            optimizer_step += 1
            seen += group_examples
            if distributed:
                logged = torch.tensor([text_total, audio_total], dtype=torch.float64, device=model.device)
                dist.all_reduce(logged)
                text_total, audio_total = (logged / world_size).tolist()
            if rank == 0:
                print(json.dumps({'epoch': epoch + 1, 'examples_per_rank': seen,
                                  'optimizer_step': optimizer_step,
                                  'text_loss': text_total, 'audio_loss': audio_total,
                                  **gradient_metrics}), flush=True)
                if writer:
                    writer.add_scalar('train/text_loss', text_total, optimizer_step)
                    writer.add_scalar('train/audio_loss', audio_total, optimizer_step)
                    writer.add_scalar('train/total_loss', text_total + args.audio_weight * audio_total, optimizer_step)
                    for name, value in gradient_metrics.items():
                        writer.add_scalar('gradient/' + name, value, optimizer_step)
                    for i, group_config in enumerate(optimizer.param_groups):
                        writer.add_scalar('lr/' + ('head' if i == 0 else 'conditioning'),
                                          group_config['lr'], optimizer_step)
            if (validation_loader and args.validation_interval and
                    optimizer_step % args.validation_interval == 0):
                run_validation(epoch + 1, optimizer_step, 'periodic')
                wrapper.train()
            if args.save_interval and optimizer_step % args.save_interval == 0:
                checkpoint(f'step-{optimizer_step:08d}', epoch, batches_seen)
        if validation_loader:
            run_validation(epoch + 1, optimizer_step, 'epoch_end')
        checkpoint(f'epoch-{epoch + 1:04d}', epoch + 1)
    if writer:
        writer.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
