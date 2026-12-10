"""LoRA-only adaptation without changing Haru's pretrained audio path."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import islice
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from safetensors.torch import load_file, save_file

from ..models.haru import HaruModel
from .data import (EmiliaDuplexOnlineDataset, FlexiSLMOnlineDataset,
                   FrameDataset, make_dataloader, materialize_online_batch)
from .lora import apply_lora, merged_model_state
from .mixed_precision import (downcast_after_optimizer, optimizer_state_to_fp32,
                              prepare_mixed_precision, upcast_for_optimizer)
from .objective import losses


class LoRAOnlyWrapper(nn.Module):
    """Train LM and optional audio-head adapters with base weights frozen."""

    def __init__(self, model, rank, alpha, dropout, targets, head_targets=None,
                 teacher=None, teacher_steps=16, stage='flow', imf_options=None,
                 head_rank=None, head_alpha=None):
        super().__init__()
        self.model = model
        model.requires_grad_(False)
        self.matches = apply_lora(model.lm, rank, alpha, dropout, targets)
        self.head_matches = (apply_lora(model.head, head_rank if head_rank is not None else rank,
                                        head_alpha if head_alpha is not None else alpha,
                                        dropout, head_targets)
                             if head_targets else [])
        # The frozen teacher must not be registered in this wrapper's state dict
        # or optimizer. It already resides on the model device.
        object.__setattr__(self, 'teacher', teacher)
        self.teacher_steps = teacher_steps
        self.stage = stage
        self.imf_options = imf_options or {}
        for name, parameter in model.lm.named_parameters():
            parameter.requires_grad = name.endswith(('lora_a', 'lora_b'))
        for name, parameter in model.head.named_parameters():
            parameter.requires_grad = name.endswith(('lora_a', 'lora_b'))

    def train(self, mode=True):
        super().train(mode)
        # LoRA dropout follows mode; all frozen audio modules stay deterministic.
        self.model.codec.eval()
        self.model.model_audio_proj.eval()
        self.model.user_audio_proj.eval()
        self.model.head.train(mode) if self.head_matches else self.model.head.eval()
        if self.stage == 'imf':
            # The boundary prediction and JVP must use the same deterministic
            # function. Eval disables dropout, not gradients to LM/head LoRA.
            self.model.head.eval()
            self.model.lm.eval()
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def forward(self, batch, return_diagnostics=False):
        # Audio gradients reach LM adapters and any enabled head adapters.
        return losses(self.model, batch, teacher=self.teacher,
                      teacher_steps=self.teacher_steps,
                      improved_meanflow=self.stage == 'imf',
                      return_diagnostics=return_diagnostics, **self.imf_options)


def adapter_state(model):
    return {
        key: value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
        if key.endswith(('lora_a', 'lora_b'))
    }


def load_adapter(model, directory, device='cpu'):
    """Attach a saved adapter to an already loaded base Haru model."""
    directory = Path(directory)
    config = json.loads((directory / 'adapter_config.json').read_text())
    apply_lora(model.lm, config['rank'], config['alpha'], config['dropout'], config['targets'])
    if config.get('head_targets'):
        apply_lora(model.head, config.get('head_rank', config['rank']),
                   config.get('head_alpha', config['alpha']), config['dropout'],
                   config['head_targets'])
    incompatible = model.load_state_dict(
        load_file(str(directory / 'lora.safetensors'), device=str(device)), strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f'unexpected adapter keys: {incompatible.unexpected_keys}')
    if config.get('stage') == 'imf' and 'sampling_guidance_scale' in config:
        head_config = replace(model.config.head,
                              guidance_scale=config['sampling_guidance_scale'])
        model.config = replace(model.config, head=head_config)
        model.head.config = head_config
    return model.eval().requires_grad_(False)


def save_checkpoint(directory, wrapper, optimizer, args, epoch, optimizer_step,
                    batches_seen=0, rank_rngs=None, export_merged=False):
    directory.mkdir(parents=True, exist_ok=False)
    model = wrapper.model
    save_file(adapter_state(model), str(directory / 'lora.safetensors'))
    adapter_config = {
        'base_model': args.model,
        'stage': getattr(args, 'stage', 'flow'),
        'sampling_guidance_scale': 1.0,
        'head_rank': getattr(args, 'head_lora_rank', None) or args.lora_rank,
        'head_alpha': getattr(args, 'head_lora_alpha', None) or args.lora_alpha,
        'rank': args.lora_rank,
        'alpha': args.lora_alpha,
        'dropout': args.lora_dropout,
        'targets': args.lora_targets,
        'head_targets': getattr(args, 'head_lora_targets', None)
                        if getattr(args, 'audio_head_lora', False) else None,
    }
    (directory / 'adapter_config.json').write_text(json.dumps(adapter_config, indent=2))
    training = {
        **adapter_config,
        'epoch': epoch,
        'optimizer_step': optimizer_step,
        'batches_seen': batches_seen,
        'text_weight': getattr(args, 'text_weight', 1.0),
        'audio_weight': args.audio_weight,
        'lr': getattr(args, 'lr', None),
        'head_lr': getattr(args, 'head_lr', None),
        'param_dtype': getattr(args, 'param_dtype', 'float32'),
        'stage': getattr(args, 'stage', 'flow'),
        'imf_objective_version': 4,
        'adaptation_mode': 'joint_lm_head_lora',
        'objective': ('imf_boundary_v_loss_alg1' if getattr(args, 'stage', 'flow') == 'imf'
                      else 'conditional_flow_matching'),
        'alignment': ('response_chunk_v1' if getattr(args, 'online_flexislm', False)
                      else 'semantic_frame_v1'
                      if getattr(args, 'online_emiliaduplex', False)
                      else 'preencoded_explicit_frames'),
        'training_guidance_scale': 1.0,
        'teacher_steps': getattr(args, 'teacher_steps', 16),
        'imf_p_mean': getattr(args, 'imf_p_mean', -0.4),
        'imf_p_std': getattr(args, 'imf_p_std', 1.0),
        'imf_fm_proportion': getattr(args, 'imf_fm_proportion', 0.5),
        'imf_norm_power': getattr(args, 'imf_norm_power', 1.0),
        'imf_norm_eps': getattr(args, 'imf_norm_eps', 0.01),
    }
    (directory / 'training.json').write_text(json.dumps(training, indent=2))
    state = {
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'optimizer_step': optimizer_step,
        'batches_seen': batches_seen,
        'rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if rank_rngs is not None:
        state['rank_rngs'] = rank_rngs
    torch.save(state, directory / 'optimizer.pt')
    if wrapper.teacher is not None:
        save_file({key: value.detach().cpu().contiguous()
                   for key, value in wrapper.teacher.state_dict().items()},
                  str(directory / 'teacher.safetensors'))
    if export_merged:
        save_file(merged_model_state(model), str(directory / 'model.safetensors'))
        config_dict = asdict(model.config)
        if adapter_config['stage'] == 'imf':
            config_dict['head']['guidance_scale'] = 1.0
        (directory / 'config.json').write_text(json.dumps(config_dict, indent=2))
        model.tokenizer.save(str(directory / 'tokenizer.json'))


def _counts(local_counts, device, world_size):
    counts = torch.tensor(local_counts, dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return counts.tolist()


def build_optimizer(model, lr, head_lr):
    groups = []
    for name, module, rate in (('lm', model.lm, lr), ('head', model.head, head_lr)):
        parameters = [p for p in module.parameters() if p.requires_grad]
        if parameters:
            groups.append({'params': parameters, 'lr': rate, 'name': name})
    return torch.optim.AdamW(groups, lr=lr)


def restore_optimizer(optimizer, saved):
    """Preserve moments from legacy flat groups, using the requested learning rates."""
    current = optimizer.state_dict()
    old_ids = [pid for group in saved['param_groups'] for pid in group['params']]
    new_ids = [pid for group in current['param_groups'] for pid in group['params']]
    if len(old_ids) != len(new_ids):
        raise ValueError('optimizer parameter count differs from checkpoint')
    old_options = {pid: group for group in saved['param_groups'] for pid in group['params']}
    mapping = dict(zip(new_ids, old_ids))
    for group in current['param_groups']:
        options = old_options[mapping[group['params'][0]]]
        for key, value in options.items():
            if key not in ('params', 'lr', 'name', 'initial_lr'):
                group[key] = value
    current['state'] = {new: saved['state'][old] for new, old in mapping.items()
                        if old in saved['state']}
    optimizer.load_state_dict(current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path)
    parser.add_argument('--online-flexislm', action='store_true')
    parser.add_argument('--online-emiliaduplex', action='store_true')
    parser.add_argument('--validation-ratio', type=float, default=0.001)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tensorboard-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--flow-checkpoint', type=Path)
    parser.add_argument('--stage', choices=('flow', 'imf'), default='imf',
                        help='direct pretrained-model LoRA adaptation; imf uses Algorithm 1')
    parser.add_argument('--teacher-steps', type=int, default=16)
    parser.add_argument('--imf-p-mean', type=float, default=-0.4)
    parser.add_argument('--imf-p-std', type=float, default=1.0)
    parser.add_argument('--imf-fm-proportion', type=float, default=0.5)
    parser.add_argument('--imf-norm-power', type=float, default=1.0)
    parser.add_argument('--imf-norm-eps', type=float, default=0.01)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--param-dtype', choices=('bfloat16', 'float32'),
                        default='bfloat16')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--accumulation', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--max-positions', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--head-lr', type=float, default=2e-6,
                        help='audio-head learning rate; also applied on resume')
    parser.add_argument('--head-lora-rank', type=int)
    parser.add_argument('--head-lora-alpha', type=float)
    parser.add_argument('--text-weight', type=float, default=0.5)
    parser.add_argument('--audio-weight', type=float, default=0.5)
    parser.add_argument('--gradient-clip', type=float, default=1.0)
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--lora-alpha', type=float, default=32.0)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--lora-targets', default=(
        'q_proj,k_proj,v_proj,o_proj,in_proj_qkv,out_proj,'
        'gate_proj,up_proj,down_proj'))
    parser.add_argument('--audio-head-lora', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--head-lora-targets', default=(
        'ffn.gate_proj,ffn.up_proj,ffn.down_proj'))
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--save-interval', type=int, default=0)
    parser.add_argument('--validation-interval', type=int, default=0)
    parser.add_argument('--validation-batches', type=int, default=0)
    parser.add_argument('--export-merged', action='store_true',
                        help='also write a directly loadable merged Haru checkpoint')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.head_lora_rank is None:
        args.head_lora_rank = args.lora_rank
    if args.head_lora_alpha is None:
        args.head_lora_alpha = args.lora_alpha
    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter

    if min(args.epochs, args.batch_size, args.accumulation, args.max_positions,
           args.lora_rank, args.head_lora_rank, args.teacher_steps) < 1:
        parser.error('epochs, batch-size, accumulation, max-positions and LoRA rank must be positive')
    if min(args.lr, args.text_weight, args.audio_weight,
           args.gradient_clip, args.lora_alpha, args.head_lr, args.head_lora_alpha) <= 0:
        parser.error('learning rate, loss weights, gradient clip and LoRA alpha must be positive')
    if not 0 <= args.lora_dropout < 1:
        parser.error('LoRA dropout must be in [0, 1)')
    if not 0 <= args.validation_ratio < 1:
        parser.error('validation ratio must be in [0, 1)')
    if (args.imf_p_std <= 0 or not 0 <= args.imf_fm_proportion <= 1 or
            args.imf_norm_power < 0 or args.imf_norm_eps <= 0):
        parser.error('invalid improved MeanFlow sampling/normalization options')
    if args.online_flexislm and args.online_emiliaduplex:
        parser.error('select only one online dataset format')
    if args.online_flexislm and args.validation_data:
        parser.error('online FlexiSLM derives validation from --data')
    if args.resume and args.flow_checkpoint:
        parser.error('use --resume or --flow-checkpoint, not both')
    if args.stage != 'imf' and args.flow_checkpoint:
        parser.error('--flow-checkpoint is only valid for imf')

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    if distributed:
        if args.device == 'cuda':
            torch.cuda.set_device(local_rank)
            args.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='nccl' if args.device.startswith('cuda') else 'gloo')
    rank = dist.get_rank() if distributed else 0
    torch.manual_seed(args.seed)

    param_dtype = getattr(torch, args.param_dtype)
    if param_dtype == torch.bfloat16 and args.device.startswith('cuda'):
        if not torch.cuda.is_bf16_supported():
            parser.error('--param-dtype bfloat16 requires a BF16-capable CUDA device')
    model = HaruModel.from_pretrained(args.model, device=args.device, dtype=param_dtype)
    head_targets = args.head_lora_targets if args.audio_head_lora else None
    imf_options = dict(imf_p_mean=args.imf_p_mean, imf_p_std=args.imf_p_std,
                       imf_fm_proportion=args.imf_fm_proportion,
                       imf_norm_power=args.imf_norm_power,
                       imf_norm_eps=args.imf_norm_eps)
    wrapper = LoRAOnlyWrapper(model, args.lora_rank, args.lora_alpha,
                              args.lora_dropout, args.lora_targets, head_targets,
                              teacher_steps=args.teacher_steps, stage=args.stage,
                              imf_options=imf_options, head_rank=args.head_lora_rank,
                              head_alpha=args.head_lora_alpha)
    if args.gradient_checkpointing:
        model.lm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    start = optimizer_step = resume_batches = 0
    initial = args.resume or args.flow_checkpoint
    if initial:
        metadata = json.loads((initial / 'training.json').read_text())
        if args.online_flexislm and metadata.get('alignment') != 'response_chunk_v1':
            parser.error('checkpoint predates response-chunk alignment; start a fresh flow run')
        if args.online_emiliaduplex and metadata.get('alignment') != 'semantic_frame_v1':
            parser.error('checkpoint does not use EmiliaDuplex semantic-frame alignment')
        expected_stage = args.stage if args.resume else 'flow'
        if metadata.get('stage', 'flow') != expected_stage:
            parser.error('checkpoint stage does not match the requested transition')
        contract = (metadata['base_model'], metadata['rank'], metadata['alpha'],
                    metadata['dropout'], metadata['targets'], metadata.get('head_targets'),
                    metadata.get('text_weight', 1.0), metadata['audio_weight'])
        requested = (args.model, args.lora_rank, args.lora_alpha, args.lora_dropout,
                     args.lora_targets, head_targets, args.text_weight, args.audio_weight)
        if head_targets:
            contract += (metadata.get('head_rank', metadata['rank']),
                         metadata.get('head_alpha', metadata['alpha']))
            requested += (args.head_lora_rank, args.head_lora_alpha)
        if contract != requested:
            parser.error('resume requires identical base model, LoRA and loss-weight options')
        if args.resume and args.stage == 'imf':
            if metadata.get('imf_objective_version', 1) != 4:
                parser.error('checkpoint uses a removed iMF objective; start from a new flow checkpoint')
            saved_imf = tuple(metadata.get(key, default) for key, default in (
                ('imf_p_mean', -0.4), ('imf_p_std', 1.0),
                ('imf_fm_proportion', 0.5),
                ('imf_norm_power', 1.0),
                ('imf_norm_eps', 0.01)))
            requested_imf = (args.imf_p_mean, args.imf_p_std,
                             args.imf_fm_proportion,
                             args.imf_norm_power,
                             args.imf_norm_eps)
            if saved_imf != requested_imf:
                parser.error('resume requires identical improved MeanFlow options')
        incompatible = model.load_state_dict(
            load_file(str(initial / 'lora.safetensors'), device=str(model.device)), strict=False)
        if incompatible.unexpected_keys:
            parser.error(f'unexpected adapter keys: {incompatible.unexpected_keys}')

    trainable = [parameter for parameter in wrapper.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError('LoRA produced no trainable parameters')
    optimizer = build_optimizer(model, args.lr, args.head_lr)

    if args.resume:
        state = torch.load(args.resume / 'optimizer.pt', map_location='cpu', weights_only=True)
        restore_optimizer(optimizer, state['optimizer'])
        optimizer_state_to_fp32(optimizer)
        start = state['epoch']
        optimizer_step = state['optimizer_step']
        resume_batches = state.get('batches_seen', 0)
        if distributed and 'rank_rngs' in state:
            torch.set_rng_state(state['rank_rngs'][rank]['cpu'])
            if model.device.type == 'cuda':
                torch.cuda.set_rng_state(state['rank_rngs'][rank]['cuda'], model.device)
        else:
            torch.set_rng_state(state['rng'])
            if state['cuda_rng'] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state['cuda_rng'])
    if rank == 0:
        print(json.dumps({'optimizer_groups': [
            {'name': g['name'], 'lr': g['lr'],
             'parameters': sum(p.numel() for p in g['params'])}
            for g in optimizer.param_groups], 'head_lora_modules': wrapper.head_matches}), flush=True)
    if start >= args.epochs:
        parser.error('--epochs must exceed the resumed epoch')

    online = args.online_flexislm or args.online_emiliaduplex
    if args.online_flexislm:
        options = dict(source=args.data, config=model.config, tokenizer=model.tokenizer,
                       max_positions=args.max_positions,
                       validation_ratio=args.validation_ratio, seed=args.seed,
                       gap_frames=1, reference_probability=1.0,
                       reference_min_seconds=2.0, reference_max_seconds=4.0)
        train_data = FlexiSLMOnlineDataset(split='train', **options)
        validation_data = (FlexiSLMOnlineDataset(split='validation', **options)
                           if args.validation_ratio else None)
    elif args.online_emiliaduplex:
        train_data = EmiliaDuplexOnlineDataset(args.data, model.config, args.max_positions)
        validation_data = (EmiliaDuplexOnlineDataset(
            args.validation_data, model.config, args.max_positions)
            if args.validation_data else None)
    else:
        train_data = FrameDataset(args.data, model.config, args.max_positions)
        validation_data = (FrameDataset(args.validation_data, model.config, args.max_positions)
                           if args.validation_data else None)

    sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=args.seed)
    loader = make_dataloader(train_data, model.config, args.batch_size, True,
                             args.num_workers, sampler=sampler,
                             generator=torch.Generator().manual_seed(args.seed + rank))
    validation_indices = (list(range(rank, len(validation_data), world_size))
                          if distributed and validation_data else None)
    validation_loader = (make_dataloader(
        validation_data, model.config, args.batch_size, False, args.num_workers,
        sampler=validation_indices) if validation_data else None)
    train_wrapper = (DistributedDataParallel(
        wrapper, device_ids=[local_rank] if model.device.type == 'cuda' else None,
        find_unused_parameters=True) if distributed else wrapper)
    prepare_mixed_precision(wrapper.parameters(), param_dtype)
    use_amp = model.device.type == 'cuda' and param_dtype == torch.bfloat16
    writer = (SummaryWriter(str(args.tensorboard_dir), flush_secs=10,
                            purge_step=optimizer_step + 1 if args.resume else None)
              if rank == 0 and args.tensorboard_dir else None)

    def materialize(batch):
        return (materialize_online_batch(batch, model, args.max_positions)
                if online else batch)

    def compute(batch, ddp=True, return_diagnostics=False):
        batch = {key: value.to(model.device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=use_amp):
            return (train_wrapper if ddp else wrapper)(
                batch, return_diagnostics=return_diagnostics)

    imf_metric_keys = (
        'adaptive_loss', 'raw_mse', 'fm_anchor_loss', 'meanflow_loss',
        't_mean', 'r_mean', 'time_gap_mean', 'du_dt_norm',
        'compound_velocity_norm', 'target_velocity_norm',
        'normalization_weight_mean',
    )

    def add_imf_metrics(total, diagnostics):
        """Accumulate numerators and counts for unbiased metric means."""
        if not diagnostics:
            return total
        if total is None:
            total = torch.zeros(2 * len(imf_metric_keys), dtype=torch.float64,
                                device=model.device)
        for index, key in enumerate(imf_metric_keys):
            count_key = ('fm_anchor_count' if key == 'fm_anchor_loss' else
                         'meanflow_count' if key == 'meanflow_loss' else
                         'target_count')
            count = diagnostics[count_key].detach().double()
            value = diagnostics[key].detach().double()
            if count.item() and torch.isfinite(value):
                total[2 * index] += value * count
                total[2 * index + 1] += count
        return total

    def finish_imf_metrics(total):
        if total is None:
            return {}
        if distributed:
            dist.all_reduce(total)
        return {
            key: (total[2 * index] / total[2 * index + 1]).item()
            for index, key in enumerate(imf_metric_keys)
            if total[2 * index + 1].item()
        }

    def checkpoint(name, epoch, batches_seen=0, merged=False):
        rank_rngs = None
        if distributed:
            local = {'cpu': torch.get_rng_state(),
                     'cuda': torch.cuda.get_rng_state(model.device)
                     if model.device.type == 'cuda' else None}
            rank_rngs = [None] * world_size
            dist.all_gather_object(rank_rngs, local)
        if rank == 0:
            save_checkpoint(args.output / name, wrapper, optimizer, args, epoch,
                            optimizer_step, batches_seen, rank_rngs,
                            export_merged=merged)
        if distributed:
            dist.barrier()

    @torch.no_grad()
    def validate(epoch, phase):
        if validation_loader is None:
            return
        wrapper.eval()
        totals = torch.zeros(4, dtype=torch.float64, device=model.device)
        imf_totals = None
        for index, raw in enumerate(validation_loader):
            if args.validation_batches and index >= args.validation_batches:
                break
            batch = materialize(raw)
            result = compute(batch, ddp=False, return_diagnostics=args.stage == 'imf')
            text_loss, audio_loss = result[:2]
            if len(result) == 3:
                imf_totals = add_imf_metrics(imf_totals, result[2])
            text_count = (batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:]).sum()
            audio_count = (batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:] &
                           batch['model_mask'][:, 1:]).sum()
            totals += torch.tensor([text_loss.item() * text_count.item(),
                                    audio_loss.item() * audio_count.item(),
                                    text_count.item(), audio_count.item()],
                                   dtype=torch.float64, device=model.device)
        if distributed:
            dist.all_reduce(totals)
        imf_metrics = finish_imf_metrics(imf_totals)
        if rank == 0 and totals[2] and totals[3]:
            if writer:
                writer.add_scalar('validation/text_loss', (totals[0] / totals[2]).item(), optimizer_step)
                writer.add_scalar('validation/audio_loss', (totals[1] / totals[3]).item(), optimizer_step)
                for key, value in imf_metrics.items():
                    writer.add_scalar('validation/imf_' + key, value, optimizer_step)
                writer.flush()
            print(json.dumps({'epoch': epoch, 'validation_phase': phase,
                              'validation_text': (totals[0] / totals[2]).item(),
                              'validation_audio': (totals[1] / totals[3]).item()}), flush=True)

    validate(start, 'baseline')
    for epoch in range(start, args.epochs):
        sampler.set_epoch(epoch)
        wrapper.train()
        iterator = iter(loader)
        batches_seen = 0
        if epoch == start and resume_batches:
            for _ in range(resume_batches):
                next(iterator)
            batches_seen = resume_batches
        while group := list(islice(iterator, args.accumulation)):
            batches_seen += len(group)
            optimizer.zero_grad(set_to_none=True)
            if online:
                local_counts = [(sum(len(row['tokens']) for row in batch),) * 2
                                for batch in group]
            else:
                local_counts = [
                    (int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:]).sum()),
                     int((batch['loss_mask'][:, 1:] & batch['attention_mask'][:, 1:] &
                          batch['model_mask'][:, 1:]).sum())) for batch in group]
            total_text, total_audio = _counts(
                (sum(x[0] for x in local_counts), sum(x[1] for x in local_counts)),
                model.device, world_size)
            logged_text = logged_audio = 0.0
            imf_totals = None
            for index, (raw, counts) in enumerate(zip(group, local_counts)):
                batch = materialize(raw)
                sync = not distributed or index == len(group) - 1
                with nullcontext() if sync else train_wrapper.no_sync():
                    result = compute(batch, return_diagnostics=args.stage == 'imf')
                    text_loss, audio_loss = result[:2]
                    if len(result) == 3:
                        imf_totals = add_imf_metrics(imf_totals, result[2])
                    target_text_weight = world_size * counts[0] / total_text
                    target_audio_weight = world_size * counts[1] / total_audio if total_audio else 0.0
                    loss = args.audio_weight * target_audio_weight * audio_loss
                    loss = loss + args.text_weight * target_text_weight * text_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite LoRA loss')
                    loss.backward()
                logged_text += text_loss.item() * target_text_weight
                logged_audio += audio_loss.item() * target_audio_weight
            upcast_for_optimizer(trainable)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, args.gradient_clip, error_if_nonfinite=True).item()
            optimizer.step()
            downcast_after_optimizer(trainable, param_dtype)
            optimizer_step += 1
            if distributed:
                values = torch.tensor([logged_text, logged_audio], device=model.device)
                dist.all_reduce(values)
                logged_text, logged_audio = (values / world_size).tolist()
            imf_metrics = finish_imf_metrics(imf_totals)
            if rank == 0:
                if writer:
                    writer.add_scalar('train/text_loss', logged_text, optimizer_step)
                    writer.add_scalar('train/audio_loss', logged_audio, optimizer_step)
                    total_loss = args.audio_weight * logged_audio
                    total_loss += args.text_weight * logged_text
                    writer.add_scalar('train/total_loss', total_loss, optimizer_step)
                    writer.add_scalar('train/grad_norm', grad_norm, optimizer_step)
                    writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], optimizer_step)
                    for group in optimizer.param_groups:
                        writer.add_scalar('train/' + group['name'] + '_lr', group['lr'], optimizer_step)
                    for key, value in imf_metrics.items():
                        writer.add_scalar('imf/' + key, value, optimizer_step)
                total_loss = args.audio_weight * logged_audio
                total_loss += args.text_weight * logged_text
                print(json.dumps({'epoch': epoch + 1, 'optimizer_step': optimizer_step,
                                  'text_loss': logged_text, 'audio_loss': logged_audio,
                                  'total_loss': total_loss,
                                  **{key: imf_metrics[key] for key in
                                     ('fm_anchor_loss', 'meanflow_loss')
                                     if key in imf_metrics}}),
                      flush=True)
            if (validation_loader and args.validation_interval and
                    optimizer_step % args.validation_interval == 0):
                validate(epoch + 1, 'periodic')
                wrapper.train()
            if args.save_interval and optimizer_step % args.save_interval == 0:
                checkpoint(f'step-{optimizer_step:08d}', epoch, batches_seen)
        validate(epoch + 1, 'epoch_end')
        checkpoint(f'epoch-{epoch + 1:04d}', epoch + 1,
                   merged=args.export_merged and epoch + 1 == args.epochs)
    if writer:
        writer.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
