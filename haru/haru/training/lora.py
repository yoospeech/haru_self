"""Minimal Linear LoRA adapters kept outside the original Haru model code."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        options = {'device': base.weight.device, 'dtype': base.weight.dtype}
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **options))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **options))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        base.requires_grad_(False)

    def forward(self, x):
        update = (self.dropout(x) @ self.lora_a.T @ self.lora_b.T) * self.scale
        return self.base(x) + update.to(x.dtype)

    def merged_weight(self):
        return self.base.weight.detach() + (self.lora_b @ self.lora_a).to(self.base.weight.dtype) * self.scale


def apply_lora(module, rank, alpha, dropout, targets):
    if rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError('LoRA requires rank >= 1, alpha > 0 and 0 <= dropout < 1')
    suffixes = tuple(item.strip() for item in targets.split(',') if item.strip())
    if not suffixes:
        raise ValueError('LoRA targets cannot be empty')
    matches = []
    for name, child in list(module.named_modules()):
        if isinstance(child, nn.Linear) and name.endswith(suffixes):
            parent_name, _, leaf = name.rpartition('.')
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, leaf, LoRALinear(child, rank, alpha, dropout))
            matches.append(name)
    if not matches:
        raise ValueError(f'no Linear modules matched LoRA targets {suffixes}')
    return matches


def merged_model_state(model):
    """Return an original-Haru-compatible state dict without adapter keys."""
    state = {}
    lora_prefixes = {name for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    for key, value in model.state_dict().items():
        if '.lora_a' in key or '.lora_b' in key:
            continue
        if key.endswith('.base.weight'):
            prefix = key[:-len('.base.weight')]
            state[prefix + '.weight'] = model.get_submodule(prefix).merged_weight().detach().cpu().contiguous()
        elif key.endswith('.base.bias'):
            state[key.replace('.base.bias', '.bias')] = value.detach().cpu().contiguous()
        elif not any(key.startswith(prefix + '.base.') for prefix in lora_prefixes):
            state[key] = value.detach().cpu().contiguous()
    return state
