"""Training behavior isolated from the original inference model."""
import copy

import torch
from torch import nn

from .objective import losses


class HaruTrainingWrapper(nn.Module):
    def __init__(self, model, stage='flow', train_backbone=False, teacher_steps=16,
                 head_only=False, train_audio_projectors=False):
        super().__init__()
        if stage not in ('flow', 'distill') or teacher_steps < 1:
            raise ValueError('invalid stage or teacher_steps')
        if stage == 'distill' and train_backbone:
            raise ValueError('distillation freezes the conditioning backbone')
        if head_only and stage != 'flow':
            raise ValueError('head-only is only valid for flow training')
        self.model = model
        self.teacher_steps = teacher_steps
        model.requires_grad_(False)
        model.head.requires_grad_(True)
        if stage == 'flow' and not head_only and train_audio_projectors:
            model.model_audio_proj.requires_grad_(True)
            model.user_audio_proj.requires_grad_(True)
        if stage == 'flow' and not head_only:
            model.lm.requires_grad_(train_backbone)
        self.teacher = copy.deepcopy(model.head).eval().requires_grad_(False) if stage == 'distill' else None

    def train(self, mode=True):
        super().train(mode)
        self.model.codec.eval()
        if self.teacher is not None:
            self.teacher.eval()
            self.model.lm.eval()
        return self

    def forward(self, example):
        return losses(self.model, example, self.teacher, self.teacher_steps)

    @torch.no_grad()
    def sample_flow(self, hidden, noise, steps=16):
        """Evaluate the intermediate FM head; original head.sample is MeanFlow-only."""
        if steps < 1:
            raise ValueError('steps must be positive')
        head = self.model.head
        cond = head.cond_proj(hidden.to(self.model.dtype))
        z = noise.to(self.model.dtype)
        guidance = torch.ones(len(z), device=z.device)
        for i in range(steps):
            z = z + head.velocity(z, cond, i / steps, 0.0, guidance) / steps
        return z
