"""BF16 forward parameters with FP32 master weights for optimizer updates."""

from collections.abc import Iterable

import torch


def prepare_mixed_precision(parameters: Iterable[torch.nn.Parameter],
                            param_dtype: torch.dtype) -> None:
    """Downcast parameters and retain FP32 masters for trainable parameters."""
    with torch.no_grad():
        for parameter in parameters:
            if parameter.requires_grad:
                parameter._fp32_master = parameter.detach().float().clone()
            parameter.data = parameter.data.to(param_dtype)


def upcast_for_optimizer(parameters: Iterable[torch.nn.Parameter]) -> None:
    """Temporarily expose FP32 trainable weights and gradients to the optimizer."""
    with torch.no_grad():
        for parameter in parameters:
            if parameter.requires_grad and parameter.grad is not None:
                parameter._forward_data = parameter.data
                parameter.data = parameter._fp32_master
                parameter.grad = parameter.grad.float()


def downcast_after_optimizer(parameters: Iterable[torch.nn.Parameter],
                             param_dtype: torch.dtype) -> None:
    """Copy updated FP32 masters back to forward parameters."""
    with torch.no_grad():
        for parameter in parameters:
            if parameter.requires_grad and parameter.grad is not None:
                parameter._forward_data.copy_(parameter.data)
                parameter.data = parameter._forward_data
                parameter.grad = parameter.grad.to(param_dtype)


def optimizer_state_to_fp32(optimizer: torch.optim.Optimizer) -> None:
    """Keep restored floating-point optimizer state in FP32."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                state[key] = value.float()
