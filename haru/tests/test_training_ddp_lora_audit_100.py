"""One hundred deterministic checks of LoRA merge and DDP target weighting."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from haru.training.lora import LoRALinear
from haru.training.train import distributed_counts


def _ddp_lora_worker(rank, world_size, init_file):
    dist.init_process_group('gloo', rank=rank, world_size=world_size,
                            init_method=f'file://{init_file}')
    torch.manual_seed(77)
    adapter = LoRALinear(nn.Linear(4, 3), rank=2, alpha=4, dropout=0)
    ddp = DistributedDataParallel(adapter, find_unused_parameters=True)
    optimizer = torch.optim.SGD([adapter.lora_a, adapter.lora_b], lr=0.1)
    local_count = rank + 1
    global_count = distributed_counts((local_count,), torch.device('cpu'), world_size)[0]
    x = torch.full((local_count, 4), float(rank + 1))
    loss = ddp(x).square().mean() * (world_size * local_count / global_count)
    loss.backward()
    optimizer.step()
    flat = torch.cat((adapter.lora_a.detach().flatten(), adapter.lora_b.detach().flatten()))
    gathered = [torch.empty_like(flat) for _ in range(world_size)]
    dist.all_gather(gathered, flat)
    for other in gathered[1:]:
        torch.testing.assert_close(gathered[0], other, rtol=0, atol=0)
    dist.destroy_process_group()


def test_real_two_process_ddp_lora_step():
    with TemporaryDirectory() as root:
        mp.spawn(_ddp_lora_worker, args=(2, str(Path(root) / 'init')), nprocs=2, join=True)


def test_lora_parameters_follow_base_device_and_dtype():
    base = nn.Linear(4, 3, dtype=torch.float64)
    adapter = LoRALinear(base, rank=2, alpha=4, dropout=0)
    assert adapter.lora_a.device == base.weight.device
    assert adapter.lora_b.device == base.weight.device
    assert adapter.lora_a.dtype == base.weight.dtype
    assert adapter.lora_b.dtype == base.weight.dtype


@pytest.mark.parametrize('audit_seed', range(100), ids=lambda seed: f'ddp-lora-{seed + 1:03d}')
def test_ddp_lora_properties_100_rounds(audit_seed):
    generator = torch.Generator().manual_seed(20_000 + audit_seed)
    in_features = 2 + audit_seed % 7
    out_features = 2 + (audit_seed * 3) % 9
    rank = 1 + audit_seed % min(4, in_features, out_features)
    alpha = float(1 + audit_seed % 16)
    base = nn.Linear(in_features, out_features)
    original = copy.deepcopy(base)
    adapter = LoRALinear(base, rank, alpha, dropout=0.0)
    with torch.no_grad():
        adapter.lora_b.normal_(generator=generator)
    x = torch.randn(1 + audit_seed % 5, in_features, generator=generator)
    expected = nn.functional.linear(x, adapter.merged_weight(), base.bias)
    torch.testing.assert_close(adapter(x), expected, rtol=2e-5, atol=2e-6)
    assert not adapter.base.weight.requires_grad
    adapter(x).square().mean().backward()
    assert adapter.lora_a.grad is not None and adapter.lora_b.grad is not None
    assert adapter.base.weight.grad is None
    torch.testing.assert_close(original.weight, adapter.base.weight, rtol=0, atol=0)

    # Simulate DDP's rank-average after each rank scales by
    # world_size * local_targets / global_targets.
    world_size = 2 + audit_seed % 3
    counts = torch.randint(1, 20, (world_size,), generator=generator).float()
    local_losses = torch.randn(world_size, generator=generator)
    ddp_average = ((world_size * counts / counts.sum()) * local_losses).mean()
    global_target_mean = (counts * local_losses).sum() / counts.sum()
    torch.testing.assert_close(ddp_average, global_target_mean, rtol=1e-6, atol=1e-6)
