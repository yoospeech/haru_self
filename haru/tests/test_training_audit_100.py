"""One hundred deterministic property checks for the training data boundary."""
from types import SimpleNamespace

import pytest
import torch

from haru.training.data import FIELDS, FrameCollator, validate


CONFIG = SimpleNamespace(
    pad_token_id=0,
    latent_dim=64,
    lm={'vocab_size': 128},
)


def make_example(generator: torch.Generator, length: int):
    loss_mask = torch.rand(length, generator=generator) > 0.35
    loss_mask[0] = False
    if not loss_mask[1:].any():
        loss_mask[-1] = True
    example = {
        'tokens': torch.randint(0, CONFIG.lm['vocab_size'], (length,), generator=generator),
        'model_latents': torch.randn(length, CONFIG.latent_dim, generator=generator),
        'user_latents': torch.randn(length, CONFIG.latent_dim, generator=generator),
        'model_mask': torch.rand(length, generator=generator) > 0.5,
        'user_mask': torch.rand(length, generator=generator) > 0.5,
        'loss_mask': loss_mask,
    }
    return validate(example, CONFIG)


@pytest.mark.parametrize('audit_seed', range(100), ids=lambda seed: f'round-{seed + 15:03d}')
def test_dataset_collate_properties_100_rounds(audit_seed):
    """Vary lengths/masks in every round and preserve every real timeline value."""
    generator = torch.Generator().manual_seed(10_000 + audit_seed)
    batch_size = 1 + audit_seed % 4
    lengths = [2 + int(torch.randint(0, 31, (), generator=generator)) for _ in range(batch_size)]
    examples = [make_example(generator, length) for length in lengths]
    batch = FrameCollator(CONFIG.pad_token_id, CONFIG.latent_dim)(examples)

    assert batch['lengths'].tolist() == lengths
    assert tuple(batch['tokens'].shape) == (batch_size, max(lengths))
    assert int(batch['loss_mask'].sum()) == sum(int(item['loss_mask'].sum()) for item in examples)
    for row, (example, length) in enumerate(zip(examples, lengths)):
        assert batch['attention_mask'][row, :length].all()
        assert not batch['attention_mask'][row, length:].any()
        for field in FIELDS:
            torch.testing.assert_close(batch[field][row, :length], example[field], rtol=0, atol=0)
        assert not batch['loss_mask'][row, length:].any()
        assert not batch['model_mask'][row, length:].any()
        assert not batch['user_mask'][row, length:].any()
        assert not batch['model_latents'][row, length:].count_nonzero()
        assert not batch['user_latents'][row, length:].count_nonzero()
        assert (batch['tokens'][row, length:] == CONFIG.pad_token_id).all()
