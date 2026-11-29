"""Checks for the isolated LoRA-only training path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pytest
from safetensors.torch import load_file

from haru.models.haru import HaruModel
from haru.training.lora_train import (LoRAOnlyWrapper, load_adapter, main,
                                      save_checkpoint)
from test_training import example, tiny_model


def test_imf_boundary_jvp_and_stop_gradient_analytically():
    from haru.training.objective import imf_compound_prediction
    a = torch.tensor(2.0, requires_grad=True)
    z = torch.tensor([[0.3], [0.8]])
    t, r = torch.tensor([0.7, 0.6]), torch.tensor([0.2, 0.6])
    # u = a*z + 3*t + 5*r. Total derivative uses v=u(z,t,t),
    # not the conditional noise-data target, and holds r fixed.
    def fn(z, t, r):
        return a * z + 3 * t[:, None] + 5 * r[:, None]
    compound, derivative = imf_compound_prediction(fn, z, t, r)
    v = 2 * z + 8 * t[:, None]
    expected_derivative = 2 * v + 3
    torch.testing.assert_close(derivative, expected_derivative)
    torch.testing.assert_close(compound, fn(z, t, r) + (t-r)[:, None] * expected_derivative)
    torch.testing.assert_close(compound[1], fn(z, t, r)[1])
    compound.sum().backward()
    torch.testing.assert_close(a.grad, z.sum())


def test_direct_joint_imf_cli_updates_both_adapters_and_exports(tmp_path):
    import copy
    from safetensors.torch import save_file
    base = tiny_model()
    data = tmp_path / 'data'
    data.mkdir()
    save_file({k: v.contiguous() for k, v in example(base).items()}, str(data / '0.safetensors'))
    common = ['lora_train', '--model', 'tiny', '--data', str(data), '--device', 'cpu',
              '--param-dtype', 'float32', '--epochs', '1', '--batch-size', '1',
              '--accumulation', '1', '--num-workers', '0', '--lora-rank', '2',
              '--lora-alpha', '4', '--lora-dropout', '0', '--export-merged']
    def run(output, extra):
        with patch('sys.argv', common + ['--output', str(output)] + extra), patch.object(
                HaruModel, 'from_pretrained', side_effect=lambda *a, **k: copy.deepcopy(base)):
            main()
    run(tmp_path / 'flow', ['--stage', 'flow'])
    flow = tmp_path / 'flow/epoch-0001'
    assert (flow / 'model.safetensors').exists()
    load_adapter(copy.deepcopy(base), flow)
    run(tmp_path / 'imf', [])
    imf = tmp_path / 'imf/epoch-0001'
    assert (imf / 'model.safetensors').exists()
    after = load_file(str(imf / 'lora.safetensors'))
    for prefix in ('lm.', 'head.'):
        assert any(torch.count_nonzero(v) > 0 for k, v in after.items()
                   if k.startswith(prefix) and k.endswith('lora_b'))
    adapted = load_adapter(copy.deepcopy(base), imf)
    hidden = torch.randn(1, base.config.hidden_size)
    noise = torch.randn(1, base.config.latent_dim)
    generated = adapted.head.sample(hidden, noise, guidance=1.0, steps=1)
    assert generated.shape == noise.shape and torch.isfinite(generated).all()
    metadata = json.loads((imf / 'training.json').read_text())
    metadata['imf_objective_version'] = 2
    (imf / 'training.json').write_text(json.dumps(metadata))
    with pytest.raises(SystemExit):
        run(tmp_path / 'old_resume', ['--stage', 'imf', '--resume', str(imf)])


def test_lora_only_freezes_every_pretrained_parameter():
    model = tiny_model()
    wrapper = LoRAOnlyWrapper(model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj').train()
    text, audio = wrapper(example(model))
    (text + 0.1 * audio).backward()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert all(name.endswith(('lora_a', 'lora_b')) for name, _ in trainable)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in trainable)
    for module in (model.codec, model.model_audio_proj, model.user_audio_proj, model.head):
        assert all(not p.requires_grad and p.grad is None for p in module.parameters())
        assert not module.training


def test_optional_audio_head_lora_receives_gradients_and_freezes_base():
    model = tiny_model()
    wrapper = LoRAOnlyWrapper(
        model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj',
        'latent_proj,cond_proj,fc1,fc2,ada,gate_proj,up_proj,down_proj,proj').train()
    text, audio = wrapper(example(model))
    (text + audio).backward()
    head_trainable = [(name, parameter) for name, parameter in model.head.named_parameters()
                      if parameter.requires_grad]
    assert wrapper.head_matches
    assert model.head.training
    assert head_trainable
    assert all(name.endswith(('lora_a', 'lora_b')) for name, _ in head_trainable)
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for _, parameter in head_trainable)
    assert all(not parameter.requires_grad for name, parameter in model.head.named_parameters()
               if not name.endswith(('lora_a', 'lora_b')))


def test_audio_head_distillation_updates_only_student_head_adapters():
    base = tiny_model()
    teacher = LoRAOnlyWrapper(
        base, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj',
        'latent_proj,cond_proj,fc1,fc2,ada,gate_proj,up_proj,down_proj,proj').model.head
    model = tiny_model()
    wrapper = LoRAOnlyWrapper(
        model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj',
        'latent_proj,cond_proj,fc1,fc2,ada,gate_proj,up_proj,down_proj,proj',
        teacher=teacher.eval().requires_grad_(False), teacher_steps=2).train()
    for parameter in model.lm.parameters():
        parameter.requires_grad = False
    text, audio = wrapper(example(model))
    (text + audio).backward()
    assert all(parameter.grad is None for parameter in model.lm.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.head.named_parameters()
               if name.endswith(('lora_a', 'lora_b')))
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_improved_meanflow_updates_lm_and_audio_head_adapters_without_teacher():
    model = tiny_model()
    wrapper = LoRAOnlyWrapper(
        model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj',
        'latent_proj,cond_proj,fc1,fc2,ada,gate_proj,up_proj,down_proj,proj',
        stage='imf', imf_options={'imf_fm_proportion': 0.5}).train()
    text, audio, diagnostics = wrapper(example(model), return_diagnostics=True)
    assert torch.isfinite(text) and torch.isfinite(audio)
    assert diagnostics.keys() >= {
        'adaptive_loss', 'raw_mse', 'fm_anchor_loss', 'meanflow_loss',
        'fm_anchor_count', 'meanflow_count',
        'target_count', 'time_gap_mean',
        'du_dt_norm', 'normalization_weight_mean',
    }
    assert (diagnostics['fm_anchor_count'] + diagnostics['meanflow_count'] == diagnostics['target_count'])
    assert all(torch.isfinite(diagnostics[key]) for key in (
        'adaptive_loss', 'raw_mse', 'time_gap_mean', 'du_dt_norm',
        'normalization_weight_mean'))
    (text + 0.1 * audio).backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.lm.named_parameters()
               if name.endswith(('lora_a', 'lora_b')))
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.head.named_parameters()
               if name.endswith(('lora_a', 'lora_b')))


def test_adapter_and_merged_exports():
    model = tiny_model()
    wrapper = LoRAOnlyWrapper(model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj')
    optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad])
    args = SimpleNamespace(model='tiny', lora_rank=2, lora_alpha=4,
                           lora_dropout=0, lora_targets='q_proj,k_proj,v_proj,o_proj',
                           audio_weight=0.1)
    with TemporaryDirectory() as root:
        output = Path(root) / 'checkpoint'
        save_checkpoint(output, wrapper, optimizer, args, 1, 3, export_merged=True)
        assert load_file(str(output / 'lora.safetensors'))
        assert json.loads((output / 'adapter_config.json').read_text())['rank'] == 2
        assert json.loads((output / 'training.json').read_text())['imf_objective_version'] == 4
        merged = HaruModel.from_pretrained(str(output), device='cpu', dtype=torch.float32)
        assert not any('lora_' in key for key in merged.state_dict())
        attached = load_adapter(tiny_model(), output)
        assert any(name.endswith('lora_a') for name, _ in attached.named_parameters())


def test_lora_cli_one_step_and_direct_export():
    from safetensors.torch import save_file

    base = tiny_model()
    sample = example(base)
    with TemporaryDirectory() as root:
        root = Path(root)
        data = root / 'data'
        data.mkdir()
        save_file({key: value.contiguous() for key, value in sample.items()},
                  str(data / '00000000.safetensors'))
        output = root / 'run'
        argv = [
            'lora_train', '--model', 'tiny', '--data', str(data),
            '--output', str(output), '--device', 'cpu', '--epochs', '1',
            '--tensorboard-dir', str(output / 'tensorboard'),
            '--batch-size', '1', '--accumulation', '1', '--num-workers', '0',
            '--max-positions', '32', '--lora-rank', '2', '--lora-alpha', '4',
            '--lora-dropout', '0', '--lora-targets', 'q_proj,k_proj,v_proj,o_proj',
            '--export-merged',
            '--no-audio-head-lora',
        ]
        with (patch('sys.argv', argv),
              patch.object(HaruModel, 'from_pretrained', return_value=base)):
            main()
        checkpoint = output / 'epoch-0001'
        assert (checkpoint / 'lora.safetensors').exists()
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        tags = EventAccumulator(str(output / 'tensorboard')).Reload().Tags()['scalars']
        assert {'train/audio_loss', 'train/text_loss', 'train/grad_norm', 'train/lr'} <= set(tags)
        loaded = HaruModel.from_pretrained(str(checkpoint), device='cpu', dtype=torch.float32)
        from dataclasses import replace
        assert loaded.config == replace(base.config, head=replace(base.config.head, guidance_scale=1.0))


def test_separate_head_settings_export_and_optimizer_resume():
    from haru.training.lora_train import build_optimizer, restore_optimizer
    from haru.training.lora import LoRALinear, merged_model_state

    model = tiny_model()
    targets = 'ffn.gate_proj,ffn.up_proj,ffn.down_proj'
    wrapper = LoRAOnlyWrapper(model, 2, 4, 0, 'q_proj,k_proj,v_proj,o_proj',
                              targets, head_rank=3, head_alpha=6)
    assert wrapper.head_matches
    assert all(name.startswith('layers.') and '.ffn.' in name
               for name in wrapper.head_matches)
    assert all(not p.requires_grad for name, p in model.head.named_parameters()
               if '.ffn.' not in name)
    optimizer = build_optimizer(model, 5e-5, 2e-6)
    assert [(g['name'], g['lr']) for g in optimizer.param_groups] == [
        ('lm', 5e-5), ('head', 2e-6)]
    all_params = [p for p in wrapper.parameters() if p.requires_grad]
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {
        id(p) for p in all_params}
    # Simulate an existing one-group checkpoint with nonzero Adam moments.
    legacy = torch.optim.AdamW(all_params, lr=1e-4)
    for index, p in enumerate(all_params):
        p.grad = torch.full_like(p, (index + 1) * 0.01)
    legacy.step()
    restore_optimizer(optimizer, legacy.state_dict())
    for p in all_params:
        torch.testing.assert_close(optimizer.state[p]['exp_avg'], legacy.state[p]['exp_avg'])
    assert [g['lr'] for g in optimizer.param_groups] == [5e-5, 2e-6]
    restored = build_optimizer(model, 5e-5, 1e-6)
    restore_optimizer(restored, optimizer.state_dict())
    assert restored.param_groups[1]['lr'] == 1e-6
    for p in all_params:
        torch.testing.assert_close(restored.state[p]['exp_avg'], optimizer.state[p]['exp_avg'])

    args = SimpleNamespace(model='tiny', lora_rank=2, lora_alpha=4,
                           lora_dropout=0, lora_targets='q_proj,k_proj,v_proj,o_proj',
                           audio_weight=0.9, audio_head_lora=True,
                           head_lora_targets=targets, head_lora_rank=3, head_lora_alpha=6,
                           lr=5e-5, head_lr=2e-6, stage='imf')
    with TemporaryDirectory() as root:
        output = Path(root) / 'checkpoint'
        save_checkpoint(output, wrapper, optimizer, args, 1, 1, export_merged=True)
        attached = load_adapter(tiny_model(), output)
        head_modules = [m for m in attached.head.modules() if isinstance(m, LoRALinear)]
        assert head_modules and all(m.rank == 3 and m.scale == 2 for m in head_modules)
        expected = merged_model_state(model)
        exported = load_file(str(output / 'model.safetensors'))
        for name in expected:
            if name.startswith(('lm.', 'head.')) and 'weight' in name:
                torch.testing.assert_close(exported[name], expected[name])
        for name, value in model.state_dict().items():
            if name.endswith(('lora_a', 'lora_b')):
                torch.testing.assert_close(attached.state_dict()[name], value)
