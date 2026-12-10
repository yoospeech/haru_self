"""CPU tests with the real Haru modules and a tiny Qwen backbone; no downloads."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from haru.config import HaruConfig
from haru.models.haru import HaruModel
from haru.session import DuplexConfig, DuplexSession
from haru.training.data import FrameCollator, make_dataloader, materialize_online_batch, validate
from haru.training.lora import apply_lora, merged_model_state
from haru.training.train import save_checkpoint
from haru.training.wrapper import HaruTrainingWrapper


def tiny_model():
    path = Path(__file__).resolve().parents[2] / 'haru_mlx/tests/parity/tiny_config.json'
    config = json.loads(path.read_text())
    config.update(pad_token_id=0, eop_token_id=1)
    config['lm'].update(vocab_size=32, eos_token_id=2)
    model = HaruModel(HaruConfig.from_dict(config))
    # Codec convolutions are torch.empty until checkpoint loading.
    with torch.no_grad():
        for parameter in model.codec.parameters():
            parameter.normal_(0, 0.02)
    model.tokenizer = Tokenizer(WordLevel({'[UNK]': 0, 'hello': 1}, unk_token='[UNK]'))
    model.tokenizer.pre_tokenizer = Whitespace()
    return model


def example(model):
    n, d = 6, model.config.latent_dim
    return dict(tokens=torch.tensor([3, 4, 0, 1, 5, 6]),
                model_latents=torch.randn(n, d), user_latents=torch.randn(n, d),
                model_mask=torch.tensor([False, False, True, True, True, True]),
                user_mask=torch.tensor([False, False, False, True, True, True]),
                loss_mask=torch.tensor([False, False, False, True, True, True]))


class TrainingTests(unittest.TestCase):
    def test_tensorboard_and_mid_epoch_checkpoint_resume(self):
        from haru.training.train import main
        from safetensors.torch import save_file
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with TemporaryDirectory() as root:
            root = Path(root)
            data = root / 'data'
            data.mkdir()
            for i in range(3):
                save_file(self.data, str(data / f'{i}.safetensors'))
            initial = copy.deepcopy(self.model)
            common = ['train', '--model', 'tiny', '--data', str(data), '--device', 'cpu',
                      '--epochs', '1', '--batch-size', '1', '--accumulation', '1',
                      '--lora-rank', '2', '--save-interval', '1']
            def run(output, extra):
                with (patch('sys.argv', common + ['--output', str(output),
                             '--tensorboard-dir', str(output / 'tb')] + extra),
                      patch.object(HaruModel, 'from_pretrained',
                                   side_effect=lambda *a, **kw: copy.deepcopy(initial))):
                    main()
            first, resumed = root / 'first', root / 'resumed'
            run(first, [])
            run(resumed, ['--resume', str(first / 'step-00000001')])
            a = load_file(str(first / 'epoch-0001/training.safetensors'))
            b = load_file(str(resumed / 'epoch-0001/training.safetensors'))
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            events = EventAccumulator(str(resumed / 'tb')).Reload()
            self.assertEqual([v.step for v in events.Scalars('train/audio_loss')], [2, 3])
            self.assertIn('gradient/lora_grad_norm', events.Tags()['scalars'])

    def setUp(self):
        # Exercise portable CPU kernels; some ARM oneDNN builds reject codec conv shapes.
        mkldnn_enabled = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        self.addCleanup(setattr, torch.backends.mkldnn, 'enabled', mkldnn_enabled)
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.model = tiny_model()
        self.data = example(self.model)

    def test_flow_gradients_and_frozen_codec_backbone(self):
        wrapper = HaruTrainingWrapper(self.model, train_audio_projectors=True).train()
        frozen_before = {
            f'{name}.{key}': value.detach().clone()
            for name, module in (('codec', self.model.codec), ('lm', self.model.lm))
            for key, value in module.state_dict().items()
        }
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=1e-3)
        text, audio = wrapper(validate(self.data, self.model.config))
        (text + audio).backward()
        for module in (self.model.head, self.model.model_audio_proj, self.model.user_audio_proj):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.codec.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.lm.parameters()))
        self.assertFalse(self.model.codec.training)
        optimizer.step()
        for name, module in (('codec', self.model.codec), ('lm', self.model.lm)):
            for key, value in module.state_dict().items():
                self.assertTrue(torch.equal(frozen_before[f'{name}.{key}'], value))

    def test_head_only_freezes_conditioning_path(self):
        wrapper = HaruTrainingWrapper(self.model, head_only=True).train()
        self.assertTrue(all(p.requires_grad for p in self.model.head.parameters()))
        for module in (self.model.lm, self.model.model_audio_proj,
                       self.model.user_audio_proj, self.model.codec):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
        text, audio = wrapper(validate(self.data, self.model.config))
        (text + audio).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in self.model.head.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.model_audio_proj.parameters()))

    def test_next_frame_shift_and_prompt_mask(self):
        wrapper = HaruTrainingWrapper(self.model).eval()
        text, _ = wrapper(self.data)
        inputs = {k: self.data[k][None, :-1] for k in
                  ('tokens', 'model_latents', 'user_latents', 'model_mask', 'user_mask')}
        h = self.model.lm(inputs_embeds=self.model.embed(**inputs), use_cache=False).last_hidden_state[0]
        expected = torch.nn.functional.cross_entropy(self.model.logits(h[2:]), self.data['tokens'][3:])
        torch.testing.assert_close(text, expected)
        # Final frame user audio must not influence any supervised output.
        changed = {k: v.clone() for k, v in self.data.items()}
        changed['user_latents'][-1] += 1000
        torch.manual_seed(1)
        original = wrapper(self.data)
        torch.manual_seed(1)
        altered = wrapper(changed)
        for x, y in zip(original, altered):
            torch.testing.assert_close(x, y)

    def test_dataset_collate_dataloader_batch_model_logits_loss_step(self):
        short = {key: value[:4].clone() for key, value in self.data.items()}
        validate(short, self.model.config)
        loader = make_dataloader([self.data, short], self.model.config,
                                 batch_size=2, shuffle=False, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(batch['tokens'].shape, (2, 6))
        self.assertEqual(batch['lengths'].tolist(), [6, 4])
        self.assertTrue(batch['attention_mask'][0].all())
        self.assertFalse(batch['attention_mask'][1, 4:].any())
        self.assertFalse(batch['loss_mask'][1, 4:].any())

        # Explicitly exercise batch -> model -> logits before wrapper losses.
        inputs = {key: batch[key][:, :-1] for key in
                  ('tokens', 'model_latents', 'user_latents', 'model_mask', 'user_mask')}
        hidden = self.model.lm(
            inputs_embeds=self.model.embed(**inputs),
            attention_mask=batch['attention_mask'][:, :-1],
            use_cache=False,
        ).last_hidden_state
        logits = self.model.logits(hidden)
        self.assertEqual(logits.shape, (2, 5, 32))

        wrapper = HaruTrainingWrapper(self.model).train()
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=1e-3)
        before = self.model.head.final.proj.weight.detach().clone()
        text, audio = wrapper(batch)
        loss = text + audio
        self.assertTrue(torch.isfinite(loss))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, self.model.head.final.proj.weight))

    def test_online_materialization_uses_model_codec_device(self):
        frame = self.model.config.frame_samples
        raw = {
            'tokens': torch.tensor([0, 0, 1, 1, 0]),
            'question': torch.randn(2 * frame),
            'response': torch.randn(2 * frame),
            'question_frames': 2,
            'response_frames': 2,
            'reference': None,
            'source': 'synthetic',
        }
        batch = materialize_online_batch([raw], self.model, max_positions=8)
        self.assertEqual(batch['tokens'].device, self.model.device)
        self.assertEqual(batch['tokens'].shape, (1, 6))
        self.assertEqual(batch['model_mask'][0].tolist(), [True, True, True, True, True, True])
        self.assertEqual(batch['user_mask'][0].tolist(), [True, True, True, True, True, True])
        self.assertEqual(batch['loss_mask'][0].tolist(), [False, True, True, True, True, True])

    def test_online_materialization_accepts_synchronized_channels(self):
        frame = self.model.config.frame_samples
        raw = {
            'tokens': torch.tensor([0, 1, 1]),
            'user_audio': torch.randn(3 * frame),
            'model_audio': torch.randn(3 * frame),
            'reference': None,
            'system_prompt': '',
            'source': 'emilia-synthetic',
        }
        batch = materialize_online_batch([raw], self.model, max_positions=8)
        self.assertEqual(batch['tokens'].shape, (1, 4))
        self.assertEqual(batch['model_latents'].shape, (1, 4, self.model.config.latent_dim))
        self.assertTrue(torch.isfinite(batch['user_latents']).all())
        self.assertTrue(torch.isfinite(batch['model_latents']).all())

    def test_collated_text_loss_matches_unpadded_examples(self):
        short = {key: value[:4].clone() for key, value in self.data.items()}
        batch = FrameCollator(self.model.config.pad_token_id, self.model.config.latent_dim)([self.data, short])
        wrapper = HaruTrainingWrapper(self.model).eval()
        batch_text, _ = wrapper(batch)
        first_text, _ = wrapper(self.data)
        second_text, _ = wrapper(short)
        first_count = int(self.data['loss_mask'][1:].sum())
        second_count = int(short['loss_mask'][1:].sum())
        expected = (first_text * first_count + second_text * second_count) / (first_count + second_count)
        torch.testing.assert_close(batch_text, expected, rtol=2e-5, atol=2e-5)

        # Storage padding must not change either loss, even if its values are hostile.
        hostile = {key: value.clone() for key, value in batch.items()}
        hostile['tokens'][1, 4:] = 31
        hostile['model_latents'][1, 4:] = 1e4
        hostile['user_latents'][1, 4:] = -1e4
        torch.manual_seed(123)
        baseline = wrapper(batch)
        torch.manual_seed(123)
        changed = wrapper(hostile)
        for actual, wanted in zip(changed, baseline):
            torch.testing.assert_close(actual, wanted)

    def test_validation_rejects_corrupt_samples(self):
        corrupt = {key: value.clone() for key, value in self.data.items()}
        corrupt['model_latents'][2, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite float'):
            validate(corrupt, self.model.config)
        corrupt = {key: value.clone() for key, value in self.data.items()}
        corrupt['tokens'][2] = self.model.config.lm['vocab_size']
        with self.assertRaisesRegex(ValueError, 'outside vocabulary'):
            validate(corrupt, self.model.config)
        corrupt = {key: value.clone() for key, value in self.data.items()}
        corrupt['loss_mask'].zero_()
        with self.assertRaisesRegex(ValueError, 'no next-frame targets'):
            validate(corrupt, self.model.config)

    def test_text_gradient_accumulation_matches_single_batch(self):
        first = {key: value.clone() for key, value in self.data.items()}
        second = {key: value[:4].clone() for key, value in self.data.items()}
        for item in (first, second):
            item['model_mask'].zero_()
            item['user_mask'].zero_()
        model_batch = copy.deepcopy(self.model)
        model_micro = copy.deepcopy(self.model)
        wrapper_batch = HaruTrainingWrapper(model_batch, train_backbone=True).eval()
        wrapper_micro = HaruTrainingWrapper(model_micro, train_backbone=True).eval()
        collator = FrameCollator(self.model.config.pad_token_id, self.model.config.latent_dim)
        wrapper_batch(collator([first, second]))[0].backward()
        counts = [int(item['loss_mask'][1:].sum()) for item in (first, second)]
        total = sum(counts)
        for item, count in zip((first, second), counts):
            (wrapper_micro(item)[0] * (count / total)).backward()
        for (name_a, parameter_a), (name_b, parameter_b) in zip(
                wrapper_batch.named_parameters(), wrapper_micro.named_parameters()):
            self.assertEqual(name_a, name_b)
            if parameter_a.grad is not None:
                torch.testing.assert_close(parameter_a.grad, parameter_b.grad, rtol=2e-5, atol=2e-6)

    def test_fixed_objective_decreases(self):
        wrapper = HaruTrainingWrapper(self.model).train()
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=2e-3)
        torch.manual_seed(123)
        initial = sum(wrapper(self.data)).item()
        for _ in range(12):
            torch.manual_seed(123)
            loss = sum(wrapper(self.data))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.manual_seed(123)
        final = sum(wrapper(self.data)).item()
        self.assertLess(final, initial)

    def test_lora_trains_adapters_and_merges_to_original_state(self):
        original_keys = set(self.model.state_dict())
        matches = apply_lora(self.model.lm, rank=2, alpha=4, dropout=0,
                             targets='q_proj,k_proj,v_proj,o_proj')
        self.assertTrue(matches)
        wrapper = HaruTrainingWrapper(self.model)
        for name, parameter in self.model.lm.named_parameters():
            parameter.requires_grad = name.endswith(('lora_a', 'lora_b'))
        sum(wrapper(self.data)).backward()
        trainable = [(name, parameter) for name, parameter in self.model.lm.named_parameters()
                     if parameter.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all(name.endswith(('lora_a', 'lora_b')) for name, _ in trainable))
        self.assertTrue(any(parameter.grad is not None for _, parameter in trainable))
        merged = merged_model_state(self.model)
        self.assertEqual(set(merged), original_keys)
        restored = tiny_model()
        restored.load_state_dict(merged, strict=True)

    def test_distill_only_updates_student_head(self):
        wrapper = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=2).train()
        frozen_before = {
            f'{name}.{key}': value.detach().clone()
            for name, module in (('teacher', wrapper.teacher), ('lm', self.model.lm),
                                 ('model_audio_proj', self.model.model_audio_proj),
                                 ('user_audio_proj', self.model.user_audio_proj))
            for key, value in module.state_dict().items()
        }
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=1e-3)
        text, audio = wrapper(self.data)
        (text + audio).backward()
        self.assertTrue(any(p.grad is not None for p in self.model.head.parameters()))
        self.assertTrue(all(p.grad is None for p in wrapper.teacher.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.model_audio_proj.parameters()))
        self.assertTrue(torch.isfinite(audio))
        optimizer.step()
        for name, module in (('teacher', wrapper.teacher), ('lm', self.model.lm),
                             ('model_audio_proj', self.model.model_audio_proj),
                             ('user_audio_proj', self.model.user_audio_proj)):
            for key, value in module.state_dict().items():
                self.assertTrue(torch.equal(frozen_before[f'{name}.{key}'], value))

    def test_flow_and_distillation_interval_contract(self):
        # FM trains the instantaneous field at h=0.
        flow = HaruTrainingWrapper(self.model, stage='flow').eval()
        with patch.object(self.model.head, 'velocity', wraps=self.model.head.velocity) as velocity:
            flow(self.data)
        self.assertEqual(velocity.call_count, 1)
        self.assertEqual(velocity.call_args.args[3], 0.0)
        self.assertTrue(torch.equal(velocity.call_args.args[4],
                                    torch.ones_like(velocity.call_args.args[4])))

        # Endpoint distillation integrates that teacher with h=0 and trains
        # the original one-step head interface at h=1.
        distill = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=3).eval()
        with (patch.object(distill.teacher, 'velocity', wraps=distill.teacher.velocity) as teacher_velocity,
              patch.object(self.model.head, 'velocity', wraps=self.model.head.velocity) as student_velocity):
            distill(self.data)
        self.assertEqual(teacher_velocity.call_count, 3)
        self.assertTrue(all(call.args[3] == 0.0 for call in teacher_velocity.call_args_list))
        self.assertEqual(student_velocity.call_count, 1)
        self.assertEqual(student_velocity.call_args.args[2:4], (0.0, 1.0))

    def test_text_only_and_invalid_examples(self):
        self.data['model_mask'].zero_()
        wrapper = HaruTrainingWrapper(self.model, train_backbone=True)
        text, audio = wrapper(self.data)
        (text + audio).backward()
        self.assertEqual(audio.item(), 0)
        self.assertTrue(any(p.grad is not None for p in self.model.lm.parameters()))
        self.model.zero_grad(set_to_none=True)
        frozen = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=2)
        frozen_text, frozen_audio = frozen(self.data)
        (frozen_text + frozen_audio).backward()
        self.assertEqual(frozen_audio.item(), 0)
        self.data['loss_mask'].zero_()
        with self.assertRaises(ValueError):
            validate(self.data, self.model.config)
        self.data['loss_mask'][0] = True
        with self.assertRaises(ValueError):
            validate(self.data, self.model.config)

    def test_export_loads_with_original_loader(self):
        wrapper = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=2)
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad])
        args = SimpleNamespace(stage='distill', model='tiny', train_backbone=False, teacher_steps=2)
        with TemporaryDirectory() as root:
            out = Path(root) / 'export'
            save_checkpoint(out, wrapper, optimizer, 1, args)
            loaded = HaruModel.from_pretrained(str(out), device='cpu', dtype=torch.float32)
            self.assertEqual(loaded.config.head.guidance_scale, 1.0)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(value, loaded.state_dict()[key])
            h, noise = torch.randn(2, 64), torch.randn(2, 64)
            torch.testing.assert_close(self.model.head.sample(h, noise, guidance=1), loaded.head.sample(h, noise))
            session = DuplexSession(loaded, config=DuplexConfig(
                guidance_scale=1.0, max_frames=2, seed=3, codec_backend='torch',
            ))
            first = session.start()
            second = session.step(torch.zeros(loaded.config.frame_samples))
            self.assertEqual(first.audio.shape, (loaded.config.frame_samples,))
            self.assertEqual(second.audio.shape, (loaded.config.frame_samples,))
            self.assertTrue(torch.isfinite(torch.from_numpy(first.audio)).all())
            self.assertTrue(second.done)

    def test_flow_is_not_exported_as_meanflow(self):
        wrapper = HaruTrainingWrapper(self.model)
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad])
        args = SimpleNamespace(stage='flow', model='tiny', train_backbone=False, teacher_steps=2)
        with TemporaryDirectory() as root:
            out = Path(root) / 'flow'
            save_checkpoint(out, wrapper, optimizer, 1, args)
            self.assertTrue((out / 'training.safetensors').exists())
            self.assertFalse((out / 'model.safetensors').exists())

    def test_torchrun_two_process_lora_training(self):
        wrapper = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=2)
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad])
        args = SimpleNamespace(stage='distill', model='tiny', train_backbone=False, teacher_steps=2)
        with TemporaryDirectory() as root:
            root = Path(root)
            base, data, output = root / 'base', root / 'data', root / 'ddp'
            save_checkpoint(base, wrapper, optimizer, 1, args)
            data.mkdir()
            from safetensors.torch import save_file
            for index in range(4):
                save_file({key: value.cpu().contiguous() for key, value in self.data.items()},
                          str(data / f'{index:08d}.safetensors'))
            command = [
                sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                '-m', 'haru.training.train', '--model', str(base), '--data', str(data),
                '--output', str(output), '--device', 'cpu', '--epochs', '1', '--batch-size', '1',
                '--accumulation', '2', '--lora-rank', '2', '--lora-alpha', '4',
                '--lora-targets', 'q_proj,k_proj,v_proj,o_proj',
            ]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
            checkpoint = output / 'epoch-0001'
            self.assertTrue((checkpoint / 'training.safetensors').exists())
            metadata = json.loads((checkpoint / 'training.json').read_text())
            self.assertEqual(metadata['lora_rank'], 2)
            state = torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=True)
            self.assertEqual(len(state['rank_rngs']), 2)
            self.assertFalse(torch.equal(state['rank_rngs'][0]['cpu'], state['rank_rngs'][1]['cpu']))
            resume_command = command.copy()
            resume_command[resume_command.index('--epochs') + 1] = '2'
            resume_command.extend(['--resume', str(checkpoint)])
            subprocess.run(resume_command, check=True, capture_output=True, text=True, timeout=90)
            self.assertTrue((output / 'epoch-0002' / 'training.safetensors').exists())

    def test_prepare_train_resume_and_distill_cli(self):
        import numpy as np
        import soundfile as sf
        from haru.training.prepare import main as prepare
        from haru.training.train import main as train
        wrapper = HaruTrainingWrapper(self.model, stage='distill', teacher_steps=2)
        optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad])
        args = SimpleNamespace(stage='distill', model='tiny', train_backbone=False, teacher_steps=2)
        with TemporaryDirectory() as root:
            root = Path(root)
            base = root / 'base'
            save_checkpoint(base, wrapper, optimizer, 1, args)
            sf.write(root / 'audio.wav', np.zeros(9600, dtype=np.float32), 24000)
            manifest = root / 'data.jsonl'
            row = json.dumps({'user_audio': 'audio.wav', 'model_audio': 'audio.wav',
                              'frame_token_ids': [0, 1, 5],
                              'frame_user_mask': [True, True, False],
                              'frame_model_mask': [False, False, True],
                              'frame_loss_mask': [False, False, True]})
            manifest.write_text(row + '\n' + row + '\n')
            data = root / 'data'
            with patch('sys.argv', ['prepare', '--model', str(base), '--manifest', str(manifest),
                                    '--output', str(data), '--device', 'cpu']):
                prepare()
            aligned = load_file(str(data / '00000000.safetensors'))
            self.assertEqual(aligned['user_mask'][-3:].tolist(), [True, True, False])
            self.assertEqual(aligned['model_mask'][-3:].tolist(), [False, False, True])
            self.assertEqual(aligned['loss_mask'][-3:].tolist(), [False, False, True])
            data_repeat = root / 'data-repeat'
            with patch('sys.argv', ['prepare', '--model', str(base), '--manifest', str(manifest),
                                    '--output', str(data_repeat), '--device', 'cpu']):
                prepare()
            for source in sorted(data.glob('*.safetensors')):
                repeated = load_file(str(data_repeat / source.name))
                for key, value in load_file(str(source)).items():
                    self.assertTrue(torch.equal(value, repeated[key]))
            stage1_manifest = root / 'stage1.jsonl'
            stage1_rows = [
                {'task': 'asr', 'user_audio': 'audio.wav', 'frame_token_ids': [0, 1, 5]},
                {'task': 'speech_continuation', 'model_audio': 'audio.wav', 'frame_token_ids': [0, 1, 5]},
                {'task': 'text_rehearsal', 'text': 'hello hello'},
            ]
            stage1_manifest.write_text(''.join(json.dumps(item) + '\n' for item in stage1_rows))
            stage1_data = root / 'stage1'
            with patch('sys.argv', ['prepare', '--model', str(base), '--manifest', str(stage1_manifest),
                                    '--output', str(stage1_data), '--device', 'cpu']):
                prepare()
            asr = load_file(str(stage1_data / '00000000.safetensors'))
            speech = load_file(str(stage1_data / '00000001.safetensors'))
            text_only = load_file(str(stage1_data / '00000002.safetensors'))
            self.assertTrue(asr['user_mask'][-3:].all() and not asr['model_mask'][-3:].any())
            self.assertTrue(speech['model_mask'][-3:].all() and not speech['user_mask'][-3:].any())
            self.assertFalse(text_only['model_mask'].any() or text_only['user_mask'].any())
            provenance = json.loads((stage1_data / 'provenance.json').read_text())
            self.assertEqual(provenance['task_counts'], {
                'asr': 1, 'speech_continuation': 1, 'text_rehearsal': 1,
            })
            invalid_manifest = root / 'invalid.jsonl'
            invalid_manifest.write_text(json.dumps({
                'task': 'asr', 'user_audio': 'audio.wav', 'model_audio': 'audio.wav',
                'frame_token_ids': [0, 1, 5],
            }) + '\n')
            with (patch('sys.argv', ['prepare', '--model', str(base),
                                     '--manifest', str(invalid_manifest),
                                     '--output', str(root / 'invalid'), '--device', 'cpu']),
                  self.assertRaisesRegex(ValueError, 'asr does not accept')):
                prepare()
            common = ['train', '--model', str(base), '--data', str(data), '--validation-data', str(data),
                      '--device', 'cpu', '--batch-size', '2', '--accumulation', '2',
                      '--num-workers', '1', '--teacher-steps', '2']
            flow = root / 'flow'
            with patch('sys.argv', common + ['--output', str(flow)]):
                train()
            incompatible = root / 'incompatible'
            incompatible.mkdir()
            (incompatible / 'training.json').write_text(json.dumps({
                'stage': 'distill', 'epoch': 1, 'base_model': str(base),
                'train_backbone': False, 'teacher_steps': 2,
            }))
            with (patch('sys.argv', common + ['--output', str(root / 'rejected'),
                                              '--resume', str(incompatible), '--epochs', '2']),
                  self.assertRaises(SystemExit)):
                train()
            with patch('sys.argv', common + ['--output', str(flow), '--resume', str(flow / 'epoch-0001'),
                                            '--epochs', '2']):
                train()
            continuous = root / 'continuous'
            with patch('sys.argv', common + ['--output', str(continuous), '--epochs', '2']):
                train()
            resumed_state = load_file(str(flow / 'epoch-0002' / 'training.safetensors'))
            continuous_state = load_file(str(continuous / 'epoch-0002' / 'training.safetensors'))
            self.assertEqual(resumed_state.keys(), continuous_state.keys())
            for key in resumed_state:
                torch.testing.assert_close(resumed_state[key], continuous_state[key], rtol=0, atol=0)
            distilled = root / 'distill'
            with patch('sys.argv', common + ['--output', str(distilled), '--stage', 'distill',
                                            '--flow-checkpoint', str(flow / 'epoch-0002')]):
                train()
            loaded = HaruModel.from_pretrained(str(distilled / 'epoch-0001'), device='cpu')
            self.assertEqual(loaded.config.head.num_steps, 1)


if __name__ == '__main__':
    unittest.main()
