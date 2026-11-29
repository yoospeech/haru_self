import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from haru.config import HaruConfig
from haru.training.data import FlexiSLMOnlineDataset


SCRIPT = Path(__file__).resolve().parents[2] / 'preproc/FlexiSLM-Data-4M-s2s.py'
spec = importlib.util.spec_from_file_location('flexislm_preproc', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def tokenizer():
    result = Tokenizer(WordLevel({'[UNK]': 0, 'hello': 2, 'world': 3}, unk_token='[UNK]'))
    result.pre_tokenizer = Whitespace()
    return result


def write_duration_sample(shards, key, question_seconds, response_seconds):
    path = shards / f'{key}.json'
    path.write_text(json.dumps({
        'schema_version': 's2s_webdataset.v2', 'key': key, 'sample_id': key,
        'question_text': 'hello', 'response_text': 'hello world', 'audios': {},
    }))
    for role, seconds in [('question', question_seconds), ('response', response_seconds)]:
        sf.write(shards / f'{key}.{role}.wav', np.zeros(round(seconds * 8000)), 8000)
    return path


@pytest.mark.parametrize('split,ratio', [('train', 0.0), ('validation', 1.0)])
def test_online_duration_filter_excludes_boundary_before_decoding(tmp_path, monkeypatch, split, ratio):
    shards = tmp_path / 'shards'
    shards.mkdir()
    write_duration_sample(shards, 'short', 199.999, 199.999)
    write_duration_sample(shards, 'long_question', 200, 1)
    write_duration_sample(shards, 'long_response', 1, 200)
    write_duration_sample(shards, 'over', 1, 201)
    def unexpected_decode(*args, **kwargs):
        pytest.fail('duration filtering must not decode audio')
    monkeypatch.setattr('haru.training.data.load_audio', unexpected_decode)
    dataset = FlexiSLMOnlineDataset(tmp_path, HaruConfig(), tokenizer(), 512,
                                   split=split, validation_ratio=ratio)
    assert [path.stem for path in dataset.files] == ['short']
    (shards / 'short.json').unlink()
    with pytest.raises(ValueError, match='empty after audio duration filtering'):
        FlexiSLMOnlineDataset(tmp_path, HaruConfig(), tokenizer(), 512,
                             split=split, validation_ratio=ratio)


@pytest.mark.parametrize('role', ['question', 'response'])
def test_preprocessing_rejects_200_seconds_before_decoding(tmp_path, monkeypatch, role):
    path = write_duration_sample(tmp_path, 'long', 200 if role == 'question' else 1,
                                 200 if role == 'response' else 1)
    def unexpected_decode(*args, **kwargs):
        pytest.fail('rejected audio must not be decoded')
    monkeypatch.setattr(module, 'load_audio', unexpected_decode)
    audio = tmp_path / 'audio'
    audio.mkdir()
    with pytest.raises(ValueError, match=f'{role}.wav: audio duration >= 200 seconds'):
        module.convert_row(path, audio, tokenizer(), HaruConfig(), 1, 0)
    assert not list(audio.iterdir())


def test_token_placement_preserves_order_and_transition():
    tokens = module.place_tokens('hello world', tokenizer(), pad_id=10, eop_id=11,
                                 question_frames=3, gap_frames=1, response_frames=5)
    assert tokens == [10, 10, 10, 11, 2, 3, 10, 10, 10]


def test_validation_split_is_deterministic_and_respects_boundaries():
    sample_id = 'aefd70ba-2e56-46cc-a665-e4a64b22d790'
    first = module.validation_split(sample_id, ratio=0.02, seed=42)
    assert module.validation_split(sample_id, ratio=0.02, seed=42) is first
    assert module.validation_split(sample_id, ratio=0.0, seed=42) is False
    assert module.validation_split(sample_id, ratio=1.0, seed=42) is True


def test_online_dataset_reads_original_wavs_without_materialized_audio():
    source = Path('/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s')
    if not (source / 'shards/00000775.json').is_file():
        return
    dataset = FlexiSLMOnlineDataset(source, HaruConfig(), tokenizer(), max_positions=512,
                                   validation_ratio=0.0)
    index = next(i for i, path in enumerate(dataset.files) if path.stem == '00000775')
    row = dataset[index]
    assert len(row['question']) == row['question_frames'] * 3200
    assert len(row['response']) == row['response_frames'] * 3200
    assert len(row['tokens']) == row['question_frames'] + 1 + row['response_frames']
    assert row['tokens'][row['question_frames']].item() == HaruConfig().eop_token_id
    assert 2 * 24_000 <= len(row['reference']) <= 4 * 24_000


def test_online_dataset_trims_long_question_to_position_budget():
    source = Path('/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s')
    long_row = source / 'shards/01662179.json'
    if not long_row.is_file():
        return
    dataset = FlexiSLMOnlineDataset(source, HaruConfig(), tokenizer(), max_positions=512,
                                   validation_ratio=0.0)
    index = next(i for i, path in enumerate(dataset.files) if path == long_row)
    with pytest.raises(ValueError, match='complete response chunk exceeds'):
        dataset[index]


def test_real_flexislm_row_builds_aligned_turn():
    source = Path('/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s/shards/00000775.json')
    if not source.is_file():
        return
    config = HaruConfig()
    with TemporaryDirectory() as root:
        audio = Path(root) / 'audio'
        audio.mkdir()
        row = module.convert_row(source, audio, tokenizer(), config, gap_frames=1,
                                 max_conversation_frames=480)
        user, user_rate = sf.read(audio / '00000775.user.flac', dtype='float32')
        model, model_rate = sf.read(audio / '00000775.model.flac', dtype='float32')
        assert user_rate == model_rate == 24_000
        assert len(user) == len(model) == len(row['frame_token_ids']) * 3200
        assert len(row['frame_user_mask']) == len(row['frame_model_mask']) == len(row['frame_loss_mask'])
        response_start = row['frame_token_ids'].index(config.eop_token_id) + 1
        assert row['frame_token_ids'][response_start - 1] == config.eop_token_id
        assert all(row['frame_user_mask'])
        assert all(row['frame_model_mask'])
        assert all(row['frame_loss_mask'])
        assert np.count_nonzero(model[:response_start * 3200]) == 0
        assert np.count_nonzero(user[response_start * 3200:]) == 0
        assert row['reference_source'] == 'random_crop_included_in_full_target'
        prompt, prompt_rate = sf.read(Path(root) / row['reference_audio'], dtype='float32')
        assert prompt_rate == 24_000
        assert 2 * prompt_rate <= len(prompt) <= 4 * prompt_rate
        # Reference selection is deterministic while the model target remains
        # the full response duration rather than removing the crop.
        second_audio = Path(root) / 'second'
        second_audio.mkdir()
        repeated = module.convert_row(source, second_audio, tokenizer(), config, gap_frames=1,
                                      max_conversation_frames=480)
        assert repeated['reference_start_sample'] == row['reference_start_sample']
        assert repeated['reference_end_sample'] == row['reference_end_sample']
        repeated_prompt, _ = sf.read(second_audio / '00000775.prompt.flac', dtype='float32')
        np.testing.assert_array_equal(prompt, repeated_prompt)
