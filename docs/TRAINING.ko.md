# Haru 모델 분석 및 학습 가이드

네 차례의 분석·검증 결과와 정합성 점수는 [ALIGNMENT_AUDIT.ko.md](ALIGNMENT_AUDIT.ko.md)에 정리했다.

## 범위와 원본 보존

기존 모델, 추론, config, 패키지 설정 파일을 수정하지 않았다. 새 `haru/haru/training/`의 wrapper가 원본 `HaruModel`을 감싸며 학습 시에만 gradient를 활성화한다. 이 구현은 공개 체크포인트를 대상으로 하는 **단일 장치 미세조정 파이프라인**이다. 원저자의 전체 사전학습 레시피나 공식 MeanFlow 학습 코드의 재현이 아니다.

참조:

- [Haru-4B 기술 블로그](https://blog.higurashi.ai/melte/haru4b/): 전체 설계 및 사전학습 단계. 글에는 상세 보고서와 학습 코드 공개가 향후 계획으로 기재되어 있다.
- [공식 저장소](https://github.com/higurashi-ai/Haru), [체크포인트](https://huggingface.co/higurashi-ai/Haru-4B).
- 아래 구현 분석은 이 프로젝트의 `haru/haru/models/`, `config.py`, `prompt.py`, `session.py`를 직접 확인한 결과다.

## 현재 모델의 구조와 학습상 의미

| 구현 | 동작 | 학습에서의 처리 |
| --- | --- | --- |
| `models/haru.py:HaruModel` | Qwen3.5 text backbone, 두 AudioProjector, MeanFlowHead, codec | 모델 구조와 state_dict 이름 보존 |
| `HaruModel.embed` | 텍스트 embedding + 모델 음성 projection + 사용자 음성 projection | 같은 시각의 세 스트림을 더함. 오디오 없는 prompt 위치는 stream mask 적용 |
| `scale_latents` | `(raw + latent_bias) * latent_scale` | 데이터는 raw latent로 저장. 입력과 음성 target에서 각각 한 번만 정규화 |
| `HaruModel.logits` | 입력 embedding과 공유하는 출력 가중치 | 다음 프레임 텍스트 CE |
| `VibeVoiceCodec` | 24 kHz, 3200 samples/frame, 기본 latent 차원 64 | 코덱 고정, 사전 인코딩. 약 7.5 frame/s |
| `MeanFlowHead.velocity` | noise, LM condition, 시간, interval, guidance를 받는 MLP | no_grad인 `sample` 대신 gradient가 가능한 `velocity` 사용 |
| `HaruModel.forward` | KV cache를 사용하는 추론 경로 | wrapper는 `model.lm(..., use_cache=False)` 호출 |
| `load_model` | eval + 전체 requires_grad=False | wrapper가 학습 대상만 명시적으로 활성화 |
| `prompt.build_prompt` | system text, reference audio, PAD/EOP 배치 | 그대로 재사용하고 prompt의 loss 제외 |

`session.step` 기준 입력 `(text[t], model_audio[t], user_audio[t])`의 hidden state는 `text[t+1], model_audio[t+1]`을 예측한다. 따라서 학습도 입력 `[:-1]`, target `[1:]`이다. prompt의 마지막 hidden은 첫 대화 프레임을 예측한다. 사용자 미래 프레임을 현재 target에 넣지 않는다.

PAD는 실제 시간축의 텍스트 무출력 상태이고, EOP는 발화 시작과 관련된 학습 대상이다. PAD를 일반 배치 padding처럼 전부 loss에서 제외하면 침묵/발화 타이밍 학습을 잃는다. collator는 가변 길이 샘플을 오른쪽 padding하되 별도 `attention_mask`로 저장용 padding만 제외한다. 실제 시간축의 PAD는 attention과 loss 대상에 그대로 남는다.

## 선택한 학습 방식과 한계

1. **Flow Matching (`flow`)**: `z_t=(1-t)noise+t*target`, velocity target은 `target-noise`다. `h=0`, guidance=1에서 MSE를 적용하고 텍스트 CE를 합산한다. 기본 학습 대상은 두 projector와 head다. backbone은 `--train-backbone`으로만 활성화하며 codec은 항상 고정한다.
2. **Endpoint distillation (`distill`)**: flow 체크포인트의 head 복사본을 고정 teacher로 삼는다. teacher의 여러 Euler step 결과를 student의 `noise + velocity(noise, t=0, h=1)`이 모방한다. conditioning이 움직이지 않도록 LM과 projector를 고정하고 head만 학습한다.

두 번째 단계는 단순 endpoint 증류이며, MeanFlow 논문의 JVP 기반 목적함수나 공식 guidance distillation을 구현했다고 주장하지 않는다. 새로 학습한 guidance는 1만 지원하므로 최종 config도 guidance=1, steps=1로 저장한다. 추론에서 guidance나 step 수를 별도로 바꾸면 학습 범위를 벗어난다.

Flow-only head를 원래 `head.sample`로 호출하면 h 조건이 맞지 않는다. 따라서 flow 체크포인트는 `training.safetensors`만 저장하여 기존 추론용 모델로 오인하지 않도록 했다. flow head 자체 평가에는 `HaruTrainingWrapper.sample_flow`를 쓸 수 있다. 증류 후에는 원래 loader가 읽는 `config.json`, `model.safetensors`, `tokenizer.json`을 내보낸다. 기존 추론 파일 변경은 필요 없다.

지원하지 않는 범위: 자동 ASR/forced alignment, 혼합 음원 화자 분리, 공식 text-chunk alignment 재현, QLoRA, FSDP/Megatron, 60분 길이 대화 학습, 원본 규모의 사전학습. DDP와 LoRA 사용법은 루트 [Training.md](../Training.md)에 정리했다. 학습 품질과 실제 4B 모델의 GPU 메모리/속도는 별도 검증해야 한다.

## 설치

저장소 루트에서:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e './haru[dev]'
```

이 기능만을 위한 추가 dependency는 없다. `python -m` 방식으로 실행하므로 pyproject에 entry point를 추가하지 않았다.

## 데이터 준비

서로 같은 시간축의 **사용자 mono 음원 / 모델 화자 mono 음원**이 필요하다. 두 파일은 같은 시작 시점과 같은 길이를 가져야 한다. 독립적으로 silence trimming을 하면 안 된다. 겹침과 침묵도 보존해야 한다. 같은 혼합 mono 음원을 두 채널로 복제하는 방식은 적합하지 않다.

JSONL은 한 줄에 한 학습 구간이다. 경로는 manifest 파일 위치를 기준으로 해석한다. `task`를 생략하면 `duplex`다.

```json
{"task":"duplex","user_audio":"audio/user_000.wav","model_audio":"audio/model_000.wav","reference_audio":"audio/voice.wav","system_prompt":"캐릭터 카드 텍스트","frame_token_ids":[248076,248071,1234]}
```

블로그에 공개된 Stage 1/2 task를 한 manifest에서 섞을 수 있다.

```jsonl
{"task":"asr","user_audio":"audio/speech.wav","frame_token_ids":[248076,248071,1234]}
{"task":"speech_continuation","model_audio":"audio/speech.wav","frame_token_ids":[248076,248071,1234]}
{"task":"text_rehearsal","text":"일반 텍스트 학습 문장..."}
{"task":"duplex","user_audio":"audio/user.wav","model_audio":"audio/model.wav","frame_token_ids":[248076,248071,1234]}
```

`asr`은 user audio와 text loss, `speech_continuation`은 model audio와 text/audio loss, `text_rehearsal`은 일반 next-token text loss를 만든다. 정확한 task 혼합 비율은 공개되지 않았으므로 manifest의 행 비율과 sampler가 곧 학습 비율이다. 증류 단계에서 model audio가 없는 행은 안전한 zero audio loss가 되지만 학습 신호가 없으므로, 증류용 manifest는 `speech_continuation`과 `duplex` 위주로 별도 구성하는 편이 낫다.

위 토큰 배열은 **형식 예시**이며 세 프레임 음원에만 길이가 맞는다. 실제 데이터에서는 사용 중인 tokenizer와 config를 확인해야 한다. 배열 길이는 `ceil(resampled_samples / frame_samples)`이고 각 원소는 그 프레임의 모델 텍스트 token ID다. 전체 전사 텍스트를 단순 토큰화한 배열로 대체할 수 없다. 모델 발화의 청크 텍스트, PAD, EOP를 시간축에 맞춰 먼저 정렬해야 한다. 토큰을 수용할 프레임이 부족한 청크를 조용히 잘라내지 말고 정렬을 수정해야 한다. 이 도구는 불명확한 alignment를 임의로 만들어내지 않는다.

`reference_audio`와 `system_prompt`는 생략할 수 있다. reference는 같은 모델 화자의 별도 깨끗한 클립을 권장한다. 테스트/검증 화자가 학습 split에 섞이지 않도록 **전처리 전에** 대화·화자 단위로 split한다. 긴 대화는 정렬된 음원·텍스트를 동일한 경계로 구간화하고 각 구간에 필요한 prompt를 붙인다.

```bash
python -m haru.training.prepare \
  --model higurashi-ai/Haru-4B \
  --manifest data/train.jsonl --output data/train_latents --device cuda

python -m haru.training.prepare \
  --model higurashi-ai/Haru-4B \
  --manifest data/valid.jsonl --output data/valid_latents --device cuda
```

출력 폴더는 새 경로여야 한다. 샘플별 safetensors의 필드는 다음과 같다.

| 필드 | 타입 / 크기 | 의미 |
| --- | --- | --- |
| `tokens` | int64 `[T]` | prompt 포함 텍스트 시간축 |
| `model_latents`, `user_latents` | float `[T, D]` | 정규화 전 codec latent |
| `model_mask`, `user_mask` | bool `[T]` | 해당 위치에 음성 스트림이 존재하는지 |
| `loss_mask` | bool `[T]` | 해당 위치를 예측 target으로 사용하는지 |

침묵도 인코딩된 음성이므로 대화 중 stream mask는 true다. 0 latent를 침묵으로 간주하지 않는다. 대화는 deterministic codec mean을 저장하며 기존 prompt 함수의 reference 인코딩은 원본대로 latent sampling을 사용한다. 이는 원저자의 학습 augmentation과 동일하다고 보장하지 않는다. 전처리는 현재 전체 모델을 FP32로 로드하므로 메모리가 충분하지 않으면 `--device cpu`로 실행할 수 있다.

## 학습 실행

FlexiSLM 추출본은 중간 FLAC/latent 전처리 없이 원본 WAV에서 온라인으로 학습할 수 있다.
DDP에서는 `DistributedSampler`가 각 rank의 샘플을 나누고, 각 학습 프로세스가 자기
`cuda:LOCAL_RANK`의 codec으로 latent를 추출한다. DataLoader worker는 JSON/WAV 로딩만
담당하므로 `--num-workers`를 사용할 수 있다. 같은 source에서 source key와 seed 기반으로
train/validation을 고정 분할한다.

```bash
torchrun --standalone --nproc_per_node=2 -m haru.training.train \
  --model higurashi-ai/Haru-4B \
  --data /home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s \
  --online-flexislm --validation-ratio 0.02 \
  --output runs/flow --stage flow --epochs 3 \
  --max-positions 512 --batch-size 1 --accumulation 8 --num-workers 4 --lr 1e-5
```

단일 GPU에서는 같은 옵션을 `python -m haru.training.train`으로 실행한다. 온라인 모드는
매 epoch마다 codec extraction을 다시 수행하는 대신 새로 추가된 원본 샘플을 별도
전처리 없이 다음 실행에서 바로 발견한다.

```bash
# 1. Audio projector + head 미세조정
python -m haru.training.train \
  --model higurashi-ai/Haru-4B \
  --data data/train_latents --validation-data data/valid_latents \
  --output runs/flow --stage flow --epochs 3 \
  --max-positions 512 --batch-size 2 --accumulation 8 --num-workers 4 --lr 1e-5

# 2. Flow teacher -> 기존 1-step 추론 형식으로 증류
python -m haru.training.train \
  --model higurashi-ai/Haru-4B \
  --data data/train_latents --validation-data data/valid_latents \
  --flow-checkpoint runs/flow/epoch-0003 \
  --output runs/distill --stage distill --epochs 2 \
  --teacher-steps 16 --max-positions 512 \
  --batch-size 2 --accumulation 8 --num-workers 4 --lr 1e-5

# 3. 원래 추론 프로그램에서 사용
python -m haru.run_inference user.wav reply.wav \
  --model runs/distill/epoch-0002 --reference voice.wav --guidance-scale 1.0
# 또는 Python:
```

```python
from haru import HaruModel, DuplexConfig, DuplexSession
model = HaruModel.from_pretrained('runs/distill/epoch-0002')
session = DuplexSession(model, config=DuplexConfig(guidance_scale=1.0))
```

**주의:** 기존 `DuplexConfig`와 CLI의 guidance 기본값은 1.5이며 head config보다 우선한다. 위처럼 `guidance_scale=1.0` / `--guidance-scale 1.0`을 명시해야 한다. 서버 UI에서도 guidance를 1로 설정해야 한다.

512 positions는 prompt를 포함한다. 순수 음성 512 frame은 약 68초이므로 prompt가 있으면 대화 길이는 더 짧아야 한다. 긴 샘플은 자동으로 자르지 않고 오류를 낸다.

backbone까지 업데이트하려면 flow 명령에 `--train-backbone --gradient-checkpointing`을 추가한다. trainable weight와 Adam state는 FP32이고, 지원 CUDA 장치에서만 BF16 autocast를 사용한다. 기본 모드도 frozen backbone의 입력 gradient를 계산하기 때문에 inference 메모리 요구량과 다르다. 12 GB 추론 가능이라는 README 설명을 학습 메모리 요구량으로 해석하면 안 된다.

`FrameDataset`은 safetensors 샘플을 읽고, `FrameCollator`가 가변 길이를 padding하며, PyTorch `DataLoader`가 shuffle·worker·batch 구성을 담당한다. 배치는 wrapper에서 원본 `HaruModel`의 embedding과 LM을 거쳐 text logits와 audio velocity로 변환된다. text CE와 audio MSE를 합산해 backward하고, `--accumulation`개의 DataLoader batch마다 optimizer step을 수행한다. 따라서 실제 optimizer batch 크기는 보통 `batch-size × accumulation`이다.

학습 도중 매 accumulation group의 text/audio loss와 매 epoch의 검증 loss를 출력한다. 매 epoch마다 모델·optimizer·RNG 상태를 저장한다. 기존 경로를 덮어쓰지 않는다. `--epochs`는 추가 epoch 수가 아닌 전체 목표 epoch 수다.

```bash
python -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents \
  --validation-data data/valid_latents \
  --stage flow --resume runs/flow/epoch-0003 \
  --output runs/flow --epochs 5 --batch-size 2 --accumulation 8 --num-workers 4 --lr 1e-5
```

재개 시 같은 데이터, batch 관련 옵션, 학습 대상, teacher step 수를 유지해야 한다. 저장된 optimizer 상태가 복구되므로 CLI의 lr보다 checkpoint의 lr이 우선한다. epoch 중간 재개는 지원하지 않는다. 모델 snapshot과 manifest를 고정한 로컬 경로로 관리하면 재현성이 좋아진다.

## 검증

```bash
PYTHONPATH=haru python -m unittest discover -s haru/tests -p test_training.py -v
```

작은 실제 Haru/Qwen 모델로 gradient 전달, codec/backbone 고정, target shift, 미래 user frame 제외, prompt mask, text-only loss, teacher 고정, 원본 checkpoint loader 호환성을 검증한다. 실제 음질·화자 유지·한국어 내용·끼어들기/맞장구 품질은 별도 holdout 음원 및 기존 DuplexSession 청취 평가가 필요하다. 작은 모델의 수치 테스트 통과가 4B 미세조정의 품질을 보장하지는 않는다.
