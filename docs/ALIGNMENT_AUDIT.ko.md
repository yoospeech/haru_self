# Haru 학습 정합성 감사

검토 기준은 [Haru-4B 기술 블로그](https://blog.higurashi.ai/melte/haru4b/),
[공식 저장소 설명](https://github.com/higurashi-ai/Haru), 현재 체크포인트의 공개
모델 코드다. 블로그는 상세 보고서와 공식 학습 코드를 향후 공개할 예정이라고 명시한다.
따라서 점수는 공개 자료로 확인할 수 있는 범위와 원본 사전학습 전체를 분리한다.

## 최종 점수

| 범위 | 점수 | 의미 |
| --- | ---: | --- |
| 공개 모델 계약 및 미세조정 파이프라인 | **91/100** | 공개된 입출력, 시간축, task, prompt, head 인터페이스를 얼마나 보존하는가 |
| 원본 대규모 사전학습 전체 재현 | **약 52/100** | 비공개 recipe, 데이터 생성, task 비율, 분산 인프라까지 포함한 추정 |

91점은 공식 recipe 재현율이 아니다. 공개된 구조를 변경하지 않고 실제 학습 가능한
wrapper를 구성했다는 점수다.

## 공개 계약 점수표

| 항목 | 배점 | 획득 | 근거와 제한 |
| --- | ---: | ---: | --- |
| 세 동기 스트림과 next-frame shift | 15 | 15 | user/model audio와 model text를 같은 위치에서 합산하고 `t+1`을 예측 |
| 24 kHz, 3200 sample, 7.5 Hz, 64-D latent | 10 | 10 | 원본 codec과 config를 그대로 사용 |
| chunk text, PAD/EOP 시간축 | 10 | 9 | 실제 PAD는 loss에 유지하고 저장 padding만 attention mask로 제외. alignment 생성은 외부 책임 |
| character card와 reference voice | 10 | 10 | 원본 `build_prompt` 재사용 |
| Stage 1 task | 15 | 14 | ASR, speech continuation, text rehearsal을 한 manifest에서 지원. 공식 mixture 비율은 비공개 |
| Stage 2 full-duplex/long-form 형식 | 15 | 14 | 동기화된 두 채널과 configurable 길이 지원. separation과 실제 60분 GPU 검증은 제외 |
| Flow Matching | 10 | 8 | noise→data conditional FM과 다음 latent 조건 구현. 공식 time/guidance 분포는 비공개 |
| one-step MeanFlow 계열 단계 | 10 | 6 | 기존 `h=1` one-step 인터페이스에 endpoint 증류. 공식 Haru MeanFlow 목적함수와 동일하다고 주장하지 않음 |
| 원본 checkpoint/추론 호환성 | 5 | 5 | 증류 export를 원본 `HaruModel.from_pretrained`로 재로딩 검증 |
| 합계 | 100 | **91** | 공개 검증 범위 |

## 반복 1: 데이터와 시간축

분석 결과 prompt 마지막 위치가 첫 모델 프레임을 예측하고, 이후 위치가 이전 user/model/text
프레임을 입력으로 다음 model/text 프레임을 예측하는 것을 확인했다. collator의 저장 padding과
대화 안의 실제 PAD를 분리했다. 0번 위치를 target으로 지정하는 잘못된 sample을 거부하도록 했다.

검증은 서로 다른 길이의 두 샘플을 묶은 batch loss가 개별 unpadded loss의 target 가중 평균과
같은지 확인했다. padding 영역을 큰 값과 다른 token으로 바꿔도 loss가 변하지 않는 것도 확인했다.

## 반복 2: Flow와 one-step head

Flow 단계가 `noise(t=0) → data(t=1)` 방향이며 target이 `data-noise`인 것을 원본 head 주석과
대조했다. FM teacher는 `h=0`, endpoint student는 원본 sampling 계약인 `t=0, h=1`로 호출되는지
mock contract test로 검증했다.

공식 Haru 학습 코드는 공개되지 않았다. 현재 증류는 다단계 FM teacher endpoint를 한 단계로
회귀한다. MeanFlow identity/JVP를 그대로 구현한 것이라고 표시하지 않는다. MeanFlow와 Improved
MeanFlow 원문 역시 평균 속도 학습에 JVP 또는 재매개변수화가 필요함을 설명한다.

- [Mean Flows for One-step Generative Modeling](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6d13e085b79d454da5910e4ca82a3d9d-Abstract-Conference.html)
- [Improved Mean Flows](https://openaccess.thecvf.com/content/CVPR2026/html/Geng_Improved_Mean_Flows_On_the_Challenges_of_Fastforward_Generative_Models_CVPR_2026_paper.html)

## 반복 3: DataLoader와 optimizer step

가변 길이 micro-batch를 동일 비율로 평균하면 짧은 마지막 batch가 과대 반영되는 문제를 찾았다.
accumulation 구간 전체의 text target 수와 audio frame 수를 각각 계산하고, 각 loss의 gradient를
target 수로 가중하도록 수정했다. 현재 step은 accumulation 구간을 하나의 큰 batch로 계산한
프레임 평균과 같은 가중 방식을 사용한다.

checkpoint 저장, optimizer/RNG 재개, validation target 가중 평균, flow→distill 전환을 end-to-end로
검증했다.

## 반복 4: task 및 전체 회귀

블로그의 Stage 1 세 task를 manifest에 추가했다.

- `asr`: user audio + frame text target
- `speech_continuation`: model audio + frame text/audio target
- `text_rehearsal`: 일반 next-token text target
- `duplex`: user/model audio + frame text/audio target

CUDA 초기화 뒤 worker를 fork하면 교착될 수 있어 `num_workers>0`은 spawn context를 사용한다.
sandbox 밖의 실제 multiprocessing 조건에서 worker=1 통합 테스트가 통과했다.

## 반복 5: task 경계와 provenance

ASR sample에 model audio가 섞이거나 speech continuation sample에 user audio가 섞이면 의도와 다른
loss가 조용히 생성될 수 있었다. 전처리기가 task별 필수·금지 필드를 검사하도록 강화했고,
`text_rehearsal`도 audio 및 frame token 필드를 거부한다. provenance에는 task별 sample 수를 기록한다.
세 task의 mask와 잘못 섞인 ASR sample 거부를 실제 codec 전처리로 검증했다.

## 반복 6: 재시작 수치 재현성

같은 seed에서 1 epoch 학습 후 checkpoint로 재시작한 2 epoch 결과와, 처음부터 연속으로 2 epoch를
학습한 결과를 비교했다. `training.safetensors`의 모든 tensor가 `rtol=0, atol=0`에서 일치했다.
optimizer뿐 아니라 CPU/CUDA RNG 상태를 저장·복원하는 계약을 통합 테스트로 고정했다.

## 반복 7: 동결 모듈 불변성

gradient 유무만으로는 optimizer가 동결 모듈을 바꾸지 않는다는 점을 충분히 증명하지 못한다.
실제 optimizer step 전후의 전체 state를 비교했다. Flow 단계의 codec과 LM, distillation 단계의
teacher, LM, 두 audio projector가 모두 bitwise 동일했다.

## 반복 8: 기존 추론 경로

증류 checkpoint를 원본 `HaruModel.from_pretrained`로 읽은 뒤 기존 `DuplexSession`에서 `start()`와
`step()`을 실행했다. 생성된 두 frame의 길이가 3200 samples이고 값이 유한하며 `max_frames` 종료
조건을 지키는 것을 확인했다. 증류 export가 단순 로딩뿐 아니라 실제 streaming 경로와 호환된다.

## 반복 9: 전체 회귀와 재채점

추가 검증은 공개 계약의 기존 미확인 영역을 줄였지만, 공개되지 않은 원본 recipe를 새로 확인한
것은 아니다. 따라서 근거 없이 점수를 올리지 않고 공개 계약 점수는 **91/100**, 원본 대규모
사전학습 전체 재현 추정은 **약 52/100**으로 유지한다.

## 반복 10: 전처리 결정성

같은 model, manifest, seed로 codec 전처리를 두 번 실행하고 생성된 모든 safetensors field를
bitwise 비교했다. token, 두 audio latent, 세 mask가 모두 일치했다. 따라서 입력 파일과 model이
같으면 학습 dataset artifact도 재현된다.

## 반복 11: 손상 데이터 차단

NaN audio latent, vocabulary 범위 밖 token, next-frame target이 하나도 없는 sample을 각각 주입했다.
세 경우 모두 DataLoader가 model에 전달하기 전 `validate` 단계에서 명시적으로 거부되었다.

## 반복 12: gradient accumulation 동등성

길이가 다른 두 text sample을 하나의 padded batch로 계산한 gradient와, 두 micro-batch loss를 실제
target 수로 가중해 누적한 gradient를 비교했다. 모든 trainable parameter gradient가 허용 오차
내에서 일치했다. 이는 accumulation 구현이 sample 수가 아닌 유효 target 수를 기준으로 한다는
점을 forward loss뿐 아니라 backward 결과에서도 확인한 것이다.

## 반복 13: checkpoint 계약 오류 차단

Flow 학습 재개 경로에 distillation stage metadata를 넣었다. model weight나 optimizer state를 읽기
전에 stage/base-model 계약 불일치로 종료되는 것을 CLI 통합 테스트로 검증했다.

## 반복 14: 실제 최적화와 전체 회귀

동일한 noise와 time을 사용하는 고정 Flow objective를 12 optimizer step 학습한 뒤 초기 loss와
비교했다. 최종 loss가 감소해 backward가 단순히 유한한 gradient를 생성하는 수준을 넘어 실제
목적함수를 최적화함을 확인했다. 추가 검증은 공개 구조와의 새로운 불일치를 발견하지 않았으므로
점수는 공개 계약 **91/100**, 원본 대규모 사전학습 전체 **약 52/100**으로 유지한다.

## 반복 15~114: 100개 seed 기반 property 검증

같은 검사를 100번 복제하는 대신 seed마다 데이터 특성이 달라지는 독립적인 property 검증을
추가했다. 각 회차는 다음 조합을 결정적으로 생성한다.

- batch size 1~4
- sample 길이 2~32 frames
- 서로 다른 user/model audio mask
- 서로 다른 next-frame loss mask
- vocabulary 범위 내의 frame token과 64-D audio latent

각 회차에서 개별 sample schema를 먼저 검증한 뒤 canonical `FrameCollator`를 통과시켰다. collate
후 실제 timeline의 token, latent, 세 mask가 bitwise 보존되는지, target 총수가 같은지, 오른쪽
padding의 attention/loss/audio mask가 모두 false인지, latent padding이 0이고 token padding이
설정된 PAD인지 검사했다.

100개 property 검증은 모두 통과했으며 기존 codec 전처리, DataLoader worker, model/logit/loss/step,
checkpoint resume, distillation export 테스트와 함께 실행해도 통과했다. 공개되지 않은 recipe에
대한 새 증거는 아니므로 점수는 공개 계약 **91/100**, 원본 대규모 사전학습 전체 **약 52/100**을
유지한다.

## DDP 및 LoRA 반복 1~100

README의 원본 PyTorch 추론 계약을 유지하면서 학습 wrapper에 DDP와 LoRA를 추가했다. LoRA는
LM 내부의 선택된 Linear만 감싸고 base weight를 고정한다. Flow 단계에서는 LoRA, 두 audio
projector, head가 학습되며 distillation export에서는 LoRA delta를 원본 LM weight에 merge해 기존
state_dict 이름으로 저장한다.

100개 독립 seed에서 input/output 차원, LoRA rank, alpha, batch shape, DDP world size 2~4, rank별
target 수를 바꾸며 다음을 검증했다.

- adapter forward와 merge된 Linear forward의 수치 일치
- base Linear weight 및 gradient 고정
- LoRA A/B gradient 생성
- DDP rank 평균과 전역 target 가중 평균의 일치
- merge 후 원본 `HaruModel` state key와 strict-load 호환

추가로 실제 Gloo 2-process에서 LoRA gradient all-reduce와 optimizer step 후 rank별 parameter의
bitwise 일치를 확인했다. `torch.distributed.run --nproc_per_node=2`로 tiny Haru의 실제
dataset→collate→model→loss→step→checkpoint 경로도 실행했다. DDP checkpoint는 rank별 CPU/CUDA
RNG를 저장하며, 같은 두 rank로 두 번째 epoch를 재시작해 각 RNG stream이 서로 다르게 유지되고
checkpoint가 정상 생성되는 것을 확인했다. 전체 사용법과 유지 원칙은 루트 `Training.md`에 기록했다.

최종 검증 결과:

```text
학습 및 두 종류의 100회 property 테스트: 216 passed
전체 Haru 테스트: 262 passed, 11 skipped
```

전체 테스트는 패키지 루트 `haru/`에서 실행했다. 저장소 상위에서 `pytest haru/tests`를 실행하면
동명의 namespace 디렉터리가 Python package를 가려 asset 경로가 잘못 잡히므로 아래 명령을 쓴다.

```bash
cd /home/ysw/Documents/eee/haru/haru
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m pytest tests -q
```

## 90%를 넘길 수 없는 범위

다음 항목은 구현 노력만으로 정합성을 증명할 수 없다.

- 40M-hour 원본 데이터와 13M-hour separated duplex mixture
- Sidon/FastDialogueSidon의 실제 데이터 정제 결과
- task별 sampling 비율, loss weight, optimizer schedule
- Haru에서 사용한 정확한 MeanFlow/Improved MeanFlow 학습 목적함수와 guidance 구성
- 256 NVIDIA B200, Megatron-LM 분산 설정 및 8일 학습 재현
- 공식 품질 평가 데이터와 기준값

이 정보가 공개되면 두 번째 점수인 원본 사전학습 재현율을 다시 계산해야 한다.
