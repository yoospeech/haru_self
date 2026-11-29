# Haru Training, Fine-tuning, and LoRA Tuning

This guide extends the inference-first workflow in [README.md](README.md) without changing the original
`HaruModel`, codec, prompt, or streaming session code. Training-specific behavior lives under
`haru/haru/training/`; a distilled export is loaded through the same `HaruModel.from_pretrained()` API used
by the README.

## What must stay compatible

Haru advances three synchronized streams every 133 ms: model text, model audio, and user audio. Audio is
24 kHz with 3200 samples and one 64-D codec latent per frame. Position `t` predicts model text and model
audio at `t+1`. Fine-tuning data must preserve this timing, including PAD frames, EOP, silence, overlap,
the character card, and the reference voice prompt.

The codec remains frozen in every mode. The original inference files and model classes remain unchanged.
Flow checkpoints are training artifacts; endpoint-distilled checkpoints contain the original
`config.json`, `model.safetensors`, and `tokenizer.json` layout.

## Prepare aligned data

See [docs/TRAINING.ko.md](docs/TRAINING.ko.md) for the complete manifest schema. A duplex row contains
separate synchronized user and model channels and one text token per codec frame:

```json
{"task":"duplex","user_audio":"user.wav","model_audio":"model.wav","frame_token_ids":[248076,248071,1234]}
```

```bash
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m haru.training.prepare \
  --model higurashi-ai/Haru-4B \
  --manifest data/train.jsonl --output data/train_latents --device cuda
```

Split by conversation and speaker before preprocessing. Do not trim the two synchronized channels
independently. The preprocessor also supports `asr`, `speech_continuation`, and `text_rehearsal` rows.

### FlexiSLM-Data-4M-s2s

The extracted validation set at `/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s` contains sequential
question/response turns. Convert it into synchronized Haru user/model timelines before codec encoding:

```bash
cd /home/ysw/Documents/eee/haru
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python \
  preproc/FlexiSLM-Data-4M-s2s.py \
  --source /home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s \
  --output data/flexislm_validation \
  --model higurashi-ai/Haru-4B

/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m haru.training.prepare \
  --model higurashi-ai/Haru-4B \
  --manifest data/flexislm_validation/validation.jsonl \
  --output data/flexislm_validation_latents --device cuda
```

The converter places question audio only on the user stream and response audio only on the model stream.
It inserts one silent transition frame with EOP and supervises the complete duplex timeline.
Response text tokens are contiguous, followed by PAD. Each complete response is treated as one
coarse chunk because the source has no chunk timestamps. Treat this as a
documented alignment heuristic; use corresponding chunk timestamps when available. Word-level
forced alignment is not required by this layout. Samples over
480 conversation frames or with more text tokens than response frames are recorded as rejections in
`report.json`. Use `--limit 10` for a small pipeline check and `--strict` to stop on the first rejection.

By default, responses of at least two seconds also produce a deterministic 2–4 second random
`*.prompt.flac`. The crop is selected from the response using `sample_id + --seed` and is passed as
`reference_audio`. The full response, including the cropped samples, remains the model target by design;
this intentional overlap is recorded in `report.json`. Reference frames use PAD on the text stream and
never receive loss. Control this policy with `--reference-probability`, `--reference-min-seconds`,
`--reference-max-seconds`, and `--seed`.

## Training modes

### Audio projector and head fine-tuning

This is the default and lowest-memory mode. It freezes the codec and language backbone, then trains both
audio projectors and the audio head.

```bash
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents \
  --validation-data data/valid_latents --output runs/flow \
  --stage flow --epochs 3 --batch-size 2 --accumulation 8 --lr 1e-5
```

### Full backbone fine-tuning

Add `--train-backbone --gradient-checkpointing`. This updates the Qwen backbone, both audio projectors,
and the head. Optimizer states and trainable weights are FP32, so memory use is much higher than the
README's inference requirement.

```bash
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents --output runs/full-flow \
  --stage flow --train-backbone --gradient-checkpointing \
  --epochs 3 --batch-size 1 --accumulation 16 --lr 1e-5
```

### LoRA tuning

LoRA wraps matching `nn.Linear` layers only inside the language backbone. Original LM weights remain
frozen; LoRA parameters, both audio projectors, and the head train together. `--train-backbone` and
`--lora-rank` are mutually exclusive.

```bash
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents \
  --validation-data data/valid_latents --output runs/lora-flow \
  --stage flow --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --epochs 3 --batch-size 2 --accumulation 8 --lr 1e-4
```

The default targets cover Qwen attention, linear-attention, and MLP projections. Override them with a
comma-separated suffix list through `--lora-targets`. Resume and flow-to-distillation commands must use
the same rank, alpha, dropout, and target list recorded in the checkpoint.

## DDP with torchrun

`torchrun` activates DDP automatically through `WORLD_SIZE` and `LOCAL_RANK`. Each rank uses a
`DistributedSampler`. Text and audio target counts are reduced globally, so ranks with different valid
frame counts still produce a true global target mean. Gradient accumulation uses `no_sync()` until the
last micro-batch. Rank 0 writes checkpoints and metrics.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/torchrun \
  --standalone --nproc_per_node=4 -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents \
  --validation-data data/valid_latents --output runs/lora-ddp \
  --stage flow --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --epochs 3 --batch-size 2 --accumulation 8 --num-workers 4 --lr 1e-4
```

`batch-size` is per rank. The usual effective batch is
`batch-size × accumulation × world-size`. Use the same world size when exact resume reproducibility is
required. NCCL is selected for CUDA and Gloo for CPU.

## Distill and export for the README inference path

The flow head must be distilled to the original one-step interface. For a LoRA flow checkpoint, repeat
the exact LoRA options; adapters are frozen during distillation and merged into ordinary LM weights in
the exported `model.safetensors`.

```bash
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/torchrun \
  --standalone --nproc_per_node=4 -m haru.training.train \
  --model higurashi-ai/Haru-4B --data data/train_latents \
  --flow-checkpoint runs/lora-ddp/epoch-0003 --output runs/lora-distill \
  --stage distill --teacher-steps 16 \
  --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 \
  --epochs 2 --batch-size 2 --accumulation 8
```

Load the result with the same PyTorch API shown in the README:

```python
from haru import DuplexConfig, DuplexSession, HaruModel

model = HaruModel.from_pretrained("runs/lora-distill/epoch-0002")
session = DuplexSession(model, config=DuplexConfig(guidance_scale=1.0))
```

The current endpoint distillation is trained for guidance 1. Set `guidance_scale=1.0` explicitly in the
Python session, offline command, or server UI.

## How to maintain this work

- Keep changes in `haru/haru/training/`; preserve public inference model signatures and state names.
- Treat `training.safetensors`, `optimizer.pt`, `teacher.safetensors`, and `training.json` as resumable
  training state. Deploy the distilled `model.safetensors`, `config.json`, and `tokenizer.json` together.
- Preserve manifest, base-model revision, task mixture, LoRA options, world size, seed, and alignment
  tooling with every experiment.
- Run the training tests from the PyTorch package root after data, model, checkpoint, LoRA, or DDP changes:

```bash
cd /home/ysw/Documents/eee/haru/haru
/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python -m pytest \
  tests/test_training.py tests/test_training_audit_100.py \
  tests/test_training_ddp_lora_audit_100.py -q
```

- Verify a final export with `HaruModel.from_pretrained`, `DuplexSession.start()`, and `step()` before
  using the README's server, offline inference, vLLM, or MLX paths. PyTorch loading and streaming are
  covered by the current tests; validate vLLM and MLX separately before deployment.

The public-contract audit and its limits are recorded in
[docs/ALIGNMENT_AUDIT.ko.md](docs/ALIGNMENT_AUDIT.ko.md). The original large-scale pretraining recipe,
task mixture, and exact MeanFlow objective remain unpublished, so this is a compatible fine-tuning
pipeline rather than a claim of full pretraining reproduction.
