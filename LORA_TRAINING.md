# Haru LoRA-only training — corrected chunk / iMF recipe

This document supersedes the earlier uniform-alignment/direct-endpoint experiments.
Sources: [Haru blog](https://blog.higurashi.ai/melte/haru4b/),
[official repository](https://github.com/higurashi-ai/Haru),
[iMF Algorithm 1 / Eq. 12](https://arxiv.org/html/2512.02012v1#S4.SS1), and
[official iMF code](https://github.com/Lyy-iiis/imeanflow/blob/main/imf.py).

The local implementation uses Improved MeanFlow's boundary-v variant, without an
auxiliary v-head or flexible CFG. Haru's exact distillation/segmentation recipe is
not disclosed. Direct joint LoRA adaptation here is not a reproduction of that recipe.
The cited text-rehearsal paper is about language retention, not a MeanFlow loss;
this path does not implement a rehearsal dataset mixture.

Each complete response is one coarse chunk: EOP before the response, consecutive
text tokens at its beginning, then PAD while audio continues. There is no uniform
spacing or word-level forced alignment. Oversized responses are rejected instead
of truncating against guessed text boundaries. This fallback is not sentence-level
chunk annotation. Existing offline manifests are not regenerated automatically.
Both audio streams and silence/PAD targets remain enabled over the timeline.

Reference remains a deterministic crop of the response (same speaker, overlapping
content). The blog does not specify whether its reference overlaps the target.
This should be accounted for when evaluating generalization, not declared a proven
cause of training failure.

This path leaves the existing Haru training and inference code unchanged. It freezes the codec, both
audio projectors, and every original pretrained parameter. By default, LoRA matrices attached to the LM
and MeanFlow audio head are optimized. Set `AUDIO_HEAD_LORA=0` to keep the head fully frozen.

## Separate audio-head adapter settings

The head now defaults to `ffn.gate_proj,ffn.up_proj,ffn.down_proj` and a learning rate
of `2e-6`. Time/interval/guidance embeddings and the final output layer stay frozen.
`HEAD_LORA_RANK` and `HEAD_LORA_ALPHA` default to the LM values but can be set independently.
These are experimental starting settings, not a guarantee of speaker similarity.

```bash
OUTPUT=runs/lora_chunk_imf_joint_r16a8 STAGE=imf \
AUDIO_HEAD_LORA=1 \
LORA_RANK=16 LORA_ALPHA=8 \
HEAD_LORA_RANK=16 HEAD_LORA_ALPHA=8 \
LEARNING_RATE=5e-5 HEAD_LEARNING_RATE=2e-6 \
PYTHON_BIN=/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python \
bash train_lora.sh
```

The startup log lists optimizer groups and matched head modules. TensorBoard records
`train/lm_lr` and `train/head_lr` for enabled groups.

Inference reads separate head rank/alpha from the checkpoint; older checkpoints fall
back to their shared rank/alpha. Resume requires matching adapter structure, so an
LM-only checkpoint cannot be resumed with newly enabled head adapters. Resuming an
older run with uniform alignment into the new online recipe is rejected. Old iMF
objectives also cannot resume into the new objective. Old files are preserved.
Legacy optimizer moments are migrated to separate groups. On resume, the requested `LEARNING_RATE`
and `HEAD_LEARNING_RATE` take effect; set both explicitly to preserve old rates.

Online FlexiSLM training excludes a sample when either its question or response audio is
200 seconds or longer, in both training and validation splits. Duration is checked from audio
headers before decoding or truncation. The FlexiSLM preprocessing script uses the same rule
and records excluded samples in its rejection report. Source audio files are preserved.

The default is a SINGLE `imf` stage initialized directly from pretrained Haru.
LM and head LoRA train jointly; base weights, codec and projectors remain frozen.
No FM prerequisite or LM-only warm-up is required. Text CE and iMF audio gradients
both reach LM adapters; audio gradients also train head adapters. Loss weights are
text=0.1/audio=0.9 in the shell, 0.5/0.5 in the Python CLI (local choices, not official).
Dropout is disabled in iMF mode for a deterministic boundary/JVP function; eval mode
does not disable gradients. In paper time (data=0, noise=1), the objective is:

```text
z = (1-t)*data + t*noise
v = u(z,t,t)
du_dt = JVP(u, (z,t,r), (v,1,0))
V = u(z,t,r) + (t-r)*stopgrad(du_dt)
error = V - (noise-data)
```

Haru's reverse clock is mapped by `u_paper=-head.velocity(z,cond,1-t,t-r,guidance)`.
Time pairs use logit-normal mean=-0.4/std=1; 50% are FM boundary anchors. Per-frame
error is summed over latent dimensions and divided by detached `(error_sum+0.01)^1`.
Logged audio loss is raw dimension-mean MSE, not the adaptive gradient loss.
The direct full-interval branch and its sampling options/metrics have been removed.
Guidance remains fixed at 1: use `GUIDANCE_SCALE=1.0` for adapted-head inference.
Flexible guidance and Haru's exact distillation procedure are not claimed here.

```bash
cd /home/ysw/Documents/eee/haru
LORA_RANK=16 LORA_ALPHA=32 TEXT_WEIGHT=0.5 AUDIO_WEIGHT=0.5 EXPORT_MERGED=1 bash train_lora.sh
```

Each checkpoint contains:

- `lora.safetensors` and `adapter_config.json`: the small adapter-only artifact.
- `optimizer.pt` and `training.json`: resumable training state.
- `model.safetensors`, `config.json`, and `tokenizer.json`: written for the final epoch when
  `--export-merged` is enabled. This directory loads directly with `HaruModel.from_pretrained()`.

Start direct joint adaptation (no RESUME or FLOW_CHECKPOINT needed):

```bash
STAGE=imf OUTPUT=runs/lora_chunk_imf_joint_r16a8 \
LORA_RANK=16 LORA_ALPHA=8 LEARNING_RATE=5e-5 HEAD_LEARNING_RATE=2e-6 \
PYTHON_BIN=/home/ysw/Documents/anaconda3/envs/flm_audio/bin/python bash train_lora.sh
```

One-step inference stays available. This does not guarantee speech-quality retention;
compare generated audio against the base model. `flow` remains an optional experiment,
not the recommended adaptation route or a required stage.
The old endpoint-MSE `distill` option is removed from this LoRA CLI. The separate
generic `haru.training.train` legacy path is not this recipe. Resume uses the same
stage and alignment/objective version. Training remains under user control.

The merged final checkpoint uses the normal inference API:

```python
from haru import HaruModel
model = HaruModel.from_pretrained('runs/lora/epoch-0003')
```

To keep the base model and adapter separate:

```python
from haru import HaruModel
from haru.training.lora_train import load_adapter

model = HaruModel.from_pretrained('higurashi-ai/Haru-4B')
model = load_adapter(model, 'runs/lora/epoch-0003', device=model.device)
```

For multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash train_lora.sh
```

Resume with the same base model, LoRA settings, and audio weight:

```bash
RESUME=runs/lora/epoch-0001 EPOCHS=3 bash train_lora.sh
```
