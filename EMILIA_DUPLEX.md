# EmiliaDuplex / Haru-4B

The converter supports training-aligned QA sessions with supervised assistant replies. It preserves synchronized text, user-audio and model-audio streams, including interruptions, overlap, pauses and silence. Text is a semantic frame stream rather than a word-level acoustic alignment. Delegation and tool-use conversion are not implemented.

## Install and authenticate

```bash
pip install -U huggingface_hub pyarrow soundfile scipy transformers
hf auth login
```

The account must have access to AmphionLive/EmiliaDuplex. Choose your own local directory; do not commit downloaded data or credentials.

```bash
LOCAL_DIR=/home/ysw/Documents/DB/EmiliaDuplex
python preproc/download_emiliaduplex.py --local-dir "$LOCAL_DIR" --split qa --max-shards 1 --dry-run
python preproc/download_emiliaduplex.py --local-dir "$LOCAL_DIR" --split qa --max-shards 1
python preproc/emiliaduplex.py --local-dir "$LOCAL_DIR" --output-dir "$LOCAL_DIR/haru_qa_en_100" --language en --limit 100
```

Use --max-shards 0 only when intentionally downloading all matching shards. Use --revision with a commit hash to reproduce a download. One shard may yield fewer than 100 accepted sessions. Inspect report.json for rejection reasons. The validation export may contain zero-weight or source-clock examples; these are not accepted by this training converter.

## Train with online codec extraction

```bash
export PYTHONPATH="$PWD/haru:$PYTHONPATH"
python -m haru.training.lora_train \
  --model higurashi-ai/Haru-4B \
  --data "$LOCAL_DIR/haru_qa_en_100" \
  --online-emiliaduplex \
  --output runs/emiliaduplex-lora \
  --device cuda
```

The EmiliaDuplex dataset adapter reads its own manifest and synchronized user/model audio files. The common training DataLoader keeps waveforms on CPU and the shared online materializer extracts both latent channels with the model codec on the training device. Do not run `haru.training.prepare`. The existing train_lora.sh is FlexiSLM-specific. Keep train and validation groups disjoint by original/parent session and speaker. The converter does not yet implement a grouped split or voice reference selection.

Text is a parallel semantic frame stream: tokenize with Haru, place EOP one frame before the assistant starts, then contiguous text tokens and PAD. It does not require word-level acoustic alignment. Reject overflow rather than truncate text. The gated download, conversion, GPU online extraction and a one-step LoRA update have been smoke-tested.
