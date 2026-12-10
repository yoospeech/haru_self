# EmiliaDuplex / Haru-4B

Existing model and training code is unchanged. Initial converter supports training-aligned QA sessions with complete supervised assistant replies. It preserves both synchronized audio channels, including overlap, pauses and silence. Interrupted replies are deliberately rejected until the audible transcript prefix can be aligned reliably. Delegation and tool-use conversion are not implemented.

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

## Encode with the existing training pipeline

```bash
export PYTHONPATH="$PWD/haru:$PYTHONPATH"
python -m haru.training.prepare --model higurashi-ai/Haru-4B --manifest "$LOCAL_DIR/haru_qa_en_100/manifest.jsonl" --output "$LOCAL_DIR/haru_qa_en_100_latents" --device cuda
```

Use the existing haru.training.lora_train CLI with --data pointing to the latent directory, without --online-flexislm. The existing train_lora.sh is FlexiSLM-specific. Keep train and validation groups disjoint by original/parent session and speaker. The converter does not yet implement a grouped split or voice reference selection.

Text alignment is a coarse response-chunk heuristic: tokenize with Haru, place EOP one frame before the assistant starts, then contiguous text tokens and PAD. Reject overflow rather than truncate text. This is not official Haru alignment. No GPU training or gated dataset integration test has been performed.
