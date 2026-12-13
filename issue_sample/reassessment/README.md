# Reference reassessment

`manifest.json` lists ten source `response.wav` recordings from `/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s/shards`. `prepare.py` extracts the first 3, 10, and 30 seconds of each source. These are ten recordings; the dataset metadata does not verify that they are ten different speakers.

All inference uses `../user_question.wav`, the same style-only system instruction from `../reproduce.sh`, guidance scale 1.5, temperature 0.7, top-k 25, seed 42, and 30 seconds of silent continuation after the user input.

- `run_4b_lora.sh` generates Haru-4B and local step-200 LoRA outputs.
- `run_122b.sh` starts the NVFP4 Haru-122B vLLM server and invokes `run_122b.py` for the same input and references.
- `collect.py` builds `results.csv` from completed output audio and per-frame transcripts.
- `index.py` builds `index.md`, a listening table linking each reference and completed model output.
- `score.py` records transcript ratings in `ratings.csv` and summarizes them in `ratings.md`.

Output stems are `<model>_<source key>_<reference seconds>s`. The completed run has 90 result WAV files, 90 JSONL transcripts, and 30 reference WAV files. [`evaluation.md`](evaluation.md) summarizes the results and limitations. Listen to the WAV files for voice similarity; transcript text cannot establish speaker match.
