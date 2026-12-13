# Reference-audio reassessment

## Setup

The fixed input is [`../user_question.wav`](../user_question.wav): a question about whether a cat falling from a plane could survive. Ten source recordings were selected from `/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s/shards`; [`manifest.json`](manifest.json) records each exact `response.wav`. Prefixes of 3, 10, and 30 seconds were used with each of Haru-4B, Haru-122B-A10B-Preview-NVFP4, and the local step-200 LoRA adapter. All runs used the same style-only instruction, guidance scale 1.5, temperature 0.7, top-k 25, seed 42, and 30 seconds of silent continuation after the input.

The source metadata has no speaker ID. The ten recordings are distinct files, but this study does not establish ten distinct voices or that every recording contains only one voice. The 122B model is a quantized preview with a different training history and vLLM backend; the comparison measures these deployed variants rather than model size alone.

## Transcript ratings

Rating 0 means no usable answer: source continuation, unrelated content, silence, or a fragment. Rating 1 means a relevant but brief, contradictory, overconfident, or derailed answer attempt. Rating 2 means a coherent answer that addresses survival and mentions relevant conditions. These are transcript relevance and coherence ratings, not factual-accuracy or voice-similarity scores. Individual ratings and file links are in [`ratings.csv`](ratings.csv); the full transcripts are in [`results.csv`](results.csv).

| Model | Reference length | Rating 0 | Rating 1 | Rating 2 |
|---|---:|---:|---:|---:|
| Haru-4B | 3 s | 10 | 0 | 0 |
| Haru-4B | 10 s | 9 | 1 | 0 |
| Haru-4B | 30 s | 9 | 1 | 0 |
| LoRA | 3 s | 9 | 1 | 0 |
| LoRA | 10 s | 10 | 0 | 0 |
| LoRA | 30 s | 8 | 2 | 0 |
| Haru-122B NVFP4 | 3 s | 4 | 4 | 2 |
| Haru-122B NVFP4 | 10 s | 3 | 4 | 3 |
| Haru-122B NVFP4 | 30 s | 8 | 2 | 0 |

Haru-122B produced five rating-2 answers, all with 3- or 10-second references. Haru-4B and the local LoRA produced none. A longer reference did not consistently improve response relevance for any model in this set.

## Best current answer

The clearest answer in this batch is **Haru-122B, source `00102264.response.wav`, 10-second reference**: [`base122b_00102264_10s.wav`](base122b_00102264_10s.wav). It directly addresses the cat, explains that landing ability may help, and adds that a very high fall could cause injury or death. Its transcript is in [`results.csv`](results.csv). This is the best *response to the question* in the batch; it does not establish that the output matches the reference speaker. The `00102264` source text is a scripted customer-service dialogue, so it is not an ideal clean single-speaker reference for voice evaluation.

## Failure patterns

- **Reference content transfer:** 4B and LoRA repeat the `00013262` team's letter and `00095919` “Discover Healing Hands” topic in some conditions. LoRA repeats `00067634`'s sticker arithmetic. Haru-122B with `00000775` at 3 seconds repeats “Hi, Michael. Thanks for your input”; with `00020746` at 30 seconds it continues the source's “Section One Listen without judgment” script.
- **Silence:** Haru-122B with `00000775` at 10 and 30 seconds has an empty transcript and output RMS around 0.00004.
- **Answer inconsistency:** Haru-122B with `00013262` gives conflicting yes/no answers across lengths. With `00078053` at 10 seconds, it first says survival is likely and then says survival without assistance is highly unlikely.
- **Partial answer followed by drift:** Haru-4B with `00078053` at 30 seconds briefly discusses the cat and height, then switches to an AI-assistant introduction. LoRA with `00020746` at 30 seconds briefly discusses injury, then switches to the source's “Section 1” format.

The comparison supports a narrow conclusion: reference content and reference duration can materially change answer content, including for 122B. It does not establish the failure rate for arbitrary speakers, because there is one generation seed per condition and the ten recordings are not verified as distinct clean speakers. Listening or a dedicated speaker-similarity assessment is still needed to judge voice matching.
