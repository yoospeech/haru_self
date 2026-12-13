# Reference audio semantics can override the current user audio

## Research status: comparative reassessment completed

The initial reproduction was expanded into a 10-recording × 3-duration × 3-model comparison. The observed behavior varies substantially by model, recording, and reference length. The evidence supports reference-content influence as a real risk, but does not prove that every reference or every model fails in the same way.

The expanded comparison uses ten `response.wav` recordings from `/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s/shards`. Each recording yields 3, 10, and 30 second prefix clips; the selection and exact paths are in [`issue_sample/reassessment/manifest.json`](issue_sample/reassessment/manifest.json). The same `user_question.wav` and system prompt are used for Haru-4B, Haru-122B-A10B-Preview-NVFP4, and the local step-200 LoRA adapter. Settings are guidance scale 1.5, temperature 0.7, top-k 25, seed 42, and 30 seconds of response after the input. The source metadata does not establish unique speaker IDs, so ten different recordings do not prove ten distinct speakers. That distinction must be checked before drawing a speaker-generalization conclusion.

The 122B checkpoint is the quantized preview model and runs through vLLM; the 4B base and local LoRA run through the PyTorch offline interface. A model comparison here is a comparison of those deployed variants, not an isolation of model size alone.

All 90 outputs were generated. Haru-4B and the local LoRA produced no coherent, qualified answer to the cat question in this set. Haru-122B produced five such answers, all with 3- or 10-second references, but also produced reference continuations, silence, contradictory answers, and off-topic replies. The clearest answer is Haru-122B with the 10-second `00102264.response.wav` reference. See [`issue_sample/reassessment/evaluation.md`](issue_sample/reassessment/evaluation.md), [`ratings.csv`](issue_sample/reassessment/ratings.csv), and [`results.csv`](issue_sample/reassessment/results.csv) for condition-level evidence.

## Exact problem definition

The required behavior is:

```text
arbitrary reference speech -> speaker identity and speaking style only
current user audio          -> response semantics
```

The behavior observed in the original reproduction is:

```text
reference speech -> speaker + style + language + discourse format + semantics
current user audio -> can be semantically overridden by the reference
```

This is not a LoRA-specific failure. It was reproduced with the official `higurashi-ai/Haru-4B` base model and no adapter. A three-second unrelated reference caused the model to answer in the reference's startup/marketing context instead of answering the current question about a cat. An explicit instruction to ignore the reference's words, topic, meaning, and factual content did not correct the behavior.

The codec-latent reference is inserted as prior model-stream context rather than reduced to an isolated speaker representation. This provides a plausible route for content influence, but the original single reference and prompt do not establish its frequency across recordings, durations, or model variants. The controlled comparison below is intended to measure those effects.

### Comparative reassessment

The same user question and decoding settings were used with 3-, 10-, and 30-second prefixes of each source recording. The model interface differs for 122B as noted above. Exact source paths and clips are recorded in the manifest.

The transcript evaluation records:

- whether it answers the current user question correctly and directly;
- whether it adopts topic, wording, or discourse structure from the reference;
- whether the output is silence or incomplete.

Voice matching and run-to-run variance were not measured. The ten recordings do not have verified distinct speaker identities. Consequently this experiment rates answer content and documents the outputs, but does not establish a speaker-conditioning success rate or a general failure probability.

## Summary

In the original Haru-4B base-model inference test, the model did not follow an instruction to use `reference_audio` only for the speaker's voice and speaking style. An unrelated three-second reference strongly influenced the semantic content of the response and overrode the current user question.

The expanded comparison confirms that some references act as audio in-context prompting: outputs can copy the source's words, topic, or format. This occurs in all three deployed model variants, even though 122B answers the user question more often in this set.

## Expected behavior

I expected an arbitrary clean sample from the target speaker to affect the generated voice and speaking style, while the response content would be determined primarily by the current user audio.

## Reproduction

- Model: `higurashi-ai/Haru-4B` (base model, no adapter)
- Guidance scale: `1.5`
- User audio: an English question asking whether a cat falling from a plane could survive
- Reference audio: an unrelated three-second English clip with business/marketing context
- Samples and transcript: [`issue_sample/`](issue_sample/)

The system prompt explicitly asked the model to ignore the reference semantics:

```text
Treat the reference audio only as a demonstration of the speaker's voice and speaking style. Ignore its words, topic, meaning, and factual content. Do not continue, repeat, or answer based on the reference audio. Listen to the user's current audio and answer it independently and directly in English.
```

The exact command is in [`issue_sample/reproduce.sh`](issue_sample/reproduce.sh).

## Observed behavior

Instead of answering the cat question, the base model generated a startup and digital-marketing podcast introduction related to the reference context:

```text
I had to think about it for a while, but I don't think it's necessary. The answer might surprise you. Welcome to Startup Pro's podcast, where we share the best tips, tricks, and advice from top startup founders and business experts to help you grow your startup. This episode is sponsored by Zello. Startups can't get to customers without digital marketing...
```

Reducing the unrelated reference to three seconds was not sufficient to isolate speaker identity or speaking style. The explicit instruction to ignore its words, topic, meaning, and factual content was also ineffective.

## Relation to the documentation and an existing issue

The README describes the text card as character control and a short reference clip as voice control. It also explains that the prompt consists of the character card followed by the voice reference as audio on the model stream:

> The prompt is the character card as a system turn, followed by the voice reference as audio on the model's stream.

The README further notes that behavior depends strongly on both the card and voice reference and recommends trying another reference when a conversation does not behave as desired. It does not currently explain that the semantic topic of a short reference may override the current user audio.

Issue [#15](https://github.com/higurashi-ai/Haru/issues/15) contains two related observations:

- a French reference can override an English character card;
- an audiobook reference can make the model narrate a story instead of holding a call.

The present reproduction shows the same kind of influence at the topic level with an unrelated three-second reference, even when the system instruction explicitly requests style-only use.

## Interpretation

The observed behavior is consistent with the published prompt layout. Since the reference codec latents are placed on the model audio stream, they can carry multiple entangled signals:

- speaker identity;
- language;
- prosody and speaking style;
- discourse format;
- lexical and semantic context.

This can be useful for audio few-shot prompting or audio RAG, but it makes arbitrary voice samples risky for speaker conditioning. A reference may change what the model says, not only how it sounds.

## Questions

1. Is semantic conditioning from `reference_audio` intended?
2. Should an arbitrary sample from the target speaker work, or should the clip match the expected conversational domain and format?
3. Is there a recommended neutral script, duration, or character-card wording that minimizes semantic influence?
4. Is speaker-only conditioning separate from the codec-latent prompt planned or supported?
5. Would you consider documenting that reference language, format, and topic may influence or override the response?
