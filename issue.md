# Reference audio semantics can override the current user audio

## Research status: stopped

This investigation is complete and no further Haru experiments are planned. The project will not use Haru because its reference-audio behavior does not satisfy the required speaker-conditioning contract.

## Exact problem definition

The required behavior is:

```text
arbitrary reference speech -> speaker identity and speaking style only
current user audio          -> response semantics
```

The observed Haru-4B behavior is:

```text
reference speech -> speaker + style + language + discourse format + semantics
current user audio -> can be semantically overridden by the reference
```

This is not a LoRA-specific failure. It was reproduced with the official `higurashi-ai/Haru-4B` base model and no adapter. A three-second unrelated reference caused the model to answer in the reference's startup/marketing context instead of answering the current question about a cat. An explicit instruction to ignore the reference's words, topic, meaning, and factual content did not correct the behavior.

Because the codec-latent reference is inserted as prior model-stream context rather than reduced to an isolated speaker representation, the current interface cannot guarantee content-independent, arbitrary voice references. Prompt wording and a shorter reference did not provide the required isolation.

### Stop decision

The application requires reference content to be independent from answer content. Haru-4B does not provide that guarantee, so research and integration are stopped. The files below are retained only as a reproducible record of the decision.

## Summary

Haru-4B does not follow an instruction to use `reference_audio` only for the speaker's voice and speaking style. In a base-model inference test, an unrelated three-second reference strongly influenced the semantic content of the response and overrode the current user question.

The reference therefore appears to behave as audio in-context prompting—not merely as speaker conditioning.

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
