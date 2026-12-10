# Haru-4B reference semantics reproduction

These files reproduce the behavior described in [`../issue.md`](../issue.md):

- `user_question.wav`: current user audio asking a question about a falling cat;
- `unrelated_reference_3s.wav`: unrelated three-second voice reference;
- `base_model_response.wav`: output from `higurashi-ai/Haru-4B`, without an adapter;
- `base_model_transcript.jsonl`: per-frame text transcript;
- `reproduce.sh`: the inference command and settings.

The two source clips are short excerpts selected for this reproduction. Do not interpret the generated response as factual or endorsed content.

