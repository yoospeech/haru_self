"""Duration policy shared by FlexiSLM training and preprocessing."""

import soundfile as sf


MAX_AUDIO_SECONDS = 200


def is_long_audio(path):
    """Reject 200 seconds or longer, using headers without decoding audio."""
    info = sf.info(path)
    return info.frames >= MAX_AUDIO_SECONDS * info.samplerate
