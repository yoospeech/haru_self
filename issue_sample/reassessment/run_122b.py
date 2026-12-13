import asyncio
import json
import math
from pathlib import Path
import numpy as np
from haru.audio import load_audio, prepare_reference, save_audio, SAMPLE_RATE
from haru.backends import VllmBackend, SessionSettings, FRAME_SAMPLES

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROMPT = "Treat the reference audio only as a demonstration of the speaker's voice and speaking style. Ignore its words, topic, meaning, and factual content. Do not continue, repeat, or answer based on the reference audio. Listen to the user's current audio and answer it independently and directly in English."

async def main():
    backend = VllmBackend('http://localhost:8000')
    await backend.load()
    user = load_audio(ROOT / 'issue_sample/user_question.wav')
    count = math.ceil(len(user) / FRAME_SAMPLES)
    user = np.pad(user, (0, count * FRAME_SAMPLES - len(user)))
    tail_count = math.ceil(30 * SAMPLE_RATE / FRAME_SAMPLES)
    for item in json.loads((HERE / 'manifest.json').read_text()):
        for seconds in (3, 10, 30):
            stem = f"base122b_{item['key']}_{seconds}s"
            output = HERE / f'{stem}.wav'
            if output.is_file() and output.stat().st_size:
                continue
            reference = prepare_reference(load_audio(ROOT / item['clips'][str(seconds)]))
            settings = SessionSettings(system_prompt=PROMPT, reference=reference, guidance_scale=1.5, temperature=0.7, top_k=25, seed=42, max_frames=1+count+tail_count)
            session = await backend.open(settings)
            try:
                frames = [await session.start()]
                for i in range(count):
                    frames.append(await session.step(user[i*FRAME_SAMPLES:(i+1)*FRAME_SAMPLES]))
                silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                for _ in range(tail_count):
                    frames.append(await session.step(silence))
                save_audio(output, np.concatenate([frame.audio for frame in frames]))
                with (HERE / f'{stem}.jsonl').open('w') as f:
                    for frame in frames:
                        f.write(json.dumps({'frame':frame.index,'time':round(frame.index*FRAME_SAMPLES/SAMPLE_RATE,3),'text':frame.text})+'\n')
                print(output, flush=True)
            finally:
                await session.close()

if __name__ == '__main__':
    asyncio.run(main())
