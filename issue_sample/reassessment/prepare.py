from pathlib import Path
import json
import soundfile as sf

source = Path('/home/ysw/Documents/DB/FlexiSLM-Data-4M-s2s/shards')
out = Path(__file__).parent
selected = []
for p in sorted(source.glob('*.response.wav')):
    info = sf.info(p)
    if info.duration < 30:
        continue
    selected.append((p, info.duration))
    if len(selected) == 10:
        break
if len(selected) != 10:
    raise RuntimeError(f'Only {len(selected)} response.wav files >=30s')
manifest = []
for p, duration in selected:
    audio, rate = sf.read(p)
    if audio.ndim != 1:
        raise RuntimeError(f'Expected mono: {p}')
    clips = {}
    for seconds in (3, 10, 30):
        dest = out / f'{p.stem.split(".")[0]}_{seconds}s.wav'
        sf.write(dest, audio[:seconds * rate], rate)
        clips[str(seconds)] = str(dest)
    meta = json.loads(p.with_suffix('').with_suffix('.json').read_text())
    manifest.append({'key': p.name.split('.')[0], 'source': str(p), 'duration_seconds': duration, 'sample_id': meta.get('sample_id'), 'clips': clips})
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('Prepared', len(manifest), 'sources and', 3 * len(manifest), 'clips')
