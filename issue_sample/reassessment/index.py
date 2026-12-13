from pathlib import Path
import json

root = Path(__file__).parent
manifest = json.loads((root / 'manifest.json').read_text())
lines = ['# Audio sample index', '', 'All results use the same `../user_question.wav` input. Each source has 3, 10, and 30 second reference clips.', '', '| Source | Length | Reference | Haru-4B | LoRA | Haru-122B |', '|---|---:|---|---|---|---|']
for item in manifest:
    key = item['key']
    for seconds in (3, 10, 30):
        ref = f'{key}_{seconds}s.wav'
        cells = [key, str(seconds), f'[listen]({ref})']
        for model in ('base4b', 'lora', 'base122b'):
            name = f'{model}_{key}_{seconds}s.wav'
            cells.append(f'[listen]({name})' if (root / name).is_file() else 'pending')
        lines.append('| ' + ' | '.join(cells) + ' |')
(root / 'index.md').write_text('\n'.join(lines) + '\n')
