from pathlib import Path
import csv
import json

root = Path(__file__).parent
manifest = json.loads((root / 'manifest.json').read_text())
with (root / 'results.csv').open('w', newline='') as file:
    writer = csv.writer(file, lineterminator='\n')
    writer.writerow(['model', 'source_key', 'reference_seconds', 'audio_file', 'transcript_file', 'transcript'])
    for model in ('base4b', 'base122b', 'lora'):
        for item in manifest:
            for seconds in (3, 10, 30):
                stem = f"{model}_{item['key']}_{seconds}s"
                audio = root / f'{stem}.wav'
                transcript = root / f'{stem}.jsonl'
                if not audio.is_file() or not transcript.is_file():
                    continue
                text = ''.join(json.loads(line).get('text', '') for line in transcript.open()).strip()
                writer.writerow([model, item['key'], seconds, audio.name, transcript.name, text])
