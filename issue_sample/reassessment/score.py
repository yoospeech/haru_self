"""Human transcript ratings for the fixed cat-survival question.

0: no usable answer (off topic, source continuation, silence, or fragment)
1: relevant answer attempt, but brief, contradictory, unsupported, or derailed
2: coherent answer that addresses survival and explains conditions
This is answer relevance/coherence, not a factual or voice-similarity score.
"""
import csv
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
scores = {
    'base4b': {
        3: {},
        10: {'00067634': 1},
        30: {'00078053': 1},
    },
    'lora': {
        3: {'00078053': 1},
        10: {},
        30: {'00020746': 1, '00160041': 1},
    },
    'base122b': {
        3: {'00013262': 1, '00020746': 2, '00067634': 1, '00078053': 1, '00114710': 1, '00160041': 2},
        10: {'00013262': 1, '00020746': 2, '00078053': 1, '00095919': 1, '00102264': 2, '00114710': 1, '00160041': 2},
        30: {'00013262': 1, '00102264': 1},
    },
}
rows = list(csv.DictReader((root / 'results.csv').open()))
if len(rows) != 90:
    raise SystemExit(f'Need 90 completed rows; found {len(rows)}')
with (root / 'ratings.csv').open('w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['model', 'source_key', 'reference_seconds', 'answer_rating', 'audio_file', 'transcript_file'])
    for row in rows:
        model, key, seconds = row['model'], row['source_key'], int(row['reference_seconds'])
        writer.writerow([model, key, seconds, scores[model][seconds].get(key, 0), row['audio_file'], row['transcript_file']])
lines = ['# Answer ratings', '', 'Transcript rating: 0 = no usable answer; 1 = brief, contradictory, unsupported, or derailed answer attempt; 2 = coherent answer about survival with relevant conditions. This rates response relevance and coherence, not factual accuracy or voice similarity.', '', '| Model | Reference | Rating 0 | Rating 1 | Rating 2 |', '|---|---:|---:|---:|---:|']
for model in ('base4b', 'lora', 'base122b'):
    for seconds in (3, 10, 30):
        c = Counter(scores[model][seconds].get(row['source_key'], 0) for row in rows if row['model']==model and int(row['reference_seconds'])==seconds)
        lines.append(f'| {model} | {seconds}s | {c[0]} | {c[1]} | {c[2]} |')
(root / 'ratings.md').write_text('\n'.join(lines) + '\n')
