#!/usr/bin/env python3
"""Check paired Tracy exports of the 361-tick GS0 draw experiment; emit CSV."""
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


PLOTS = ('Draw direct batches', 'Draw direct quads', 'Draw direct templates',
         'Draw Gate batches', 'SSAO enabled', 'GPU GBuffer ms (readback)',
         'GPU render span ms (readback)')
ORDER = 'base1 linear1 both1 cull1 cull2 both2 linear2 base2'.split()


def read_run(root, key):
    def require(ok, message):
        if not ok:
            raise ValueError(f'{key}: {message}')

    def text(suffix):
        return (root / (key + suffix)).read_text(encoding='utf-8')

    # tracy-capture may put terminal progress before the application's JSON.
    raw = text('.out')
    rows = [json.JSONDecoder().raw_decode(raw, m.start())[0]
            for m in re.finditer(r'\{"record":', raw)]
    header, *frames, end = rows
    require(header['draw_mode'] == key[:-1].capitalize(), 'draw mode')
    require(header['ssao'] and header['gpu_gate'] and header['island_mode'] == 'Off'
            and header['build'] == 'release' and header['mode'] == 'offscreen'
            and len(frames) == 361 and end['warmup']['attempts'] == 1, 'workload')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f'{key}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        subprocess.run([sys.executable, Path(__file__).with_name('check-gs0-stream.py'), path],
                       check=True, stdout=subprocess.DEVNULL)

    receipts = [line for line in text('.log').splitlines() if ' pending=' in line]
    require(len(receipts) == 2 and all(' pending=0 dropped=0 invalid=0 ' in line
                                       for line in receipts), 'query loss or missing drain')
    gpu = defaultdict(list)
    for row in csv.DictReader(text('-gpu.csv').splitlines()):
        gpu[row['name']].append(float(row['GPU execution time']) / 1e6)
    for name in ('GPU.GBuffer', 'GPU.SSAO', 'GPU.LightingAO', 'GPU.Select'):
        require(len(gpu[name]) == (18 if name == 'GPU.Select' else 362), name)
    aa = header.get('aa', 'off')  # Older captures predate the AA passes.
    require(aa in ('off', 'fxaa', 'smaa'), 'unrecognized AA mode')
    for mode, names in [('fxaa', ['GPU.FXAA']),
                        ('smaa', ['GPU.SMAA.Edges', 'GPU.SMAA.Weights', 'GPU.SMAA.Blend'])]:
        for name in names:
            require(len(gpu[name]) == (362 if aa == mode else 0), f'{aa}: {name}')
    plots = {p: [] for p in PLOTS}
    for row in csv.DictReader(text('-plots.csv').splitlines()):
        if row['name'] in plots:
            plots[row['name']].append(float(row['value']))
    for name, values in plots.items():
        require(len(values) == 362 and all(map(math.isfinite, values)), name)
    batches, quads, templates, gate, ao, gb, span = plots.values()
    require(all(v == 1 for v in ao), 'SSAO off')
    # Zone lanes may overlap. Only plots are in submission order, warmup first.
    require(all(abs(a - b) <= 0.000002 for a, b in zip(sorted(gb), sorted(gpu['GPU.GBuffer']))),
            'GBuffer zones vs readbacks')
    require(all(0 < g <= s for g, s in zip(gb, span)), 'GPU interval')
    identity, geometry, samples = [], [], []
    for i, frame in enumerate(frames, 1):
        require(frame['tick'] == i - 1 and (gate[i] > 0) == bool(frame['edit_event']),
                f'Gate alignment at {i - 1}')
        identity.append([frame[k] for k in ('ship_position_meters', 'camera_position_meters',
                                             'ship_logical_revision', 'ship_geometry_revision',
                                             'edit_event', 'compile_delta')])
        require(all(v >= 0 and v.is_integer() for v in (batches[i], quads[i], templates[i], gate[i])),
                f'invalid draw counts at {i - 1}')
        geometry.append((batches[i], quads[i], templates[i], gate[i]))
        samples.append((*geometry[-1], gb[i], span[i], frame['encode_ns'] / 1e6,
                        None if i == 1 else frame['frame_interval_ns'] / 1e6,
                        (frame['endpoint_offset_ns'] - frame['logical_done_offset_ns']) / 1e6))
    require(sum(s[3] > 0 for s in samples) == 18, 'Gate count')
    del header['draw_mode']
    return (header, identity), geometry, samples


def main(root):
    runs = {key: read_run(root, key) for key in ORDER}
    identity, baseline, _ = runs['base1']
    for key, (inputs, geometry, _) in runs.items():
        if inputs != identity:
            raise ValueError(f'{key}: replay inputs, revisions or compiled work changed')
        ref = 'cull1' if key.startswith(('both', 'cull')) else 'base1'
        if geometry != runs[ref][1]:
            raise ValueError(f'{key}: linear dispatch changed submitted counts')
        for actual, original in zip(geometry, baseline):
            if actual[3] != original[3] or any(a > b for a, b in zip(actual, original)):
                raise ValueError(f'{key}: unexpected cull or Gate counts')
    out = csv.writer(sys.stdout, lineterminator='\n')
    names = ('batches', 'quads', 'templates', 'indirect_batches', 'gb_ms', 'span_ms',
             'encode_ms', 'interval_ms', 'logic_to_submit_ms')
    out.writerow(['run', 'group', 'frames'] + [f'{k}_p{p}' for k in names for p in (50, 95)])
    for key, (_, _, samples) in runs.items():
        for group, indirect in [('direct', False), ('gate', True), ('all', None)]:
            subset = [s for s in samples if indirect is None or (s[3] > 0) == indirect]
            result = [key, group, len(subset)]
            for column in zip(*subset):
                values = sorted(x for x in column if x is not None)
                result.extend(round(values[math.ceil(len(values) * p) - 1], 3) for p in (.5, .95))
            out.writerow(result)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python3 scripts/check-gs0-draw.py CAPTURE_DIR')
    main(Path(sys.argv[1]))
