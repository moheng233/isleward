#!/usr/bin/env python3
"""Mutate isolated copies of real preflight rows; require validator exit 1."""

import csv
from pathlib import Path
import shutil
import subprocess
import sys


def mutate(path, fn):
    with path.open(newline='') as f:
        source = csv.DictReader(f)
        header = source.fieldnames
        rows = list(source)
    fn(rows)
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, header, lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def digest(rows):
    row = next(r for r in rows if r['stage'] == 'post-raster' and r['slot'] == '1')
    row['observed'] = str(int(row['observed']) ^ 1)


def sticky(rows):
    row = next(r for r in rows if r['stage'] == 'post-raster' and r['slot'] == '0')
    row['sticky'] = '8'


def overlap(rows):
    old, row = rows[:2]
    delta = int(row['t1']) - int(row['t0'])
    start = int(old['t1']) - 1
    row['t0'], row['t1'] = str(start), str(start + delta)


def insufficient(rows):
    for row in rows:
        if row['k'] == '8' and row['mode'] == 'full-scan':
            row['submit_call_ns'] = '1'
            row['call_start_to_callback_ns'] = '2'
            row['submit_return_to_callback_ns'] = '1'
            row['encode_start_to_callback_ns'] = str(int(row['encoder_ns']) + 2)


def wrong_reverse(rows):
    # Swap two complete K blocks, preserving each block's internal order.
    rows[:64] = rows[32:64] + rows[:32]


def duplicate(rows):
    rows.insert(1, dict(rows[0]))


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: negative.py accepted-calibration-dir new-negative-output-dir')
    src, out = map(Path, sys.argv[1:])
    out.mkdir()
    verifier = [sys.executable, '-B', str(Path(__file__).with_name('validate.py')), 'calibration']
    positive = subprocess.run([*verifier, str(src)], text=True, capture_output=True)
    (out / 'positive.stdout.log').write_text(positive.stdout)
    (out / 'positive.stderr.log').write_text(positive.stderr)
    (out / 'positive.exit').write_text(f'{positive.returncode}\n')
    if positive.returncode:
        sys.exit('require an intact accepted real calibration first')
    cases = (
        ('bad-digest', 'calibrate-asc.receipts.csv', digest, 'corrupted terminal digest'),
        ('missing-row', 'calibrate-asc.csv', list.pop, 'missing row'),
        ('overlap', 'calibrate-asc.csv', overlap, 'overlapping/non-monotone'),
        ('insufficient-ratio', 'calibrate-queryless-asc.csv', insufficient, 'calibration 8/1'),
        ('sticky', 'calibrate-asc.receipts.csv', sticky, 'sticky batch fault'),
        ('wrong-reverse', 'calibrate-desc.csv', wrong_reverse, 'expected'),
        ('duplicate-row', 'calibrate-asc.csv', duplicate, 'expected'),
    )
    wanted = ['binary.sha256'] + [
        f'{method}-{order}.{extension}'
        for method in ('calibrate', 'calibrate-queryless')
        for order in ('asc', 'desc')
        for extension in ('exit', 'csv', 'receipts.csv')
    ]
    all_ok = True
    for name, file, mutation, signature in cases:
        branch = out / name
        branch.mkdir()
        for f in wanted:
            shutil.copyfile(src / f, branch / f)
        mutate(branch / file, mutation)
        result = subprocess.run([*verifier, str(branch)], text=True, capture_output=True)
        (branch / 'validator.stdout.log').write_text(result.stdout)
        (branch / 'validator.stderr.log').write_text(result.stderr)
        (branch / 'validator.exit').write_text(f'{result.returncode}\n')
        ok = (result.returncode == 1 and signature in result.stderr
              and 'R5 REJECTED' in result.stderr and 'R5 VALIDATED' not in result.stdout)
        print(f'{name},exit={result.returncode},caught={ok},{result.stderr.strip()}')
        all_ok &= ok
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
