#!/usr/bin/env python3
"""Offline, fail-closed validator for E2 R5 observations (stdlib only)."""

from __future__ import annotations

import argparse
import csv
from functools import reduce
import math
from operator import xor
from pathlib import Path
import re
import sys


RAW = ("fixture,mode,stage,kind,sample,slot,position,k,t0,t1,period_ns,gpu_ns,"
       "stamp_status,encoder_ns,submit_call_ns,call_start_to_callback_ns,"
       "submit_return_to_callback_ns,encode_start_to_callback_ns,paired_start_ns").split(",")
RECEIPTS = "fixture,mode,stage,batch_k,slot,sticky,observed,w0,w1,w2,w3,w4,w5".split(",")
FROZEN = ("far", "graze", "cabin", "hull-panel-old", "hull-panel-new", "turn",
          "island-runway", "island-tower")
SCALE = tuple(f"{asset}-{placement}-{n}"
              for asset in ("shared", "independent")
              for placement, n in ([('grid', n) for n in (1, 2, 8, 32, 64, 100)]
                                   + [(p, 100) for p in ('equal', 'layered', 'offscreen', 'sky')]))
MODES = ("full-scan", "pixel-compact")
ORDERS = ((1, 8, 32), (1, 32, 8), (8, 1, 32), (8, 32, 1), (32, 1, 8), (32, 8, 1))
U64 = (1 << 64) - 1
U32 = (1 << 32) - 1
P = 2560 * 1440


class Rejected(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Rejected(message)


def uint(value, bound=U64):
    require(re.fullmatch(r"0|[1-9][0-9]*", value) is not None, f"not an unsigned integer: {value!r}")
    r = int(value)
    require(r <= bound, f"integer exceeds ABI: {r}")
    return r


def finite(value):
    try:
        r = float(value)
    except ValueError as e:
        raise Rejected(f"not a floating point value: {value!r}") from e
    require(math.isfinite(r), f"nonfinite value: {value!r}")
    return r


def percentile(data, p):
    require(bool(data), "empty percentile source")
    return sorted(data)[(len(data) * p + 99) // 100 - 1]


class Rows:
    def __init__(self, path, stream, header):
        self.path = path
        self.iter = csv.reader(stream, strict=True)
        self.width = len(header)
        require(next(self.iter, None) == header, f"{path}: wrong header")

    def next(self, prefix):
        row = next(self.iter, None)
        loc = f"{self.path}:{self.iter.line_num}"
        require(row is not None, f"{loc}: missing row {prefix}")
        require(len(row) == self.width and row[:len(prefix)] == list(prefix),
                f"{loc}: expected {prefix}, got {row}")
        return row

    def finish(self):
        require(next(self.iter, None) is None, f"{self.path}:{self.iter.line_num}: extra row")


class Process:
    def __init__(self, raw, receipts, baseline, timed, desc, counts=None):
        self.raw, self.receipts = raw, receipts
        self.baseline = baseline
        self.counts = counts or {}
        self.timed, self.desc = timed, desc
        self.end = 0
        self.period = None

    def sample(self, base, j, warm, k, position):
        i = j if j < warm else j - warm
        kind = 'warm' if j < warm else 'sample'
        row = self.raw.next((*base, kind, str(i), str(j % 2), position, str(k)))
        t0, t1, period, gpu, status, enc, submit, start, returned, full, paired = row[8:]
        encode, submitted, w, callback, complete = map(uint, (enc, submit, start, returned, full))
        require(w > 0 and w == submitted + callback and complete == encode + w,
                f"{base}: incoherent host endpoints at {kind} {i}/{position}")
        if self.timed:
            lo, hi = uint(t0), uint(t1)
            p, ns = finite(period), finite(gpu)
            require(status == 'ok' and paired == '' and p > 0 and 0 < lo < hi < U64,
                    f"{base}: invalid tick/status at {kind} {i}")
            require(lo >= self.end and (self.period is None or p == self.period),
                    f"{base}: overlapping/non-monotone tick or changed period at {kind} {i}")
            require(ns == float(hi - lo) * p, f"{base}: GPU ns does not match raw ticks")
            self.end, self.period = hi, p
            return w, ns, None, encode
        require(status == 'queryless' and not (t0 or t1 or period or gpu),
                f"{base}: unexpected query fields or rejected queryless row")
        return w, None, finite(paired) if paired else None, encode

    def observe(self, fixture, mode, stage, k, slot):
        row = self.receipts.next((fixture, mode, stage, k, str(slot)))
        sticky, observed, *raw = row[5:]
        raw = tuple(uint(word, U32) for word in raw)
        require(uint(sticky, U32) == 0, f"{fixture}/{mode}/{stage}/{slot}: sticky batch fault")
        if stage == 'reference-v':
            require(observed == '', 'reference-v is a raw preread, not a terminal')
        else:
            require(uint(observed, U32) == reduce(xor, raw, 0),
                    f"{fixture}/{mode}/{stage}/{slot}: corrupted terminal digest")
        if stage in ('compact', 'classification'):
            count = raw[0]
            require(raw[1:3] == (0, 0) and (count != 0 or raw[3:] == (0, 0, 0)),
                    f"{fixture}/{mode}/{stage}/{slot}: bad directory status/empty taps")
            cap = P if stage == 'classification' else (1 << 30) - 1
            require(count <= cap, f"{fixture}/{mode}/{stage}/{slot}: directory count outside cap")
            if fixture in self.counts:
                foreground, primitives = self.counts[fixture]
                expected = foreground if stage == 'classification' else primitives
                require(count == expected,
                        f'{fixture}/{mode}/{stage}/{slot}: count {count} != frozen audit {expected}')
            if stage == 'classification' and count:
                require(all(x < P for x in raw[3:]), 'class marker job tap outside screen')
        else:
            require(raw[4:] == (0, 0), f"{stage}: nonzero texture witness padding")
        return raw

    def stable(self, fixture, stage, raw):
        key = fixture, stage
        want = self.baseline.setdefault(key, raw)
        require(raw == want, f"{fixture}/{stage}: terminal data changes across modes, slots or processes")

    def init(self, fixture, mode):
        for slot in (0, 1):
            for stage in ('reference-m', 'reference-v'):
                self.stable(fixture, stage, self.observe(fixture, mode, stage, '', slot))

    def terminals(self, fixture, mode, stage, k):
        k = str(k)
        for slot in (0, 1):
            raw = self.observe(fixture, mode, stage, k, slot)
            if stage == 'classification':
                # The three atomic-ticket positions are not deterministic.
                self.stable(fixture, stage, raw[0])
            elif stage == 'compact':
                self.stable(fixture, stage, raw)
            else:
                self.stable(fixture, 'reference-v' if stage == 'raster' else 'reference-m', raw)

    def window(self, fixture, mode, stage, k, warm, measured):
        values = []
        encoder = []
        base = fixture, mode, stage
        for j in range(warm + measured):
            wall, ns, pair, enc = self.sample(base, j, warm, k, '')
            require(pair is None, f"{base}: single-K bracket fabricated a paired delta")
            if j >= warm:
                values.append(ns if self.timed else wall)
                encoder.append(enc)
        self.terminals(*base, k)
        return {k: values}, {k: encoder}

    def triplets(self, fixture, mode, stage):
        values = {8: [], 32: []}
        encoder = {1: [], 8: [], 32: []}
        base = fixture, mode, stage
        for j in range(12 + 48):
            index = j % len(ORDERS)
            order = ORDERS[-1 - index] if self.desc else ORDERS[index]
            rows = {k: self.sample(base, j, 12, k, str(i)) for i, k in enumerate(order)}
            wall, _, pair, _ = rows[1]
            require(pair is None, f"{base}: K=1 must not have a paired delta")
            for k in order:
                new_wall, _, got, enc = rows[k]
                if j >= 12:
                    encoder[k].append(enc)
                if k != 1:
                    expect = float(new_wall - wall) / (k - 1)
                    require(got == expect, f"{base}: wrong signed repeat delta at {j}, K={k}")
                    if j >= 12:
                        values[k].append(got)
        self.terminals(*base, 0)
        return values, encoder


def ordering(items, desc):
    return items[::-1] if desc else items


def phases(fixture, mode):
    out = ['post-raster', 'joint']
    if fixture in FROZEN or fixture.endswith('-100'):
        out += ['compact', 'raster']
        if mode == 'pixel-compact':
            out += ['classification', 'material-only']
    return out


def binary(root):
    fields = (root / 'binary.sha256').read_text().split()
    require(fields and re.fullmatch(r'[0-9a-f]{64}', fields[0]), f'{root}: missing/invalid binary fingerprint')
    return fields[0]


def audited_counts(path, cases):
    owners = {name: {} for name in cases}
    pairs = {}
    with path.open(newline='') as f:
        for row in csv.reader(f, strict=True):
            if len(row) < 2 or row[1] not in owners:
                continue
            name = row[1]
            if row[0] == 'owner':
                require(len(row) == 8, f'{path}/{name}: malformed audit owner')
                slot, stable_id, _asset, _resident, draws, won = map(uint, row[2:])
                require(slot not in owners[name], f'{path}/{name}: duplicate audit owner {slot}')
                owners[name][slot] = stable_id, draws, won
            elif row[0] == 'pair':
                require(name not in pairs, f'{path}/{name}: duplicate audit pair')
                fields = dict(field.split('=', 1) for field in row[2:])
                require(len(fields) == len(row) - 2 and {'E', 'F', 'fixed_vertices'} <= fields.keys(),
                        f'{path}/{name}: malformed audit pair')
                pairs[name] = tuple(uint(fields[k]) for k in ('E', 'F', 'fixed_vertices'))
    require(pairs.keys() == owners.keys(), f'{path}: missing frozen audit pair(s)')
    out = {}
    for name, entries in owners.items():
        entities, f, vertices = pairs[name]
        expected_entities = 2 if name in FROZEN else uint(name.rsplit('-', 1)[1], 128)
        require(entities == expected_entities and set(entries) == set(range(entities)),
                f'{path}/{name}: missing or unexpected owners')
        ordered = [entries[s][0] for s in range(entities)]
        require(ordered == sorted(set(ordered)), f'{path}/{name}: audit stable IDs are not unique/ordered')
        primitive_count = sum(draws for _, draws, _ in entries.values())
        require(0 <= f <= P and f == sum(won for _, _, won in entries.values())
                and vertices == 30 * primitive_count and primitive_count < 1 << 30,
                f'{path}/{name}: frozen audit winners or fixed draws do not balance')
        out[name] = f, primitive_count
    return out


def process(root, basename, timed, desc, baseline, fixtures, calibration, counts=None):
    path = root / f'{basename}.csv'
    receipt_path = root / f'{basename}.receipts.csv'
    require((root / f'{basename}.exit').read_text().strip() == '0', f'{basename}: producer failed')
    summaries = []
    with path.open(newline='') as a, receipt_path.open(newline='') as b:
        p = Process(Rows(path, a, RAW), Rows(receipt_path, b, RECEIPTS), baseline, timed, desc, counts)
        for fixture in ordering(fixtures, desc):
            for mode in ordering(MODES, desc):
                p.init(fixture, mode)
                stages = ['post-raster'] if calibration else phases(fixture, mode)
                for stage in ordering(stages, desc):
                    if calibration:
                        med = {}
                        for k in ordering((0, 1, 8), desc):
                            rows, _ = p.window(fixture, mode, stage, k, 8, 24)
                            med[k] = percentile(rows[k], 50)
                        ratio = med[8] / med[1]
                        require(ratio >= 3, f'{basename}/{mode}: calibration 8/1 = {ratio:.6f} < 3')
                        summaries.append(f'calibration,{basename},{mode},{med[0]},{med[1]},{med[8]},{ratio:.6f}')
                    else:
                        values, encoder = (p.window(fixture, mode, stage, 1, 24, 400)
                                           if timed else p.triplets(fixture, mode, stage))
                        for k, data in values.items():
                            summary = [percentile(data, i) for i in (50, 95, 99)]
                            summaries.append((fixture, mode, stage, k, summary,
                                              sum(x < 0 for x in data), len(data)))
                        for k, data in encoder.items():
                            summaries.append((fixture, mode, stage + '-encoder', k,
                                              [percentile(data, i) for i in (50, 95, 99)], 0, len(data)))
        p.raw.finish()
        p.receipts.finish()
    return summaries


def verify_calibration(root, stable):
    sha = binary(root)
    summaries = []
    for name, timed in [('calibrate', True), ('calibrate-queryless', False)]:
        for direction in ('asc', 'desc'):
            summaries.extend(process(root, f'{name}-{direction}', timed, direction == 'desc', stable, ('cabin',), True))
    return sha, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('calibration', 'formal'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('--calibration', type=Path, help='previous independent prerequisite for a formal run')
    parser.add_argument('--suite', choices=('all', 'frozen', 'scale'), default='all')
    parser.add_argument('--audit-root', type=Path, help='directory containing audit-01 and scale-01')
    a = parser.parse_args()
    stable = {}
    try:
        cases = FROZEN + SCALE if a.suite == 'all' else FROZEN if a.suite == 'frozen' else SCALE
        counts = {}
        if a.audit_root is not None:
            if a.suite in ('all', 'frozen'):
                counts.update(audited_counts(a.audit_root / 'audit-01/frozen-audit.csv', FROZEN))
            if a.suite in ('all', 'scale'):
                counts.update(audited_counts(a.audit_root / 'scale-01/scale-audit.csv', SCALE))
        if a.kind == 'calibration':
            sha, summaries = verify_calibration(a.directory, stable)
        else:
            require(a.calibration is not None, 'formal rows require accepted calibration')
            require(counts.keys() == set(cases), 'formal rows require matching independent audit counts')
            sha, summaries = verify_calibration(a.calibration, stable)
            require(binary(a.directory) == sha, 'formal producer differs from calibrated binary')
            worst = {}
            summaries.append('run,fixture,mode,stage,K,p50_ns,p95_ns,p99_ns,negative,N')
            for method, timed in [('timed', True), ('throughput', False)]:
                for direction in ('asc', 'desc'):
                    run = f'{method}-{direction}'
                    for fixture, mode, stage, k, q, neg, n in process(
                            a.directory, run, timed, direction == 'desc', stable, cases, False, counts):
                        summaries.append(f'{run},{fixture},{mode},{stage},{k},{q[0]},{q[1]},{q[2]},{neg},{n}')
                        if stage in ('post-raster', 'joint'):
                            key = (fixture, mode, stage)
                            worst[key] = max(worst.get(key, -math.inf), q[1])
            for (fixture, mode, stage), p95 in sorted(worst.items()):
                decision = ('within-0.30ms' if p95 <= 300_000 else 'over-0.30ms') if stage == 'post-raster' else 'joint-only'
                summaries.append(f'worst-p95,{fixture},{mode},{stage},{p95},{decision}')
        for summary in summaries:
            print(summary)
        if counts:
            print(f'independent-audit-counts,fixtures={len(counts)}')
        print(f'R5 VALIDATED kind={a.kind} binary_sha256={sha}')
    except (Rejected, OSError, ValueError, csv.Error) as e:
        print(f'R5 REJECTED: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
