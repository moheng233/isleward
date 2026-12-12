#!/usr/bin/env python3
"""R1×R5 offline gate. No GPU; no writing over evidence. See R1_CROSS.md."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

CASES = ("far", "graze", "cabin", "hull-panel-old", "hull-panel-new", "turn", "island-runway", "island-tower")
ARMS = ("fixed-full", "sparse-full", "fixed-pixel", "sparse-pixel")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
PHASES = ("compact", "raster", "post-raster", "joint")
METHODS = ("calibrate", "calibrate-queryless", "timed", "throughput")
META = ("fixture", "arm", "arm_position", "stage", "group")
SAMPLES = META + (
    "kind", "sample", "slot", "k_position", "k", "t0", "t1", "period_ns", "gpu_ns", "status",
    "encode_ns", "submit_ns", "start_ns", "return_ns", "encode_to_callback_ns", "paired_ns",
)
RECEIPTS = META + (
    "slot", "cull", "r5_batch", "r1_current", "r1_lifetime", "live_ordinals", "live_triangles",
    "ord0", "ord1", "vertices0", "vertices1", "triangles", "classified", "expected_digest", "observed",
) + tuple(f"w{i}" for i in range(12)) + ("accepted",)
AUDIT = (
    "fixture", "arm", "ord0", "ord1", "foreground", "vertices0", "vertices1", "triangles",
    "compact_digest", "raster_digest", "material_digest", "frame_bytes",
)
MASK = (1 << 32) - 1


def need(x, msg):
    if not x:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def csv_rows(path, names):
    with path.open(newline="", encoding="utf-8") as f:
        it = csv.reader(f, strict=True)
        need(tuple(next(it, ())) == names, f"{path} header")
        for n, row in enumerate(it, 2):
            need(len(row) == len(names), f"{path}:{n} column count")
            yield dict(zip(names, row))


def ui(s, end=(1 << 64) - 1):
    need(s.isascii() and s.isdecimal() and len(s) <= 20, f"invalid unsigned integer {s!r}")
    n = int(s)
    need(n <= end, f"integer exceeds limit {n}")
    return n


def finite(s):
    n = float(s)
    need(math.isfinite(n), f"non-finite value {s!r}")
    return n


def close(got, want):
    return math.isclose(finite(got), want, abs_tol=1e-6, rel_tol=1e-12)


def rank(xs):
    ys = sorted(xs)
    need(bool(ys), "empty percentile")
    return tuple(ys[math.ceil(len(ys) * p) - 1] for p in (0.50, 0.95, 0.99))


def arms(case, desc):
    row = tuple(ARMS[i] for i in ROWS[CASES.index(case) % 4])
    return row[::-1] if desc else row


def get(it, what):
    row = next(it, None)
    need(row is not None, f"missing {what}")
    return row


def sha_line(path, expected):
    row = path.read_text(encoding="utf-8").split()
    need(row and row[0] == expected, f"wrong binary identity: {path}")


def refs(path):
    expected = [(case, arm) for case in CASES for arm in arms(case, False)]
    got = {}
    for r in csv_rows(path, AUDIT):
        key = (r["fixture"], r["arm"])
        need(len(got) < len(expected) and key == expected[len(got)], f"audit order {key}")
        p = {x: ui(r[x], MASK if x != "frame_bytes" else (1 << 64) - 1) for x in AUDIT[2:]}
        a, b, f, v0, v1, t = (p[x] for x in AUDIT[2:8])
        need(a <= b <= 1 << 28 and f <= 2560 * 1440 and p["frame_bytes"] > 0, f"audit extent {key}")
        need((v0 % 3 == v1 % 3 == 0 and (v0 + v1) // 3 == t) if key[1].startswith("sparse-") else (t == 0 and (v0, v1) == (30 * a, 30 * (b - a))), f"audit actual draw args {key}")
        got[key] = p
    need(len(got) == len(expected), "missing static audit arm")
    for case in CASES:
        a, b, c, d = (got[(case, arm)] for arm in ARMS)
        for k in ("ord0", "ord1", "foreground", "raster_digest", "material_digest"):
            need(a[k] == b[k] == c[k] == d[k], f"audited four-arm mismatch {case}/{k}")
        for k in ("vertices0", "vertices1", "triangles", "compact_digest"):
            need(a[k] == c[k] and b[k] == d[k], f"audited geometry side mismatch {case}/{k}")
    return got


def prerequisites(root, b, audit):
    for path in (root / "smoke", audit.parent, root / "slow"):
        sha_line(path / "binary.sha256", b)
        need((path / "exit").read_text(encoding="utf-8").strip() == "0", f"correctness exit {path}")
    s = (root / "smoke" / "smoke.log").read_text(encoding="utf-8").splitlines()
    need(sum(x.startswith("exact,") for x in s) == 16
         and sum(x.startswith("cull_fault,") for x in s) == 4
         and sum(x.startswith("budget_fault,") for x in s) == 4
         and sum(x.startswith("r1_triangle_fault,") and x.endswith("batch_rejected=true") for x in s) == 1
         and sum(x.startswith("r5_class_fault,") and x.endswith("batch_rejected=true") for x in s) == 2,
         "missing real odd/empty/cull/R1/R5 negative evidence")
    for path, n, exact in ((audit.parent, 1, 32), (root / "slow", 17, 544)):
        rows = (path / "correctness.log").read_text(encoding="utf-8").splitlines()
        need(rows and rows[-1] == f"completed,fixtures=8,frames_per_fixture={n},arms=4,old_paths=2"
             and sum(x.startswith("exact,") for x in rows) == exact, f"incomplete correctness: {path}")
        stdout = (path / "stdout.log").read_text(encoding="utf-8")
        need("r5_frozen_edit,hull-panel-new,old=126,new=127," in stdout, f"missing real 377 edit: {path}")


def metadata(row, case, arm, pos, phase, group):
    need(tuple(row[x] for x in META) == (case, arm, str(pos), phase, group), f"wrong ordered block: {(case, arm, pos, phase, group)} got={row}")


def witness(it, key, ref):
    _, arm, _, phase, _ = key
    for slot in (0, 1):
        r = get(it, "both-slot receipt")
        metadata(r, *key)
        need(ui(r["slot"]) == slot and r["accepted"] == "1", f"slot reject/reorder {key}/{slot}")
        need(all(r[x] == "0" for x in ("cull", "r5_batch", "r1_current", "r1_lifetime")), f"persistent batch fault {key}/{slot}")
        for observed, expected in (("live_ordinals", "ord1"), ("live_triangles", "triangles"), *((x, x) for x in ("ord0", "ord1", "vertices0", "vertices1", "triangles"))):
            need(ui(r[observed], MASK) == ref[expected], f"receipt counter disagrees with independent audit {key}/{slot}/{observed}")
        expected_f = str(ref["foreground"]) if arm.endswith("pixel") and phase in ("post-raster", "joint") else ""
        need(r["classified"] == expected_f, f"classification count {key}/{slot}")
        words = [ui(r[f"w{i}"], MASK) for i in range(12)]
        if phase == "compact" and arm.startswith("sparse-"):
            need(words[:3] == [ref["ord0"], ref["ord1"], 0] and words[6:10] == [ref["vertices0"], ref["vertices1"], 0, 0], f"sparse actual terminal words {key}/{slot}")
            digest = (31 * words[0] + 17 * words[1] + words[2]) & MASK
            body = words[3:]
        else:
            if phase == "compact":
                need(words[:3] == [ref["ord1"], 0, 0] and words[6:] == [0] * 6, f"fixed actual terminal words {key}/{slot}")
            else:
                need(words[4:] == [0] * 8, f"image tail not zero {key}/{slot}")
            digest, body = 0, words
        for w in body:
            digest ^= w
        independent = ref["compact_digest" if phase == "compact" else "raster_digest" if phase == "raster" else "material_digest"]
        need(digest == independent == ui(r["observed"], MASK) == ui(r["expected_digest"], MASK), f"terminal mismatch {key}/{slot}")


def wall(r):
    a, b, c, d, e = (ui(r[k]) for k in ("encode_ns", "submit_ns", "start_ns", "return_ns", "encode_to_callback_ns"))
    need(c == b + d and e == a + c and c > 0, "invalid direct host intervals")
    return c, a


def device_block(it, key, k, warm, real, prev):
    values, encoder = [], []
    for j in range(warm + real):
        r = get(it, "device sample")
        metadata(r, *key)
        need((r["kind"], ui(r["sample"]), ui(r["slot"]), ui(r["k"])) == ("warm" if j < warm else "sample", j if j < warm else j - warm, j % 2, k), f"device sample order {key}")
        need(not r["k_position"] and not r["paired_ns"] and r["status"] == "ok", f"invalid timed row {key}")
        lo, hi = ui(r["t0"]), ui(r["t1"])
        period = finite(r["period_ns"])
        need(0 < lo < hi < (1 << 64) - 1 and lo >= prev[0] and period > 0 and (prev[1] is None or period == prev[1]), f"device bad or overlapping ticks {key}/{j}")
        prev[:] = hi, period
        elapsed = (hi - lo) * period
        need(close(r["gpu_ns"], elapsed), f"stamped elapsed mismatch {key}/{j}")
        _, enc = wall(r)
        if j >= warm:
            values.append(elapsed)
            encoder.append(enc)
    return values, encoder


def queryless_block(it, key, desc, ks, warm, real):
    values = {k: [] for k in ks}
    encoder = {k: [] for k in ks}
    for j in range(warm + real):
        p = j % len(PERMS)
        order = PERMS[-1 - p if desc else p]
        trial = []
        for i, kidx in enumerate(order):
            r = get(it, "queryless sample")
            metadata(r, *key)
            k = ks[kidx]
            need((r["kind"], ui(r["sample"]), ui(r["slot"]), ui(r["k_position"]), ui(r["k"])) == ("warm" if j < warm else "sample", j if j < warm else j - warm, j % 2, i, k), f"queryless sample order {key}")
            need(all(not r[x] for x in ("t0", "t1", "period_ns", "gpu_ns")) and r["status"] == "queryless", f"query leak / batch fault {key}")
            w, enc = wall(r)
            trial.append((k, w, enc, r["paired_ns"]))
        base = next(w for k, w, _, _ in trial if k == 1)
        for k, w, enc, recorded in trial:
            value = w
            if ks[0] == 1 and k != 1:
                value = (w - base) / (k - 1)
                need(close(recorded, value), f"signed delta mismatch {key}/{j}/{k}")
            else:
                need(not recorded, f"nonempty raw/base delta {key}/{j}/{k}")
            if j >= warm:
                values[k].append(value)
                encoder[k].append(enc)
    return values, encoder


def process(root, method, direction, audited, binary):
    path = root / f"{method}-{direction}"
    desc = direction == "desc"
    cal = method.startswith("calibrate")
    device = method in ("calibrate", "timed")
    sha_line(path / "binary.sha256", binary)
    need((path / "exit").read_text(encoding="utf-8").strip() == "0", f"failed process {path}")
    stdout = (path / "stdout.log").read_text(encoding="utf-8")
    need("backend: Vulkan" in stdout and "build=release" in stdout and f"timestamp={'true' if device else 'false'}" in stdout
         and f"mode=r5-r1-cross-{method}" in stdout, f"wrong backend/build/feature/mode {path}")
    stderr = (path / "stderr.log").read_text(encoding="utf-8")
    need(not stderr.strip(), f"nonempty stderr: {path}")
    samples = iter(csv_rows(path / "samples.csv", SAMPLES))
    receipts = iter(csv_rows(path / "receipts.csv", RECEIPTS))
    cases = ("cabin",) if cal else CASES[::-1] if desc else CASES
    phases = ("joint",) if cal else PHASES
    warm, real = (8, 24) if cal else (24, 400) if device else (12, 48)
    prev = [0, None]
    data, hosts, allocations, begins = {}, {}, [], []
    for case in cases:
        for pos, arm in enumerate(arms(case, desc)):
            ref = audited[(case, arm)]
            for slot in (0, 1):
                allocations.append((case, arm, pos, slot, ref["frame_bytes"]))
            for phase in phases:
                key = (case, arm, pos, phase)
                witness(receipts, (*key, "seed"), ref)
                if device:
                    for k in ((8, 1, 0) if desc else (0, 1, 8)) if cal else (1,):
                        block = (*key, str(k))
                        begins.append(block)
                        vs, enc = device_block(samples, block, k, warm, real, prev)
                        witness(receipts, block, ref)
                        data[(case, arm, phase, k)] = vs
                        hosts[(case, arm, phase, k)] = enc
                else:
                    block = (*key, "triplet")
                    begins.append(block)
                    ks = (0, 1, 8) if cal else (1, 8, 32)
                    vs, enc = queryless_block(samples, block, desc, ks, warm, real)
                    witness(receipts, block, ref)
                    for k in ks:
                        data[(case, arm, phase, k)] = vs[k]
                        hosts[(case, arm, phase, k)] = enc[k]
    need(next(samples, None) is None and next(receipts, None) is None, f"extra rows {path}")
    lines = (path / "events.log").read_text(encoding="utf-8").splitlines()
    need(lines and lines[0].startswith(f"method={method},order={direction},static_reference=")
         and lines[-1] == f"complete,fixtures={len(cases)}", f"missing completion event {path}")
    aa = [r.split(",") for r in lines[1:-1] if r.startswith("allocation,")]
    bb = [r.split(",")[1:] for r in lines[1:-1] if r.startswith("begin,")]
    need(len(lines) == 2 + len(allocations) + len(begins) and len(aa) == len(allocations) and len(bb) == len(begins), f"duplicate/missing events {path}")
    for (case, arm, pos, slot, n), a in zip(allocations, aa):
        need(len(a) == 9 and a[:5] == ["allocation", case, arm, str(pos), str(slot)], f"wrong allocation event {path}")
        fields = dict(x.split("=", 1) for x in a[5:])
        size, prep, binds, direct = (ui(fields[x]) for x in ("bytes", "prepare_ns", "bindings_ns", "first_direct_ns"))
        need(size == n and 0 <= binds <= prep <= direct and prep > 0, f"independent CPU allocation/interval mismatch {path}")
    need(bb == [[q[0], q[1], str(q[2]), q[3], q[4]] for q in begins], f"timed event order {path}")
    fingerprint = {name: sha(path / name) for name in ("samples.csv", "receipts.csv", "events.log", "stdout.log", "stderr.log", "exit", "binary.sha256")}
    return data, hosts, fingerprint


def calibration(a, b, ref_sha, root):
    files, ratios = {}, {}
    for method in METHODS[:2]:
        for direction in ("asc", "desc"):
            v, _, fp = process(root, method, direction, a, b)
            key = f"{method}-{direction}"
            files[key] = fp
            for arm in ARMS:
                lo, hi = (rank(v[("cabin", arm, "joint", k)])[0] for k in (1, 8))
                need(lo > 0 and hi >= 3 * lo, f"calibration K8/K1<3: {key}/{arm}, {hi}/{lo}")
                ratios[f"{key}/{arm}"] = hi / lo
    return {"binary_sha256": b, "static_sha256": ref_sha, "calibration_artifacts": files, "calibration_ratios": ratios}


def formal(a, b, root):
    summary, interaction = [], []
    for method in METHODS[2:]:
        for direction in ("asc", "desc"):
            v, hosts, _ = process(root, method, direction, a, b)
            for key, values in v.items():
                k = key[-1]
                metric = "device" if method == "timed" else "wall" if k == 1 else "signed_pair"
                summary.append((method, direction, *key, metric, *rank(values), *rank(hosts[key]), sum(x < 0 for x in values)))
            for case in CASES:
                for stage in PHASES:
                    for k in (1,) if method == "timed" else (8, 32):
                        f, s, fp, sp = (rank(v[(case, arm, stage, k)])[1] for arm in ARMS)
                        interaction.append((method, direction, case, stage, k, f, s, fp, sp, fp - f, sp - s, (sp - s) - (fp - f)))
    return summary, interaction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("calibrate", "formal"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--summary", type=Path)
    p.add_argument("--interaction", type=Path)
    args = p.parse_args()
    binary = sha(args.binary)
    audited = refs(args.audit)
    prerequisites(args.root, binary, args.audit)
    gate = calibration(audited, binary, sha(args.audit), args.root)
    if args.mode == "calibrate":
        need(args.summary is args.interaction is None, "unexpected summary paths for calibration")
        with args.gate.open("x", encoding="utf-8") as f:
            json.dump(gate, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"R5_CROSS_CALIBRATED arms=4 methods=2 orders=2 binary={binary}")
        return
    need(json.loads(args.gate.read_text(encoding="utf-8")) == gate, "calibration gate/fingerprint changed")
    need(args.summary is not None and args.interaction is not None and args.summary != args.interaction, "formal needs separate summary and interaction destinations")
    need(not args.summary.exists() and not args.interaction.exists(), "refuse to overwrite derived records")
    summary, interaction = formal(audited, binary, args.root)
    for dst, header, rows in (
        (args.summary, "method,order,fixture,arm,stage,k,metric,p50_ns,p95_ns,p99_ns,encoder_p50_ns,encoder_p95_ns,encoder_p99_ns,negative", summary),
        (args.interaction, "method,order,fixture,stage,k,fixed_full_p95_ns,sparse_full_p95_ns,fixed_pixel_p95_ns,sparse_pixel_p95_ns,r5_with_fixed_delta_ns,r5_with_sparse_delta_ns,cell_p95_interaction_ns", interaction),
    ):
        with dst.open("x", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header.split(","))
            w.writerows(rows)
    print(f"R5_CROSS_VALIDATED cases=8 arms=4 methods=2 orders=2 binary={binary}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error) as e:
        print(f"R5_CROSS_REJECTED: {e}", file=sys.stderr)
        sys.exit(1)
