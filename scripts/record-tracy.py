#!/usr/bin/env python3
"""Record a local Isleward example with the matching Tracy CLI (0.15.0)."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time


def build(example):
    package = "isleward_benchmark" if example == "benchmark" else "isleward"
    result = sp.run(
        ["cargo", "build", "--locked", "--release", "-p", package, "--features", "tracy",
         "--example", example, "--message-format=json-render-diagnostics"],
        cwd=Path(__file__).resolve().parents[1], check=True, stdout=sp.PIPE, text=True,
    )
    for line in result.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("executable") and msg["target"]["name"] == example:
            return msg["executable"]
    sys.exit(f"Cannot locate the {example} executable")


def verify_benchmark(output, log):
    def counts(*flags):
        with sp.Popen(["tracy-csvexport", *flags, output], stdout=sp.PIPE, text=True) as proc:
            totals = Counter()
            for event in csv.DictReader(proc.stdout):
                name = event["name"]
                if name == "Benchmark expected draws":
                    totals[name] = int(float(event["value"]))
                else:
                    totals[name] += 1
            if proc.wait():
                sys.exit(f"Cannot export {output}")
            return totals

    plots = counts("-u", "-p")
    expected = plots["Benchmark expected draws"]
    if not expected or plots["Benchmark.Render"] != expected:
        sys.exit(f"Incomplete trace {output}: {plots['Benchmark.Render']}/{expected} benchmark draws")
    tracks = Counter(re.findall(r" / (RenderView|Voxel compute): .* ns/tick", log))
    if not tracks and "GPU timestamps disabled or unavailable" in log:
        return
    receipts = re.findall(r" / (RenderView|Voxel compute) .* batches=(\d+) pending=0 dropped=0 invalid=0 emitted=(\d+)", log)
    if (not tracks["RenderView"] or (plots["Benchmark.Authority"] and not tracks["Voxel compute"])
            or Counter(name for name, _, _ in receipts) != tracks):
        sys.exit(f"Missing or invalid GPU readbacks: {output}")
    totals = Counter()
    for name, batches, _ in receipts:
        totals[name] += int(batches)
    for name, metric in [("RenderView", "GPU render span ms (readback)"),
                         ("Voxel compute", "GPU compute batch span ms (readback)")]:
        if plots[metric] != totals[name]:
            sys.exit(f"Incomplete trace {output}: {plots[metric]}/{totals[name]} {name} batches")
    actual = sum(counts("-g").values())
    emitted = sum(int(n) for _, _, n in receipts)
    if actual != emitted:
        sys.exit(f"Incomplete trace {output}: {actual}/{emitted} GPU zones")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .tracy file")
    parser.add_argument("example", choices=["workshop", "benchmark"])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the example")
    args = parser.parse_args()
    capture = shutil.which(os.getenv("TRACY_CAPTURE", "tracy-capture"))
    if not capture or not shutil.which("lsof"):
        parser.error("requires tracy-capture 0.15.0 (or TRACY_CAPTURE=/path/to/it) and lsof")
    benchmark = args.example == "benchmark"
    if benchmark and not shutil.which("tracy-csvexport"):
        parser.error("benchmark capture requires tracy-csvexport 0.15.0")
    output = args.output.absolute()
    if output.suffix != ".tracy" or output.exists() or output.is_symlink():
        parser.error("specify a new .tracy file; existing files are never overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    exe = build(args.example)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(os.environ, ISLEWARD_TRACY_WAIT="1", TRACY_PORT=port)
    with tempfile.TemporaryFile() as log:
        try:
            record([exe, *args.args], env, log if benchmark else None, capture, port, output)
        finally:
            log.seek(0)
            messages = log.read().decode(errors="replace")
            sys.stderr.write(messages)
    if benchmark:
        verify_benchmark(output, messages)
    print(f"Saved {output}", file=sys.stderr)


def record(command, env, log, capture, port, output):
    game = sp.Popen(command, env=env, stderr=log)
    try:
        # A probe TCP connection would disturb Tracy's handshake. Confirm that
        # the listener belongs to our process, not an unrelated local client.
        limit = time.monotonic() + 12
        while sp.call(["lsof", "-a", "-p", str(game.pid), "-iTCP:" + port, "-nP", "-sTCP:LISTEN"],
                      stdout=sp.DEVNULL):
            if game.poll() is not None or time.monotonic() >= limit:
                sys.exit(f"Tracy listener not ready on port {port}")
            time.sleep(0.08)
        sp.run([capture, "-a", "127.0.0.1", "-p", port, "-o", output], check=True, stdout=sys.stderr)
        if game.wait(timeout=30) or not output.is_file() or not output.stat().st_size:
            sys.exit("Example failed or capture is empty")
    finally:
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=5)
            except sp.TimeoutExpired:
                game.kill()
                game.wait()


if __name__ == "__main__":
    main()
