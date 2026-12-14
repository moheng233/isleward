#!/usr/bin/env python3
"""Record a local Isleward example with the matching Tracy CLI (0.15.0)."""

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import time


def build(example):
    result = sp.run(
        ["cargo", "build", "--locked", "--release", "--features", "tracy",
         "--example", example, "--message-format=json-render-diagnostics"],
        cwd=Path(__file__).resolve().parents[1], check=True, stdout=sp.PIPE, text=True,
    )
    for line in result.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("executable") and msg["target"]["name"] == example:
            return msg["executable"]
    sys.exit(f"Cannot locate the {example} executable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .tracy file")
    parser.add_argument("example", choices=["workshop", "d1_demo"])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments for the example")
    args = parser.parse_args()
    capture = shutil.which(os.getenv("TRACY_CAPTURE", "tracy-capture"))
    if not capture or not shutil.which("lsof"):
        parser.error("requires tracy-capture 0.15.0 (or TRACY_CAPTURE=/path/to/it) and lsof")
    output = args.output.absolute()
    if output.suffix != ".tracy" or output.exists() or output.is_symlink():
        parser.error("specify a new .tracy file; existing files are never overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    exe = build(args.example)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(os.environ, ISLEWARD_TRACY_WAIT="1", TRACY_PORT=port)
    game = sp.Popen([exe, *args.args], env=env)
    try:
        # A probe TCP connection would disturb Tracy's handshake. Confirm that
        # the listener belongs to our process, not an unrelated local client.
        limit = time.monotonic() + 12
        while sp.call(["lsof", "-a", "-p", str(game.pid), "-iTCP:" + port, "-nP", "-sTCP:LISTEN"],
                      stdout=sp.DEVNULL):
            if game.poll() is not None or time.monotonic() >= limit:
                sys.exit(f"Tracy listener not ready on port {port}")
            time.sleep(0.08)
        sp.run([capture, "-a", "127.0.0.1", "-p", port, "-o", output], check=True)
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
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
