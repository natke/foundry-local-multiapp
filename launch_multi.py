#!/usr/bin/env python3
"""Launcher: spawn one Foundry Local server process + N client processes.

The server process starts the SDK web service and loads the model.
Once its bound URL is printed to stdout, N client subprocesses are launched
that connect to that URL and each fire `--requests` requests across
`--threads` worker threads. Client stdout/stderr streams to this launcher.

Example:
    python launch_multi.py --clients 3 --threads 4 --requests 4 \
        --alias qwen2.5-7b --bind-url http://127.0.0.1:55000
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Import PROMPTS from the app so the launcher can partition them without repeats.
sys.path.insert(0, str(Path(__file__).parent))
from multithreaded_chat import PROMPTS  # noqa: E402

SCRIPT = Path(__file__).parent / "multithreaded_chat.py"

URL_MARKER = re.compile(r"\[FL-WEB-SERVICE\]\s+(\S+)")


def stream_output(proc: subprocess.Popen, label: str, holder: dict, mirror=None) -> None:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        print(f"[{label}] {line}", flush=True)
        if mirror is not None:
            mirror.write(line + "\n")
            mirror.flush()
        m = URL_MARKER.search(line)
        if m and "url" not in holder:
            url = m.group(1)
            url = url.strip("[]'\" ,")
            holder["url"] = url
        if "Server ready." in line:
            holder["ready"] = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1, help="threads per client")
    parser.add_argument("--requests", type=int, default=4, help="requests per client")
    parser.add_argument("--alias", default="qwen2.5-7b")
    parser.add_argument(
        "--bind-url",
        default="http://127.0.0.1:55000",
        help="URL the server binds to and clients connect to.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for the server to report its URL and load the model.",
    )
    args = parser.parse_args()

    total_requests = args.clients * args.requests
    if total_requests > len(PROMPTS):
        print(
            f"ERROR: --clients ({args.clients}) * --requests ({args.requests}) = "
            f"{total_requests} exceeds the {len(PROMPTS)} available prompts. "
            "Either lower one of them or add more prompts to PROMPTS in "
            "multithreaded_chat.py so no prompt is repeated across clients.",
            file=sys.stderr,
        )
        sys.exit(2)

    python = sys.executable

    server_log_path = Path(__file__).parent / "server.log"
    server_log = open(server_log_path, "w")

    server_cmd = [
        python, str(SCRIPT),
        "--role", "server",
        "--bind-url", args.bind_url,
        "--alias", args.alias,
    ]

    print(f"Launching server: {' '.join(server_cmd)}", flush=True)
    print(f"Server output is mirrored to {server_log_path}", flush=True)
    server = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    url_holder: dict = {}
    server_thread = threading.Thread(
        target=stream_output, args=(server, "server", url_holder, server_log), daemon=True
    )
    server_thread.start()

    # Wait for server to advertise its URL AND finish loading the model.
    deadline = time.time() + args.startup_timeout
    while time.time() < deadline:
        if url_holder.get("url") and url_holder.get("ready"):
            break
        if server.poll() is not None:
            print("Server exited before it was ready.", file=sys.stderr)
            sys.exit(1)
        time.sleep(0.5)
    else:
        print("Timed out waiting for server to become ready.", file=sys.stderr)
        server.terminate()
        sys.exit(1)

    url = url_holder["url"]
    print(f"\nServer ready. Connecting {args.clients} clients to {url}\n", flush=True)

    # Launch clients.
    clients: list[subprocess.Popen] = []
    client_threads: list[threading.Thread] = []
    for i in range(args.clients):
        cid = f"app{i + 1}"
        cmd = [
            python, str(SCRIPT),
            "--role", "client",
            "--external-url", url,
            "--client-id", cid,
            "--alias", args.alias,
            "--threads", str(args.threads),
            "--requests", str(args.requests),
            "--prompt-offset", str(i * args.requests),
        ]
        print(f"Launching client {cid}: {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        clients.append(p)
        t = threading.Thread(target=stream_output, args=(p, cid, {}), daemon=True)
        t.start()
        client_threads.append(t)

    overall = time.time()
    exit_codes = [p.wait() for p in clients]
    for t in client_threads:
        t.join(timeout=5.0)
    total = time.time() - overall
    print(f"\nAll clients finished in {total:.2f}s (exit codes: {exit_codes})", flush=True)

    # Shut down the server.
    print("Shutting down server (SIGINT)...", flush=True)
    try:
        server.send_signal(signal.SIGINT)
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.terminate()
        server.wait(timeout=10)
    server_thread.join(timeout=5.0)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
