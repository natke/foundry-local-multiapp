# Multi-App / Multi-Threaded Foundry Local Chat Sample

A Python sample that uses the [Foundry Local Python SDK](https://pypi.org/project/foundry-local-sdk/) to load a single model into a Foundry Local **web service** and hammer it with concurrent chat completions — either from multiple threads in one process, or from multiple client processes (simulating multiple apps sharing the same local model server).

## What it does

The sample has three roles, selected with `--role`:

- **`standalone`** (default) — starts the web service, loads the model, and dispatches all requests from a single process using a `ThreadPoolExecutor`.
- **`server`** — starts the web service, loads the model, then waits for external clients. Runs no requests itself.
- **`client`** — skips web service startup and model load. Connects to an existing server's OpenAI-compatible `/v1` endpoint over HTTP and dispatches requests from its own thread pool.

A companion launcher, `launch_multi.py`, spawns one `server` process and N `client` subprocesses so you can watch several independent "apps" share a single loaded model.

Each request is streamed, so the sample reports four separate timings per request:

- **queue wait** — time the future sat in the `ThreadPoolExecutor` before a worker picked it up (pure client-side scheduling).
- **server wait** — time from HTTP request sent to first response byte (server-side queuing + prompt processing / TTFB).
- **generation** — time from first byte to end of stream (token generation).
- **total** — the three summed.

A built-in `MemoryMonitor` (psutil) samples the loaded-model process's RSS at fixed intervals and prints peak / checkpoint values in the summary.

## Requirements

- Python 3.10+
- macOS, Linux, or Windows (this sample was developed on macOS)
- Network access on first run to download the model catalog and weights

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
foundry-local-install                # installs the native Foundry Local Core binaries
```

`requirements.txt` pulls in:

- `foundry-local-sdk` — the Python SDK and its bundled native core.
- `openai` — used by the `client` role to call the server's OpenAI-compatible endpoint over HTTP.
- `psutil` — used by the memory monitor.

## Quick start (single process, multi-threaded)

```bash
python multithreaded_chat.py --threads 4 --requests 8
```

This starts the web service, loads `qwen2.5-7b`, dispatches 8 prompts across 4 threads, prints per-request timings, and cleans up.

## Multi-app: server + N clients

This is the mode that shows several independent processes sharing one loaded model.

### Use the launcher (recommended)

```bash
python launch_multi.py --clients 3 --requests 4 \
    --alias qwen2.5-7b --bind-url http://127.0.0.1:55000
```

The launcher:

1. Starts `multithreaded_chat.py --role server --bind-url ...`, waits for the bound URL line and `Server ready.`.
2. Spawns `--clients` copies of `multithreaded_chat.py --role client --external-url <url>`, each doing `--threads` × `--requests` requests.
3. Streams every process's stdout with a `[app1]`, `[app2]`, ... prefix (the server is prefixed `[server]`).
4. Guarantees no prompt is repeated across clients by assigning each client its own prompt slice (`--prompt-offset i * requests`). The launcher errors out if `clients * requests > len(PROMPTS)`.
5. Mirrors the server's stdout to `./server.log` so you can inspect memory samples after the run.
6. Waits for all clients to finish, then SIGINTs the server.

Launcher flags:

| Flag             | Default          | Description                                                                 |
|------------------|------------------|-----------------------------------------------------------------------------|
| `--clients`      | `2`              | Number of client subprocesses (each becomes `app1`, `app2`, ...).           |
| `--threads`      | `1`              | Threads per client.                                                         |
| `--requests`     | `4`              | Requests per client.                                                        |
| `--alias`        | `qwen2.5-7b`     | Model alias, shared by server and clients.                                  |
| `--bind-url`     | (auto ephemeral) | Bind URL for the server. Clients use whatever the server prints.            |

### Manual: run server and clients in separate terminals

Terminal 1 (server):
```bash
python multithreaded_chat.py --role server \
    --bind-url http://127.0.0.1:55000 --alias qwen2.5-7b
```
Wait for `Server ready.`.

Terminal 2..N (clients):
```bash
python multithreaded_chat.py --role client \
    --external-url http://127.0.0.1:55000 \
    --client-id app1 --threads 1 --requests 4 \
    --prompt-offset 0 --alias qwen2.5-7b
```
Give each client a unique `--client-id` and a non-overlapping `--prompt-offset` (e.g. `0`, `4`, `8`, ...) so prompts don't repeat.

## CLI reference (`multithreaded_chat.py`)

| Flag                | Default                      | Description                                                                  |
|---------------------|------------------------------|------------------------------------------------------------------------------|
| `--role`            | `standalone`                 | One of `standalone`, `server`, `client`.                                     |
| `--threads`         | `4`                          | Worker threads (standalone / client).                                        |
| `--requests`        | `8`                          | Total requests to dispatch (standalone / client).                            |
| `--alias`           | `qwen2.5-7b`                 | Model alias to load.                                                         |
| `--bind-url`        | *(auto)*                     | Server bind URL, e.g. `http://127.0.0.1:55000` (server / standalone).        |
| `--external-url`    | —                            | URL of an existing server (client only, required).                           |
| `--client-id`       | *(auto)*                     | Label used in per-request log lines (client / standalone).                   |
| `--server-duration` | `0` (run until Ctrl+C)       | Seconds before the server auto-shuts-down (server only).                     |
| `--prompt-offset`   | `0`                          | Starting index into the shared `PROMPTS` list.                               |
| `--prompt-seed`     | *(none)*                     | If set, shuffle `PROMPTS` with this seed before slicing.                     |
| `--mem-interval`    | `0.5`                        | Seconds between memory samples.                                              |
| `--mem-top-n`       | `5`                          | Show top N processes by RSS in the summary.                                  |
| `--external-proc`   | `foundrylocald`, ...         | Extra process-name substrings to include in memory totals (repeatable).      |

## Sample output

Standalone (`--threads 4 --requests 8`):

```
Registering execution providers...
Starting Foundry Local web service...
Web service listening on: ['http://127.0.0.1:53412']
Loading qwen2.5-7b...
[app1] Dispatching 8 requests across 4 threads.

[app1][T00] prompt: You are a technical writer. Explain how modern operating systems ...
[app1][T00] reply : In a modern operating system, threads are scheduled across multiple CPU cores ... (224 words, queue wait 0.00s, server wait 4.83s, generation 15.72s, total 20.55s)
...

--- Summary [app1] ---
Threads:  4
Requests: 8
Wall time: 42.13s
Queue wait   (s): min=0.00  avg=6.42  max=13.10
Server wait  (s): min=4.83  avg=8.90  max=14.02
Generation   (s): min=12.44 avg=15.31 max=18.02
Request time (s): min=17.27 avg=24.21 max=30.10

[memory]  model process (pid=94999): peak = 6142.3 MB
```

Launcher (`--clients 3 --requests 4`):

```
[server]  Server ready. Waiting for external client requests.
[app1] Dispatching 4 requests across 1 threads.
[app2] Dispatching 4 requests across 1 threads.
[app3] Dispatching 4 requests across 1 threads.
[app1][T00] prompt: You are a technical writer ...
[app2][T00] prompt: Write a Python function ...
[app3][T00] prompt: Draft a friendly 200-word ...
[server]       pid=94999  rss=  5123.6 MB  Python
...
```

## How the roles talk to each other

- The SDK's `Configuration.web.external_url` only proxies **load / unload / list_loaded** over HTTP — `model.get_chat_client()` always uses the local process's ctypes FFI. That means a `client` role process can't use `ChatClient` for inference: it has no locally loaded model.
- To make multi-process concurrency actually work, the `client` role bypasses the SDK for inference and uses the `openai` package directly against `<server>/v1/chat/completions`, passing the exact variant id served by the server (`model._selected_variant.id`).
- The `server` role owns the loaded model (weights live in the server's Python process, since `CoreInterop` loads the native library via ctypes). Only the server-side process runs shutdown-time `terminate_externals`.

## Notes

- **App data directory.** The sample writes cache/logs to `./.foundry_local_data` in the current working directory. Change `app_data_dir` in `multithreaded_chat.py` if you'd rather use the SDK default.
- **Single loaded model.** The model is loaded once; every thread and every client shares the same web service and inference session. Do not call `model.load()` or `model.unload()` from workers.
- **Concurrency reality.** HTTP dispatch is genuinely concurrent, but ORT-GenAI serializes generation on the shared session — so with N in-flight requests you generally see total throughput stay roughly constant and per-request latency scale with N.
- **First run downloads the model.** Subsequent runs use the local cache under `.foundry_local_data/cache/models`.
- **Forced exit.** After cleanup the sample calls `os._exit(0)` because streaming through the native runtime can leave ctypes-owned threads that block a clean Python shutdown.

## Files

- `multithreaded_chat.py` — the sample application (all three roles).
- `launch_multi.py` — launcher that spawns one server + N clients.
- `requirements.txt` — Python dependencies.
- `.foundry_local_data/` — created at runtime; holds the model cache and logs.
- `server.log` — created by the launcher; captured stdout of the server process.

## License

MIT — see [LICENSE](LICENSE).
