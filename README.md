# Multi-threaded Foundry Local Chat Sample

A minimal Python sample that uses the [Foundry Local Python SDK](https://pypi.org/project/foundry-local-sdk/) to load a single model and run concurrent chat completions from multiple threads against the SDK's built-in web service.

## What it does

1. Initializes `FoundryLocalManager` and registers execution providers.
2. Starts the built-in Foundry Local **web service** (`manager.start_web_service()`).
3. Loads one model (default: `qwen2.5-0.5b`) once, shared across threads.
4. Spawns a `ThreadPoolExecutor` where each worker:
   - Calls `model.get_chat_client()` to obtain an OpenAI-compatible client bound to the local web service.
   - Sends a chat completion request with a prompt from a rotating list.
   - Prints its result and per-request latency.
5. Reports total wall time and average latency, then unloads the model and stops the web service.

Because all threads target the same HTTP endpoint served by a single loaded model, this exercises the SDK's built-in concurrency handling — no per-thread model load, no per-thread native init.

## Requirements

- Python 3.10+
- macOS, Linux, or Windows (this sample was written on macOS)
- Network access on first run to download the model catalog and model weights

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
foundry-local-install                # installs the native Foundry Local Core binaries
```

The `requirements.txt` pulls in:

- `foundry-local-sdk` — the Python SDK and its bundled native core.
- `openai` — used by the `client` role to call the server's OpenAI-compatible endpoint over HTTP.
- `psutil` — used by the built-in memory monitor.

## Run

```bash
python multithreaded_chat.py --threads 4 --requests 8
```

### CLI options

| Flag             | Default          | Description                                                                                     |
|------------------|------------------|-------------------------------------------------------------------------------------------------|
| `--threads`      | `4`              | Number of worker threads in the pool.                                                           |
| `--requests`     | `8`              | Total chat completion requests to dispatch.                                                     |
| `--alias`        | `qwen2.5-7b`     | Model alias to load from the Foundry catalog.                                                   |
| `--mem-interval` | `0.5`            | Seconds between memory samples.                                                                 |
| `--external-proc`| `foundrylocald`… | Substring matched against process name/cmdline to include in memory totals. Repeatable.         |

Example: 8 threads, 32 requests, phi model:

```bash
python multithreaded_chat.py --threads 8 --requests 32 --alias phi-3.5-mini
```

## Sample output

```
Registering execution providers...
Starting Foundry Local web service...
Web service listening on: ['http://127.0.0.1:53412']
Loading qwen2.5-0.5b...
Model loaded. Dispatching concurrent requests.

[T00] ( 0.42s) 'What is the capital of France? Reply briefly.' -> Paris.
[T02] ( 0.48s) 'Tell me a short joke.' -> Why did the scarecrow win an award? ...
...

--- Summary ---
Threads:  4
Requests: 8
Wall time: 1.87s
Avg latency: 0.71s
```

## Notes

- **App data directory.** The sample writes cache/logs to `./.foundry_local_data` in the current working directory. Change the `app_data_dir` argument passed to `Configuration` in `multithreaded_chat.py` if you'd rather use the SDK default (`~/.MultiThreadedChatSample`).
- **Single loaded model.** The model is loaded once; every thread constructs a lightweight `ChatClient` that points to the shared web service URL. Do not call `model.load()` or `model.unload()` from workers.
- **Web service lifecycle.** `start_web_service()` and `stop_web_service()` bracket the run. Concurrency limits are governed by the web service.
- **First run downloads the model.** Subsequent runs use the local cache under `.foundry_local_data/cache/models`.

## Files

- `multithreaded_chat.py` — the sample application. Supports three roles: `standalone` (default), `server`, and `client`.
- `launch_multi.py` — launcher that spawns one server process and N client processes so you can simulate genuine multi-process concurrency against a single loaded model.
- `.foundry_local_data/` — created at runtime; holds the model cache and logs.

## Simulating genuine multi-process concurrency

A single Python process is limited by the GIL and by the fact that the loaded model has one inference session. To exercise real concurrent client behavior against the SDK web service, run one **server** process (which owns the web service + loaded model) and multiple **client** processes (which each connect to that server and hit it with their own thread pool).

### One-shot: use the launcher

```bash
python launch_multi.py --clients 3 --threads 4 --requests 4 \
    --alias qwen2.5-7b --bind-url http://127.0.0.1:55000
```

The launcher:
1. Starts `multithreaded_chat.py --role server --bind-url ...`, waits until it prints the bound URL and `Server ready.`.
2. Spawns `--clients` copies of `multithreaded_chat.py --role client --external-url <url>`, each doing `--threads` × `--requests`.
3. Streams every process's stdout with a `[server]` / `[c0]` / `[c1]` prefix.
4. Waits for all clients to finish, then SIGINTs the server.

### Manual: run server and clients in separate terminals

Terminal 1 (server):
```bash
python multithreaded_chat.py --role server \
    --bind-url http://127.0.0.1:55000 --alias qwen2.5-7b
```
Wait for the line `Server ready.`.

Terminal 2..N (clients):
```bash
python multithreaded_chat.py --role client \
    --external-url http://127.0.0.1:55000 \
    --client-id c0 --threads 4 --requests 4 --alias qwen2.5-7b
```
Run one client per terminal. Each client prints `[c0][T00] ...` etc.

### Notes on roles

- **standalone** (default): starts the web service, loads the model, and sends requests in one process. Best for the simplest end-to-end run.
- **server**: starts the web service, loads the model, and waits for external clients (Ctrl+C or `--server-duration N` to exit). Skips sending requests.
- **client**: skips web service startup and model load; needs `--external-url`. All requests go over HTTP to the server's URL.

Only the server-side process owns the native Foundry Local Core and its `foundrylocald` daemon, so shutdown-time cleanup (`terminate_externals`) only runs there.

## License

MIT — see [LICENSE](LICENSE).
