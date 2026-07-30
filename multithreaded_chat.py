#!/usr/bin/env python3
"""Multi-threaded chat inference using the Foundry Local Python SDK.

The SDK's built-in web service is started once, a single model is loaded,
and N worker threads concurrently send chat completions through the
OpenAI-compatible HTTP endpoint exposed by the web service.

A background MemoryMonitor samples RSS of the Python process and all child
processes (the Foundry Local Core web service runs as a child), records
peak usage, and prints a summary at the end.
"""

import argparse
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import psutil
from openai import OpenAI

from foundry_local_sdk import Configuration, FoundryLocalManager

MODEL_ALIAS = "qwen2.5-7b"

PROMPTS = [
    (
        "You are a technical writer. In roughly 200 words, explain how a modern "
        "operating system schedules threads across multiple CPU cores. Cover "
        "preemption, time slices, priority, and how blocking I/O affects "
        "scheduling. Use plain language a junior developer could follow, and "
        "end with a one-sentence takeaway."
    ),
    (
        "Summarize the plot of Homer's Odyssey in about 250 words. Mention "
        "Odysseus's departure from Troy, the encounters with the Cyclops, "
        "Circe, the Sirens, Scylla and Charybdis, his time with Calypso, and "
        "his eventual return to Ithaca. Close with one sentence on why the "
        "story has endured."
    ),
    (
        "Write a detailed, step-by-step recipe for a classic French onion soup "
        "that serves four people. Include ingredient quantities, prep steps, "
        "how to properly caramelize the onions (with timing), the broth, the "
        "bread and cheese topping, and how to broil it. Aim for around 300 "
        "words."
    ),
    (
        "Explain, in about 250 words, the difference between HTTP/1.1, HTTP/2, "
        "and HTTP/3. Talk about connection reuse, multiplexing, head-of-line "
        "blocking, and the move from TCP to QUIC. Give one concrete example of "
        "a workload that benefits from HTTP/3 over HTTP/2."
    ),
    (
        "You are a travel guide. Write a 250-word description of a first-time "
        "visitor's ideal three-day itinerary in Kyoto, Japan. Include specific "
        "temples, neighborhoods, food to try, and transit tips. Assume the "
        "traveler speaks no Japanese and is visiting in late autumn."
    ),
    (
        "Describe how photosynthesis works in about 220 words. Cover the light-"
        "dependent reactions, the Calvin cycle, the role of chlorophyll, and "
        "the inputs and outputs of the overall process. End with why "
        "photosynthesis matters for the global carbon cycle."
    ),
    (
        "Write a short story of about 300 words in which a lighthouse keeper "
        "on a remote island discovers a message in a bottle that appears to be "
        "written in their own handwriting, dated fifty years in the future. "
        "The tone should be quietly eerie, not violent. End on an ambiguous "
        "note."
    ),
    (
        "Explain, in approximately 250 words, what a Kalman filter is and how "
        "it is used to fuse noisy sensor measurements over time. Describe the "
        "predict and update steps, the role of the state covariance matrix, "
        "and give one concrete real-world application such as GPS + IMU "
        "fusion in a drone."
    ),
    (
        "In about 250 words, explain how a modern lithium-ion battery works. "
        "Cover the anode, cathode, electrolyte, and separator; the movement of "
        "lithium ions during charge and discharge; and why repeated cycling "
        "eventually degrades capacity. End with one sentence on what solid- "
        "state batteries change."
    ),
    (
        "Summarize the plot of Mary Shelley's Frankenstein in about 250 words. "
        "Include Victor Frankenstein's ambition, the creation of the creature, "
        "the creature's rejection, the resulting tragedies, and the Arctic "
        "chase. Close with one sentence on the novel's central theme."
    ),
    (
        "Write a step-by-step recipe for a classic Neapolitan pizza margherita "
        "for four people. Include ingredient quantities for the dough, sauce, "
        "and topping; dough proofing time; how to stretch the base; correct "
        "oven temperature; and how to tell when it is done. Aim for around 300 "
        "words."
    ),
    (
        "In about 250 words, explain the difference between SQL and NoSQL "
        "databases. Cover schema, consistency guarantees, scaling models, and "
        "typical query patterns. Give one workload that fits each category well "
        "and one where the choice would be a mistake."
    ),
    (
        "You are a travel guide. Write a 250-word three-day itinerary for a "
        "first-time visitor to Lisbon, Portugal in spring. Include specific "
        "neighborhoods, viewpoints, foods to try, day trips, and transit tips. "
        "Assume the traveler speaks English only."
    ),
    (
        "Describe how vaccines train the immune system in about 220 words. "
        "Cover antigens, B and T cells, memory cells, and the difference "
        "between mRNA and traditional vaccines. End with one sentence on why "
        "boosters are sometimes needed."
    ),
    (
        "Write a short story of about 300 words in which an archaeologist "
        "excavating a desert ruin uncovers a stone tablet inscribed in what "
        "looks like their own future field notes. The tone should be quietly "
        "unsettling. End on an ambiguous note."
    ),
    (
        "Explain, in approximately 250 words, what a Bloom filter is and how it "
        "is used to test set membership with false positives but no false "
        "negatives. Cover the bit array, multiple hash functions, and the "
        "tradeoff between size and false-positive rate. Give one concrete "
        "example, such as a CDN cache checking whether an object exists."
    ),
    (
        "In about 250 words, explain how modern GPUs achieve massive "
        "parallelism. Cover streaming multiprocessors, warps or wavefronts, "
        "SIMD execution, memory hierarchies, and why branch divergence hurts "
        "performance. End with one sentence on why GPUs are well suited to "
        "matrix math."
    ),
    (
        "Summarize the plot of George Orwell's 1984 in about 250 words. Include "
        "the setting of Oceania, Winston Smith's job at the Ministry of Truth, "
        "his affair with Julia, the Brotherhood, Room 101, and the final "
        "betrayal. Close with one sentence on the novel's warning."
    ),
    (
        "Write a step-by-step recipe for classic beef bourguignon that serves "
        "six people. Include ingredient quantities, prep, browning the meat, "
        "the wine and stock reduction, the pearl onions and mushrooms, and "
        "total cooking time. Aim for around 300 words."
    ),
    (
        "In about 250 words, explain the difference between TCP and UDP. Cover "
        "connection setup, reliability, ordering, congestion control, and "
        "latency. Give one workload that fits each protocol well and one where "
        "the choice would be a mistake."
    ),
    (
        "You are a travel guide. Write a 250-word three-day itinerary for a "
        "first-time visitor to Reykjavik, Iceland in winter. Include specific "
        "neighborhoods, geothermal sites, food to try, an aurora-viewing "
        "recommendation, and transit tips. Assume the traveler speaks English "
        "only."
    ),
    (
        "Describe how CRISPR-Cas9 gene editing works in about 220 words. Cover "
        "the guide RNA, the Cas9 nuclease, target recognition, the double- "
        "strand break, and the cell's repair pathways. End with one sentence on "
        "a current medical application."
    ),
    (
        "Write a short story of about 300 words in which a night-shift subway "
        "operator on the last run of the evening realizes the same passenger is "
        "sitting in the same seat every night, no matter which line they drive. "
        "The tone should be quietly eerie. End on an ambiguous note."
    ),
    (
        "Explain, in approximately 250 words, what a Merkle tree is and how it "
        "is used to verify data integrity efficiently. Cover the leaf hashing, "
        "pairwise combining, and root hash. Give one concrete example, such as "
        "verifying inclusion of a transaction in a blockchain block."
    ),
    (
        "In about 250 words, explain how a modern jet engine (a high-bypass "
        "turbofan) produces thrust. Cover the fan, compressor stages, "
        "combustion chamber, turbine, and bypass ratio. End with one sentence "
        "on why high-bypass designs are more fuel-efficient at cruise."
    ),
    (
        "Summarize the plot of Fyodor Dostoevsky's Crime and Punishment in "
        "about 250 words. Include Raskolnikov's theory, the murder, his "
        "psychological unraveling, the roles of Sonia and Porfiry, and the "
        "eventual confession. Close with one sentence on the novel's moral."
    ),
    (
        "Write a step-by-step recipe for a classic Thai green curry with "
        "chicken that serves four people. Include ingredient quantities, prep, "
        "making or using paste, the coconut milk technique, vegetables, and "
        "total cooking time. Aim for around 300 words."
    ),
    (
        "In about 250 words, explain the difference between symmetric and "
        "asymmetric cryptography. Cover key material, typical algorithms, "
        "performance, and how they are usually combined in TLS. Give one "
        "workload that fits each and one where the wrong choice would be a "
        "mistake."
    ),
    (
        "You are a travel guide. Write a 250-word three-day itinerary for a "
        "first-time visitor to Cape Town, South Africa in summer. Include "
        "specific neighborhoods, Table Mountain, the Cape Peninsula, food, and "
        "transit tips. Assume the traveler speaks English only."
    ),
    (
        "Describe how plate tectonics reshapes Earth's surface in about 220 "
        "words. Cover the lithosphere and asthenosphere, divergent, convergent, "
        "and transform boundaries, and mantle convection. End with one sentence "
        "on why plate tectonics is central to earthquakes and volcanoes."
    ),
    (
        "Write a short story of about 300 words in which a solitary "
        "cartographer, updating a rarely-used forest trail map, keeps finding a "
        "small clearing that appears on their sketches but never in the same "
        "place twice. The tone should be quietly unsettling. End on an "
        "ambiguous note."
    ),
    (
        "Explain, in approximately 250 words, what a consensus algorithm like "
        "Raft is and why distributed systems need one. Cover leader election, "
        "log replication, and how safety is preserved under network partitions. "
        "Give one concrete example, such as a replicated key-value store."
    ),
    (
        "In about 250 words, explain how MRI scanners produce images of the "
        "human body. Cover the strong magnetic field, radiofrequency pulses, "
        "proton relaxation times (T1 and T2), and how spatial encoding produces "
        "slices. End with one sentence on why MRI is preferred over CT for soft "
        "tissue."
    ),
    (
        "Summarize the plot of Herman Melville's Moby-Dick in about 250 words. "
        "Include Ishmael's narration, the Pequod's voyage, Captain Ahab's "
        "obsession with the white whale, the crew, and the final confrontation. "
        "Close with one sentence on the novel's central theme."
    ),
    (
        "Write a step-by-step recipe for classic Italian tiramisu that serves "
        "eight people. Include ingredient quantities, prep, assembling the "
        "mascarpone-egg mixture, dipping the ladyfingers, chilling time, and "
        "dusting. Aim for around 300 words."
    ),
    (
        "In about 250 words, explain the difference between processes and "
        "threads. Cover address space, scheduling unit, shared vs private "
        "resources, context switching cost, and inter-process communication. "
        "Give one workload that fits each well and one where the wrong choice "
        "would be a mistake."
    ),
    (
        "You are a travel guide. Write a 250-word three-day itinerary for a "
        "first-time visitor to Buenos Aires, Argentina in autumn. Include "
        "specific neighborhoods, tango, food, day trips, and transit tips. "
        "Assume the traveler speaks English only."
    ),
    (
        "Describe how ocean currents transport heat around the planet in about "
        "220 words. Cover surface currents driven by wind, deep currents driven "
        "by density (thermohaline circulation), the Gulf Stream, and their role "
        "in regional climate. End with one sentence on why weakening of these "
        "currents concerns climate scientists."
    ),
    (
        "Write a short story of about 300 words in which the last-remaining "
        "operator of an old analog radio station begins receiving nightly "
        "broadcasts from what sounds like their own younger voice, reading the "
        "news from decades ago. The tone should be quietly unsettling. End on "
        "an ambiguous note."
    ),
    (
        "Explain, in approximately 250 words, what a compiler's optimizing "
        "middle-end does. Cover intermediate representations, common "
        "optimizations like inlining, dead code elimination, and loop "
        "unrolling, and the tradeoff with compile time. Give one concrete "
        "example, such as constant folding turning a small arithmetic "
        "expression into a simpler one."
    ),
]


def worker(
    thread_id: int,
    complete_chat,
    prompt: str,
    submit_time: float,
    label: str = "",
) -> tuple[int, str, float, float, float, float]:
    """Run one chat completion. `complete_chat(prompt) -> (content, ttfb, generation)`."""
    dispatch_time = time.perf_counter()
    queue_wait = dispatch_time - submit_time
    content, ttfb, gen_seconds = complete_chat(prompt)
    content = content.strip()
    words = len(content.split())
    prompt_preview = prompt.replace("\n", " ")[:80]
    response_preview = content.replace("\n", " ")[:80]
    prefix = f"[{label}]" if label else ""
    print(
        f"{prefix}[T{thread_id:02d}] prompt: {prompt_preview}...\n"
        f"{prefix}[T{thread_id:02d}] reply : {response_preview}... "
        f"({words} words, "
        f"queue wait {queue_wait:.2f}s, "
        f"server wait {ttfb:.2f}s, "
        f"generation {gen_seconds:.2f}s, "
        f"total {queue_wait + ttfb + gen_seconds:.2f}s)"
    )
    return thread_id, content, ttfb + gen_seconds, queue_wait, ttfb, gen_seconds


@dataclass
class MemorySample:
    timestamp: float
    total_mb: float
    process_mb: float
    children_mb: float
    external_mb: float
    num_children: int
    num_external: int
    external_detail: list[tuple[int, str, float]] = field(default_factory=list)


class MemoryMonitor:
    """Background sampler for the current process tree's RSS plus named external processes.

    Samples every `interval` seconds in a daemon thread. Tracks peak total RSS
    (this process + all descendants + any matching external processes such as
    the `foundrylocald` daemon) and lets callers mark labeled checkpoints
    (e.g. 'after_load', 'after_requests') that are printed in the summary.

    `external_patterns` are matched case-insensitively against each process's
    name and its full command line, so both `foundrylocald` and the .NET
    web service host process show up.
    """

    def __init__(
        self,
        interval: float = 0.5,
        external_patterns: tuple[str, ...] = (
            "foundrylocald",
            "foundry.local",
            "foundrylocal",
            "onnxruntime",
            "onnx_runtime",
        ),
        top_n: int = 0,
    ):
        self.interval = interval
        self.external_patterns = tuple(p.lower() for p in external_patterns)
        self.top_n = top_n
        self._proc = psutil.Process(os.getpid())
        self._own_pids = {self._proc.pid}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.samples: list[MemorySample] = []
        self.checkpoints: list[tuple[str, MemorySample]] = []
        self.peak: MemorySample | None = None

    def _matches_external(self, p: psutil.Process) -> bool:
        try:
            name = (p.name() or "").lower()
            if any(pat in name for pat in self.external_patterns):
                return True
            cmdline = " ".join(p.cmdline()).lower()
            return any(pat in cmdline for pat in self.external_patterns)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def _sample(self) -> MemorySample:
        proc_mb = self._proc.memory_info().rss / (1024 * 1024)

        child_pids: set[int] = set()
        children_mb = 0.0
        for child in self._proc.children(recursive=True):
            try:
                children_mb += child.memory_info().rss / (1024 * 1024)
                child_pids.add(child.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        seen_pids = self._own_pids | child_pids
        external_mb = 0.0
        external_detail: list[tuple[int, str, float]] = []
        for p in psutil.process_iter(attrs=["pid", "name"]):
            if p.pid in seen_pids:
                continue
            if not self._matches_external(p):
                continue
            try:
                rss = p.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            external_mb += rss
            external_detail.append((p.pid, p.info["name"] or "?", rss))

        return MemorySample(
            timestamp=time.time(),
            total_mb=proc_mb + children_mb + external_mb,
            process_mb=proc_mb,
            children_mb=children_mb,
            external_mb=external_mb,
            num_children=len(child_pids),
            num_external=len(external_detail),
            external_detail=external_detail,
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            s = self._sample()
            with self._lock:
                self.samples.append(s)
                if self.peak is None or s.total_mb > self.peak.total_mb:
                    self.peak = s
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="mem-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval)

    def checkpoint(self, label: str) -> MemorySample:
        s = self._sample()
        with self._lock:
            self.samples.append(s)
            if self.peak is None or s.total_mb > self.peak.total_mb:
                self.peak = s
            self.checkpoints.append((label, s))
        print(
            f"  [mem @ {label:<16}] model process (pid={self._proc.pid}): "
            f"{s.process_mb:7.1f} MB",
            flush=True,
        )
        return s

    def _print_top_processes(self, n: int) -> None:
        rows: list[tuple[int, str, float]] = []
        for p in psutil.process_iter(attrs=["pid", "name"]):
            try:
                rss = p.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rows.append((p.pid, p.info["name"] or "?", rss))
        rows.sort(key=lambda r: r[2], reverse=True)
        print(f"    top {n} processes by RSS:")
        for pid, name, rss in rows[:n]:
            print(f"      pid={pid:<6} rss={rss:8.1f} MB  {name}")

    def find_externals(self) -> list[psutil.Process]:
        procs: list[psutil.Process] = []
        for p in psutil.process_iter(attrs=["pid", "name"]):
            if p.pid in self._own_pids:
                continue
            if self._matches_external(p):
                procs.append(p)
        return procs

    def terminate_externals(self, timeout: float = 5.0) -> list[tuple[int, str, str]]:
        """Terminate matching external processes; SIGKILL survivors after `timeout`.

        Returns a list of (pid, name, status) tuples describing what happened.
        """
        results: list[tuple[int, str, str]] = []
        targets = self.find_externals()
        for p in targets:
            try:
                name = p.name()
                p.terminate()
                results.append((p.pid, name, "terminated"))
            except psutil.NoSuchProcess:
                results.append((p.pid, "?", "already-gone"))
            except psutil.AccessDenied:
                results.append((p.pid, "?", "access-denied"))
        if targets:
            gone, alive = psutil.wait_procs(targets, timeout=timeout)
            for p in alive:
                try:
                    p.kill()
                    results.append((p.pid, p.name(), "killed"))
                except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                    results.append((p.pid, "?", f"kill-failed:{type(e).__name__}"))
        return results

    def summary(self) -> str:
        if not self.samples:
            return "No memory samples collected."
        lines = [f"Memory usage (model process pid={self._proc.pid}):"]
        for label, s in self.checkpoints:
            lines.append(f"  {label:<20} {s.process_mb:7.1f} MB")
        if self.peak is not None:
            lines.append(f"  {'PEAK':<20} {self.peak.process_mb:7.1f} MB")
        lines.append(f"  samples collected:   {len(self.samples)}")
        return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--role",
        choices=("standalone", "server", "client"),
        default="standalone",
        help=(
            "standalone (default): start web service + load model + send requests in one process. "
            "server: start web service + load model, then wait for external clients. "
            "client: connect to an existing web service via --external-url and send requests."
        ),
    )
    parser.add_argument(
        "--external-url",
        default=None,
        help="URL of an already-running Foundry Local web service (required for --role client).",
    )
    parser.add_argument(
        "--bind-url",
        default=None,
        help="URL to bind the web service to when --role server (e.g. http://127.0.0.1:55000).",
    )
    parser.add_argument(
        "--server-duration",
        type=float,
        default=0.0,
        help="Seconds to keep the server alive (0 = until Ctrl+C). Only used with --role server.",
    )
    parser.add_argument(
        "--client-id",
        default=None,
        help="Optional label prefixed to per-request output lines (useful when running many clients).",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--alias", default=MODEL_ALIAS)
    parser.add_argument(
        "--mem-interval",
        type=float,
        default=0.5,
        help="Seconds between memory samples (default: 0.5).",
    )
    parser.add_argument(
        "--external-proc",
        action="append",
        default=None,
        help=(
            "Substring (case-insensitive) matched against process name/cmdline "
            "for external processes to include in memory monitoring. "
            "May be given multiple times. "
            "Default: foundrylocald, foundry.local, foundrylocal."
        ),
    )
    parser.add_argument(
        "--mem-top-n",
        type=int,
        default=0,
        help="At each memory checkpoint, print the N processes with the largest RSS on the system. 0 disables (default).",
    )
    parser.add_argument(
        "--prompt-seed",
        type=int,
        default=None,
        help="If set, shuffle the prompt list with this seed before dispatching. Give each client a different seed to guarantee different prompt orders.",
    )
    parser.add_argument(
        "--prompt-offset",
        type=int,
        default=0,
        help="Starting index into the (possibly shuffled) prompt list. Rotates via modulo.",
    )
    args = parser.parse_args()

    if args.role == "client" and not args.external_url:
        raise SystemExit("--role client requires --external-url")

    monitor_kwargs = {"interval": args.mem_interval, "top_n": args.mem_top_n}
    if args.external_proc:
        monitor_kwargs["external_patterns"] = tuple(args.external_proc)
    monitor = MemoryMonitor(**monitor_kwargs)
    monitor.start()
    monitor.checkpoint("startup")

    label = args.client_id or args.role

    app_data_dir = os.path.join(os.getcwd(), ".foundry_local_data")
    os.makedirs(app_data_dir, exist_ok=True)

    web_cfg = None
    if args.role == "server" and args.bind_url:
        web_cfg = Configuration.WebService(urls=args.bind_url)
    elif args.role == "client":
        web_cfg = Configuration.WebService(external_url=args.external_url)

    config = Configuration(
        app_name="MultiThreadedChatSample",
        app_data_dir=app_data_dir,
        web=web_cfg,
    )
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    if args.role != "client":
        print("Registering execution providers...")
        manager.download_and_register_eps()

        print("Starting Foundry Local web service...")
        manager.start_web_service()
        print(f"[FL-WEB-SERVICE] {manager.urls}", flush=True)
        monitor.checkpoint("after_web_start")
    else:
        monitor.checkpoint("after_client_connect")

    model = manager.catalog.get_model(args.alias)
    if model is None:
        raise SystemExit(f"Model alias '{args.alias}' not found in catalog.")

    if args.role != "client":
        if not model.is_cached:
            print(f"Downloading {model.alias}...")
            model.download(progress_callback=lambda pct: print(f"  {pct:5.1f}%", end="\r"))
            print()

        print(f"Loading {model.alias}...")
        model.load()
        monitor.checkpoint("after_model_load")
        print("Model loaded.")

    # Build a role-appropriate `complete_chat(prompt) -> (content, ttfb, gen_seconds)` callable.
    # `ttfb` is time from HTTP request sent to first response byte (server-side wait).
    # `gen_seconds` is time from first response byte to end of stream (token generation).
    if args.role == "client":
        base_url = args.external_url.rstrip("/") + "/v1"
        openai_client = OpenAI(base_url=base_url, api_key="not-needed")
        model_id = model._selected_variant.id  # noqa: SLF001

        def complete_chat(prompt: str) -> tuple[str, float, float]:
            start = time.perf_counter()
            stream = openai_client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            chunks: list[str] = []
            ttfb = None
            for chunk in stream:
                if ttfb is None:
                    ttfb = time.perf_counter() - start
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    chunks.append(delta)
            end = time.perf_counter()
            if ttfb is None:
                ttfb = end - start
            gen_seconds = (end - start) - ttfb
            return "".join(chunks), ttfb, gen_seconds
    else:
        def complete_chat(prompt: str) -> tuple[str, float, float]:
            chat_client = model.get_chat_client()
            start = time.perf_counter()
            chunks: list[str] = []
            ttfb = None
            for chunk in chat_client.complete_streaming_chat(
                [{"role": "user", "content": prompt}]
            ):
                if ttfb is None:
                    ttfb = time.perf_counter() - start
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            end = time.perf_counter()
            if ttfb is None:
                ttfb = end - start
            gen_seconds = (end - start) - ttfb
            return "".join(chunks), ttfb, gen_seconds

    try:
        if args.role == "server":
            print("Server ready. Waiting for external client requests.")
            if args.server_duration > 0:
                print(f"Auto-shutdown in {args.server_duration:.1f}s.")
                time.sleep(args.server_duration)
            else:
                print("Press Ctrl+C to shut down.")
                try:
                    while True:
                        time.sleep(1.0)
                except KeyboardInterrupt:
                    print("\nShutdown requested.")
            monitor.checkpoint("server_shutdown")
        else:
            print(f"[{label}] Dispatching {args.requests} requests across {args.threads} threads.\n")
            overall = time.time()
            prompts = list(PROMPTS)
            if args.prompt_seed is not None:
                rng = random.Random(args.prompt_seed)
                rng.shuffle(prompts)
            if args.prompt_offset + args.requests > len(prompts):
                raise SystemExit(
                    f"ERROR: --prompt-offset ({args.prompt_offset}) + --requests "
                    f"({args.requests}) = {args.prompt_offset + args.requests} "
                    f"exceeds the {len(prompts)} available prompts. Reduce "
                    "--requests or add more prompts so none are repeated."
                )
            with ThreadPoolExecutor(max_workers=args.threads) as pool:
                futures = []
                for i in range(args.requests):
                    submit_time = time.perf_counter()
                    futures.append(
                        pool.submit(
                            worker,
                            i,
                            complete_chat,
                            prompts[args.prompt_offset + i],
                            submit_time,
                            label,
                        )
                    )
                results = [f.result() for f in as_completed(futures)]
            total = time.time() - overall
            monitor.checkpoint("after_requests")

            print(f"\n--- Summary [{label}] ---")
            print(f"Threads:  {args.threads}")
            print(f"Requests: {args.requests}")
            print(f"Wall time: {total:.2f}s")
            latencies = [r[2] for r in results]
            waits = [r[3] for r in results]
            ttfbs = [r[4] for r in results]
            gens = [r[5] for r in results]
            def stats(xs):
                return f"min={min(xs):.2f}  avg={sum(xs) / len(xs):.2f}  max={max(xs):.2f}"
            print(f"Queue wait   (s): {stats(waits)}")
            print(f"Server wait  (s): {stats(ttfbs)}")
            print(f"Generation   (s): {stats(gens)}")
            print(f"Request time (s): {stats(latencies)}")
            print()
            print(monitor.summary())
    finally:
        print("\nCleaning up...")
        if args.role != "client":
            try:
                model.unload()
            finally:
                manager.stop_web_service()

            # Kill any lingering foundrylocald / core daemon processes.
            killed = monitor.terminate_externals()
            if killed:
                print("Terminated external Foundry processes:")
                for pid, name, status in killed:
                    print(f"  pid={pid:<6} {name:<24} {status}")
            else:
                print("No lingering Foundry daemon processes found.")

        monitor.stop()
        print("Done.")
        # Native runtime threads loaded via ctypes (ORT / GenAI) can keep the
        # interpreter alive after streaming. Force exit once cleanup is done.
        os._exit(0)


if __name__ == "__main__":
    main()
