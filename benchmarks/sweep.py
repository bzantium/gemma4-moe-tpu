# Copyright 2026 Minho Ryu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Run every suite entry for one slice: serve, benchmark, record, stop.

Finished runs are skipped, so rerunning after a Spot preemption resumes where
the suite stopped. A run that would not fit in --budget-minutes is not started.

Example:
    python benchmarks/sweep.py --suite benchmarks/suite.json --slice v6e-4 --dry-run
"""

import argparse
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from make_dataset import write_dataset

VLLM = Path.home() / "venv/bin/vllm"
COMPILE_CACHE = Path.home() / ".cache/vllm/torch_compile_cache"
URL = "http://localhost:8000"
SPOT_USD_PER_CHIP_HOUR = 0.61


def get(path: str, timeout: float = 5) -> str:
    with urllib.request.urlopen(URL + path, timeout=timeout) as resp:
        return resp.read().decode()


def wait_ready(proc: subprocess.Popen, timeout: float) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            return False
        try:
            get("/health")
            return True
        except OSError:
            time.sleep(5)
    return False


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    # The TPU driver holds the chips briefly after the owning process exits.
    time.sleep(10)


def parse_spec_metrics(text: str) -> dict[str, float]:
    """Returns the speculative decoding counters from a Prometheus payload."""
    found = {}
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode") and "_created" not in line:
            key, value = line.rsplit(" ", 1)
            found[key] = float(value)
    return found


def acceptance_rate(metrics: dict[str, float]) -> float | None:
    """Returns accepted over drafted tokens, or None without speculation."""

    def total(name: str) -> float:
        return sum(
            value for key, value in metrics.items() if key.startswith(name) and "per_pos" not in key
        )

    drafted = total("vllm:spec_decode_num_draft_tokens_total")
    accepted = total("vllm:spec_decode_num_accepted_tokens_total")
    return round(accepted / drafted, 4) if drafted else None


def package_versions() -> dict[str, str]:
    """Returns the installed serving stack versions, recorded with every result."""
    found = {}
    for package in ("vllm", "vllm-torchtpu", "torch", "torch-tpu"):
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = "not installed"
    return found


def prune_compile_cache(root: Path, min_free_gb: float = 20) -> list[Path]:
    """Deletes the oldest compile caches until the disk has `min_free_gb` free.

    Each configuration writes several GiB, which fills a 100 GB boot disk
    within a handful of runs.
    """
    removed = []
    entries = sorted(root.glob("*"), key=lambda path: path.stat().st_mtime)
    for path in entries:
        if shutil.disk_usage(root).free / 1e9 >= min_free_gb:
            break
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def count_compiled_graphs(log: str) -> int:
    """Returns how many graphs were compiled instead of loaded from cache."""
    return log.count("Compiling FX graph")


def error_lines(log: str, limit: int = 40) -> list[str]:
    """Returns the last error lines, where a traceback names its root cause."""
    return [line for line in log.splitlines() if " ERROR " in line][-limit:]


def bench_command(
    model: str,
    dataset: Path,
    workload: dict[str, Any],
    concurrency: int,
    prompts: int,
) -> list[str]:
    """Builds the official `vllm bench serve` command for one load level."""
    return [
        str(VLLM), "bench", "serve",
        "--backend", "vllm",
        "--model", model,
        "--endpoint", "/v1/completions",
        "--dataset-name", "custom",
        "--dataset-path", str(dataset),
        "--custom-output-len", str(workload["max_tokens"]),
        "--num-prompts", str(prompts),
        "--max-concurrency", str(concurrency),
        "--temperature", "0",
        "--seed", "42",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,99",
        "--save-result",
    ]  # fmt: skip


def summarize_level(raw: dict[str, Any], concurrency: int) -> dict[str, Any]:
    """Reduces a `vllm bench serve` result to the fields used in reports."""
    return {
        "concurrency": concurrency,
        "requests": raw["completed"],
        "elapsed_s": round(raw["duration"], 2),
        "output_tokens_per_s": round(raw["output_throughput"], 2),
        "ttft_p50_s": round(raw["p50_ttft_ms"] / 1000, 4),
        "ttft_p99_s": round(raw["p99_ttft_ms"] / 1000, 4),
        "itl_p50_ms": round(raw["p50_itl_ms"], 2),
        "itl_p99_ms": round(raw["p99_itl_ms"], 2),
    }


def select_runs(
    suite: dict[str, Any], slice_name: str, only: list[str] | None
) -> dict[str, dict[str, Any]]:
    return {
        name: entry
        for name, entry in suite["runs"].items()
        if slice_name in entry["slices"] and (not only or name in only)
    }


def is_done(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text()).get("status") == "ok"


def run_entry(
    name: str,
    entry: dict[str, Any],
    suite: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    model = entry.get("model", suite["model"])
    flags = [*suite.get("flags", []), *entry.get("flags", [])]
    run_env = {**suite.get("env", {}), **entry.get("env", {})}
    env = {
        **os.environ,
        "VLLM_XLA_CACHE_PATH": args.compile_cache,
        **run_env,
    }
    log_path = out_dir / f"{name}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [VLLM, "serve", model, *flags],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    started = time.time()
    result: dict[str, Any] = {
        "name": name,
        "slice": args.slice,
        "model": model,
        "flags": flags,
        "env": run_env,
        "versions": package_versions(),
    }
    try:
        if not wait_ready(proc, args.startup_timeout):
            result["status"] = "failed_startup"
            result["errors"] = error_lines(log_path.read_text(errors="replace"))
            return result
        result["startup_s"] = round(time.time() - started, 1)

        workload = {**suite["workload"], **entry.get("workload", {})}
        dataset = Path("data") / f"w{workload['prompt_words']}.jsonl"
        write_dataset(dataset, count=2000, words=workload["prompt_words"])
        result["status"] = "ok"
        result["levels"] = []
        for concurrency in workload["concurrency"]:
            filename = f"{name}.c{concurrency}.bench.json"
            prompts = max(workload["min_prompts"], concurrency * 8)
            completed = subprocess.run(
                bench_command(model, dataset, workload, concurrency, prompts)
                + ["--result-dir", str(out_dir), "--result-filename", filename],
                stdout=sys.stdout,
                timeout=args.bench_timeout,
            )
            if completed.returncode != 0:
                result["status"] = "failed_bench"
                break
            raw = json.loads((out_dir / filename).read_text())
            result["levels"].append(summarize_level(raw, concurrency))
            print(json.dumps(result["levels"][-1]), flush=True)
        metrics = parse_spec_metrics(get("/metrics", timeout=30))
        result["spec_acceptance"] = acceptance_rate(metrics)
        result["spec_metrics"] = metrics
    except subprocess.TimeoutExpired:
        result["status"] = "failed_bench_timeout"
    finally:
        stop(proc)
        result["total_s"] = round(time.time() - started, 1)
        log = log_path.read_text(errors="replace")
        result["compiled_graphs"] = count_compiled_graphs(log)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--slice", required=True)
    parser.add_argument("--only", nargs="*", help="run only these entries")
    parser.add_argument("--dry-run", action="store_true", help="print plan and cost")
    parser.add_argument("--budget-minutes", type=float, default=60)
    parser.add_argument(
        "--estimate-minutes",
        type=float,
        default=15,
        help="assumed length of one run",
    )
    parser.add_argument(
        "--usd-per-chip-hour",
        type=float,
        default=SPOT_USD_PER_CHIP_HOUR,
        help="rate for the --dry-run estimate; flex-start is about 1.35",
    )
    parser.add_argument("--startup-timeout", type=float, default=2400)
    parser.add_argument("--bench-timeout", type=float, default=900)
    parser.add_argument("--compile-cache", default=str(Path.home() / "xla_cache"))
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text())
    runs = select_runs(suite, args.slice, args.only)
    out_dir = Path("results") / args.slice
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [name for name in runs if not is_done(out_dir / f"{name}.json")]

    if args.dry_run:
        chips = int(args.slice.rsplit("-", 1)[1])
        hours = len(pending) * args.estimate_minutes / 60
        cost = hours * chips * args.usd_per_chip_hour
        print(f"{len(pending)} runs pending: {', '.join(pending)}")
        rate = args.usd_per_chip_hour
        print(f"estimated {hours:.1f} h, ${cost:.2f} at ${rate:.2f} per chip-hour")
        return

    deadline = time.time() + args.budget_minutes * 60
    for name in pending:
        if time.time() + args.estimate_minutes * 60 > deadline:
            print(f"stop before {name}: budget reached", flush=True)
            break
        prune_compile_cache(COMPILE_CACHE)
        print(f"run {name}", flush=True)
        result = run_entry(name, runs[name], suite, args, out_dir)
        (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
        startup = result.get("startup_s")
        print(f"{name}: {result['status']} startup={startup}s", flush=True)


if __name__ == "__main__":
    main()
