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
"""Unit tests for the parts of the suite that do not need a TPU."""

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))

import make_dataset  # noqa: E402
import report  # noqa: E402
import sweep  # noqa: E402

METRICS = """\
vllm:spec_decode_num_draft_tokens_total{engine="0"} 400.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 100.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 90.0
vllm:spec_decode_num_draft_tokens_created{engine="0"} 1.0
vllm:prompt_tokens_total{engine="0"} 7.0
"""


def test_build_prompt_reaches_target_length():
    prompt = make_dataset.build_prompt(random.Random(0), 200)
    assert len(prompt.split()) >= 200


def test_build_prompt_varies_prefix_between_requests():
    rng = random.Random(0)
    first = make_dataset.build_prompt(rng, 50)
    second = make_dataset.build_prompt(rng, 50)
    assert first[:30] != second[:30]


def test_write_dataset_is_reproducible_jsonl(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    make_dataset.write_dataset(first, count=3, words=20)
    make_dataset.write_dataset(second, count=3, words=20)
    assert first.read_text() == second.read_text()
    assert all("prompt" in json.loads(line) for line in first.open())


def test_prune_compile_cache_removes_oldest_first(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    os.utime(old, (1, 1))
    usage = [SimpleNamespace(free=0), SimpleNamespace(free=int(1e12))]
    monkeypatch.setattr(sweep.shutil, "disk_usage", lambda _: usage.pop(0))
    assert sweep.prune_compile_cache(tmp_path) == [old]
    assert new.exists()


def test_count_compiled_graphs_ignores_cache_hits():
    log = "Directly load the compiled graph\nCompiling FX graph\nCompiling FX graph\n"
    assert sweep.count_compiled_graphs(log) == 2


def test_error_lines_keeps_last_errors_only():
    log = "INFO ok\n(Core) ERROR 1 frame\nplain\n(Core) ERROR 2 cause\n"
    assert sweep.error_lines(log, limit=1) == ["(Core) ERROR 2 cause"]


def test_bench_command_uses_official_tool_with_custom_dataset():
    workload = {"max_tokens": 128}
    command = sweep.bench_command("m", Path("d.jsonl"), workload, 8, 64)
    assert command[1:3] == ["bench", "serve"]
    assert command[command.index("--dataset-name") + 1] == "custom"
    assert command[command.index("--max-concurrency") + 1] == "8"
    assert command[command.index("--num-prompts") + 1] == "64"


def test_summarize_level_converts_units():
    raw = {
        "completed": 40,
        "duration": 12.345,
        "output_throughput": 100.5,
        "p50_ttft_ms": 250.0,
        "p99_ttft_ms": 900.0,
        "p50_itl_ms": 29.0,
        "p99_itl_ms": 60.0,
    }
    level = sweep.summarize_level(raw, 8)
    assert level["ttft_p50_s"] == 0.25
    assert level["output_tokens_per_s"] == 100.5
    assert level["concurrency"] == 8


def test_parse_spec_metrics_keeps_only_spec_counters():
    metrics = sweep.parse_spec_metrics(METRICS)
    assert len(metrics) == 3
    assert not any("prompt_tokens" in key for key in metrics)
    assert not any("_created" in key for key in metrics)


def test_acceptance_rate_ignores_per_position_counters():
    assert sweep.acceptance_rate(sweep.parse_spec_metrics(METRICS)) == 0.25


def test_acceptance_rate_is_none_without_speculation():
    assert sweep.acceptance_rate({}) is None


@pytest.mark.parametrize(
    ("only", "expected"),
    [(None, ["tp4", "tp4-ep"]), (["tp4-ep"], ["tp4-ep"])],
)
def test_select_runs_filters_by_slice_and_name(only, expected):
    suite = {
        "runs": {
            "tp1": {"slices": ["v6e-1"]},
            "tp4": {"slices": ["v6e-4"]},
            "tp4-ep": {"slices": ["v6e-4"]},
        }
    }
    assert list(sweep.select_runs(suite, "v6e-4", only)) == expected


def test_package_versions_lists_serving_stack_even_when_missing():
    versions = sweep.package_versions()
    assert set(versions) == {"vllm", "vllm-torchtpu", "torch", "torch-tpu"}
    assert all(isinstance(value, str) for value in versions.values())


def test_is_done_retries_failed_runs(tmp_path):
    path = tmp_path / "run.json"
    assert not sweep.is_done(path)
    path.write_text(json.dumps({"status": "failed_startup"}))
    assert not sweep.is_done(path)
    path.write_text(json.dumps({"status": "ok"}))
    assert sweep.is_done(path)


def test_usd_per_million_scales_with_chips():
    one = report.usd_per_million("v6e-1", 100)
    eight = report.usd_per_million("v6e-8", 100)
    assert one == pytest.approx(1.694, abs=0.001)
    assert eight == pytest.approx(one * 8)


def test_format_row_reports_failures_without_levels():
    row = report.format_row({"slice": "v6e-1", "name": "tp1", "status": "failed_startup"})
    assert "failed_startup" in row


def test_format_row_picks_peak_level():
    result = {
        "slice": "v6e-1",
        "name": "tp1",
        "status": "ok",
        "startup_s": 60.0,
        "levels": [
            {"output_tokens_per_s": 10, "ttft_p50_s": 0.1, "itl_p50_ms": 1.0},
            {"output_tokens_per_s": 30, "ttft_p50_s": 0.2, "itl_p50_ms": 2.0},
        ],
    }
    assert "| 30 |" in report.format_row(result)
