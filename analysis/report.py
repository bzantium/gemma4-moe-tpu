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
"""Print a Markdown comparison of sweep results.

Example:
    python analysis/report.py results/v6e-1 results/v6e-4 results/v6e-8
"""

import argparse
import json
from pathlib import Path
from typing import Any

SPOT_USD_PER_CHIP_HOUR = 0.61
HEADER = (
    "| Slice | Run | Startup (s) | Peak output tok/s | TTFT p50 (s) | ITL p50 (ms) "
    "| Accept | $ / 1M tokens |\n"
    "|---|---|---:|---:|---:|---:|---:|---:|"
)


def peak_level(result: dict[str, Any]) -> dict[str, Any]:
    return max(result["levels"], key=lambda level: level["output_tokens_per_s"])


def usd_per_million(slice_name: str, tokens_per_s: float) -> float:
    chips = int(slice_name.rsplit("-", 1)[1])
    return chips * SPOT_USD_PER_CHIP_HOUR / (tokens_per_s * 3600) * 1e6


def format_row(result: dict[str, Any]) -> str:
    slice_name, name = result["slice"], result["name"]
    if result["status"] != "ok":
        return f"| {slice_name} | {name} | {result['status']} |  |  |  |  |  |"
    peak = peak_level(result)
    speed = peak["output_tokens_per_s"]
    accept = result.get("spec_acceptance")
    cells = [
        slice_name,
        name,
        f"{result['startup_s']:.0f}",
        f"{speed:.0f}",
        f"{peak['ttft_p50_s']:.2f}",
        f"{peak['itl_p50_ms']:.1f}",
        f"{accept:.1%}" if accept is not None else "-",
        f"{usd_per_million(slice_name, speed):.2f}",
    ]
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path)
    args = parser.parse_args()

    print(HEADER)
    for directory in args.dirs:
        for path in sorted(directory.glob("*.json")):
            if not path.name.endswith(".bench.json"):
                print(format_row(json.loads(path.read_text())))


if __name__ == "__main__":
    main()
