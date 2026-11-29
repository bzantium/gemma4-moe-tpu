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
"""Tests for the flex-start dry run of scripts/tpu.sh and for suite.json."""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]


def flex_create(tmp_path: Path, vm: str) -> subprocess.CompletedProcess[str]:
    """Runs `tpu.sh create` in flex mode with DRY_RUN, so no gcloud call is made."""
    (tmp_path / "key.pub").write_text("ssh-ed25519 AAAA test\n")
    env = {
        **os.environ,
        "TPU_MODE": "flex",
        "DRY_RUN": "1",
        "TPU_VM": vm,
        "TPU_ZONE": "us-east5-a",
        "TPU_PROJECT": "demo-project",
        "TPU_USER": "tester",
        "TPU_KEY": str(tmp_path / "key"),
    }
    return subprocess.run(
        ["bash", str(ROOT / "scripts/tpu.sh"), "create"],
        env=env,
        capture_output=True,
        text=True,
    )


def test_flex_create_v6e_4_uses_flex_start_machine(tmp_path):
    result = flex_create(tmp_path, "tpu-v6e-4")
    assert result.returncode == 0, result.stderr
    assert "--machine-type=ct6e-standard-4t" in result.stdout
    assert "--provisioning-model=FLEX_START" in result.stdout
    assert "--instance-termination-action=DELETE" in result.stdout
    assert "--threads-per-core" not in result.stdout


def test_flex_create_v6e_8_sets_one_thread_per_core(tmp_path):
    result = flex_create(tmp_path, "tpu-v6e-8")
    assert result.returncode == 0, result.stderr
    assert "--machine-type=ct6e-standard-8t" in result.stdout
    assert "--threads-per-core=1" in result.stdout


def test_flex_create_rejects_other_slices(tmp_path):
    result = flex_create(tmp_path, "tpu-v6e-1")
    assert result.returncode == 2
    assert "v6e-4 and tpu-v6e-8" in result.stderr


def load_suite() -> dict:
    return json.loads((ROOT / "benchmarks/suite.json").read_text())


def test_suite_runs_headline_layouts_before_the_rest():
    names = list(load_suite()["runs"])
    assert names.index("tp4-ep") < names.index("tp4")
    assert names.index("tp4-mtp4") < names.index("dp4-ep")
    assert names.index("tp8-ep") < names.index("dp8-ep")
    assert names.index("tp8-mtp4") < names.index("dp8-ep")


def test_suite_flags_match_slice_size():
    for name, entry in load_suite()["runs"].items():
        (slice_name,) = entry["slices"]
        chips = int(slice_name.rsplit("-", 1)[1])
        flags = entry["flags"]

        def value(flag: str, flags: list[str] = flags) -> int:
            return int(flags[flags.index(flag) + 1]) if flag in flags else 1

        assert value("--tensor-parallel-size") * value("--data-parallel-size") == chips, name
