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
"""Write a JSONL prompt set for `vllm bench serve --dataset-name custom`.

Natural text is used instead of the random dataset because speculative
decoding acceptance collapses on gibberish.

Example:
    python benchmarks/make_dataset.py --out data/w200.jsonl --words 200
"""

import argparse
import json
import random
from pathlib import Path

SENTENCES = [
    "The scheduler admits requests until the batch reaches its token budget.",
    "Each attention layer reads the keys and values stored for earlier tokens.",
    "Shared memory holds hot weights while the rest stay in high bandwidth memory.",
    "A slice connects its chips with a two dimensional torus of optical links.",
    "Long prompts monopolize the accelerator unless prefill is split into chunks.",
    "Mixture of experts layers route each token to a few feed forward networks.",
    "Only four experts run per token, so most parameters stay idle on each step.",
    "Quantizing weights to eight bits halves the memory footprint of a checkpoint.",
    "The compiler produces one program per input shape, so padding buckets matter.",
    "Speculative decoding verifies several drafted tokens in a single target step.",
    "Tail latency usually grows long before average throughput stops improving.",
    "Prefix caching reuses work when conversations share an opening system prompt.",
    "Expert parallelism sends tokens across chips instead of splitting every matrix.",
    "Load imbalance between experts leaves some chips waiting for the busiest one.",
    "A cold start spends minutes compiling graphs before the first token is served.",
    "Operators watch queue depth because it predicts latency better than utilization.",
    "The drafter shares the target embeddings, which keeps its memory cost modest.",
    "Replicas multiply throughput but divide the memory available to each copy.",
]
QUESTIONS = [
    "Summarize these notes for a new engineer.",
    "Explain which note matters most for serving cost and why.",
    "Write a short checklist based on these notes.",
    "Describe how two of these ideas interact in production.",
]


def build_prompt(rng: random.Random, words: int) -> str:
    """Returns a prompt of at least `words` words with a unique head."""
    picked, total = [], 0
    while total < words:
        sentence = rng.choice(SENTENCES)
        picked.append(sentence)
        total += len(sentence.split())
    # A unique head guarantees no two requests share a cacheable prefix.
    head = f"Notes {rng.getrandbits(64):016x}:"
    return f"{head}\n{' '.join(picked)}\n\n{rng.choice(QUESTIONS)}"


def write_dataset(path: Path, count: int, words: int, seed: int = 42) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as out:
        for _ in range(count):
            out.write(json.dumps({"prompt": build_prompt(rng, words)}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--words", type=int, default=200)
    args = parser.parse_args()
    write_dataset(args.out, args.count, args.words)


if __name__ == "__main__":
    main()
