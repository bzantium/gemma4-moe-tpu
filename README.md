# Gemma 4 MoE on Cloud TPU v6e with vLLM-TorchTPU

[![TorchTPU Sprint 2026](https://img.shields.io/badge/TorchTPU_Sprint-2026-4285F4)](https://bzantium.github.io/posts/gemma4-moe-tpu/)

Serving [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), a mixture-of-experts
model, on one TPU v6e-4 with [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu): how fast
it gets, what limited it, and the four upstream fixes that came out of profiling it. The story is in the
[blog post](https://bzantium.github.io/posts/gemma4-moe-tpu/).

Built for the TorchTPU Sprint 2026 (`#TorchTPUSprint`), a Google program in which AI Google Developer
Experts and TPU builders take on a project with TorchTPU and share the results publicly.

## Results at a glance

![Up to 5.2x the stock setup on one TPU v6e-4: ShareGPT output tokens/s at 1, 8, 32 and 64 requests](docs/figures/readme_v6e4.png#gh-light-mode-only)
![Up to 5.2x the stock setup on one TPU v6e-4: ShareGPT output tokens/s at 1, 8, 32 and 64 requests](docs/figures/readme_v6e4-dark.png#gh-dark-mode-only)

Output tokens/s on a v6e-4 with TP=4 + EP, ShareGPT conversations, default sampling, at
1 / 8 / 32 / 64 concurrent requests.

| Configuration | c=1 | c=8 | c=32 | c=64 |
|---|---:|---:|---:|---:|
| FP8 checkpoint, stock | 108 | 607 | 1,336 | 2,025 |
| INT8 + three fixes | 284 | 1,532 | 3,231 | 4,698 |
| INT8 + three fixes + MTP k=3 | 396 | 2,240 | 4,599 | 5,332 |
| INT8 + three fixes + MTP k=7 | **559** | **2,836** | **4,780** | **5,346** |

The three fixes are the 512-token decode attention blocks, the padded-token skip in the MoE layers
and the top-k candidate sampler. The INT8 rows are the mean of two warm passes on one VM; GSM8K is
96.2-96.4% for all three. All numbers: [docs/results.md](docs/results.md).

## Quickstart

On a TPU v6e-4 VM (runtime `v2-alpha-tpuv6e`); [docs/guide.md](docs/guide.md) covers creating the VM
and each step in detail.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --seed -p 3.12 ~/venv && source ~/venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu

# Until the fixes are released
git clone https://github.com/bzantium/gemma4-moe-tpu
bash gemma4-moe-tpu/patches/patch_mtp_head.sh
python gemma4-moe-tpu/patches/patch_int8_ckpt.py
python gemma4-moe-tpu/patches/rpa_decode_blocks_patch.py \
  $(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')  # adds TPU_RPA_DECODE_BLOCKS

M=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor
hf download $M --exclude=model.safetensors
USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 \
TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128 TPU_RPA_DECODE_BLOCKS=8192,512 \
vllm serve $M \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --kv-cache-dtype fp8 --max-model-len 8192 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' &

# For MTP with 7 draft tokens, the best on ShareGPT, also pass
#   --gpu-memory-utilization 0.6 \
#   --speculative-config '{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":7}'

# Once `curl -s localhost:8000/health` answers: run the sweep twice, keep the second pass
for pass in 1 2; do for c in 1 8 32 64; do
  vllm bench serve --model $M \
    --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
    --num-prompts $(( c*4 > 64 ? c*4 : 64 )) --max-concurrency $c \
    --save-result --result-filename c$c.json
done; done
```

Each patch stands in for an upstream pull request until it is released; [patches/README.md](patches/README.md)
maps them. Known problems without a fix are in [docs/known_issues.md](docs/known_issues.md).

## What's here

Where each part of the [post](https://bzantium.github.io/posts/gemma4-moe-tpu/) comes from. Every
number is in [docs/results.md](docs/results.md); the tables there are built from `results/*.tsv`,
and [results/README.md](results/README.md) explains run names and raw folders.

| Post section | Script | Results |
|---|---|---|
| The setup | `benchmarks/sweep.py`, `scripts/run_suite.sh` | `results/warm_runs.tsv`, `results/raw/01`-`05` |
| Surprise one: FP8 is the slow format | `analysis/stage3.py`, `analysis/xprof/` | `results/stage3.tsv` (`w4x`, `w8x`), `results/xprof/`, `results/raw/06`, `07` |
| Making the drafter draft | `patches/patch_mtp_head.sh` | `results/v6e-1/`, `results/mtp_acceptance.tsv`, `results/raw/02` |
| Surprise two: half the step was masked attention | `patches/rpa_decode_blocks_patch.py`, `benchmarks/kernels/` | `results/stage3.tsv` (`w4k`), `results/rpa_ab.tsv`, `results/kernels/`, `results/raw/08`, `13`, `15` |
| The fix changed the MTP answer | `analysis/stage3.py` | `results/stage3.tsv` (`w4k-*mtp*`), `results/raw/09`, `11`, `12` |
| Where it ended up | `benchmarks/gsm8k.py` | `results/final_sharegpt.tsv`, `results/raw/10`, `14` |
| Try it yourself | `patches/` ([README](patches/README.md)) | `results/raw/14-v6e4-final-sharegpt/res/tryit` |

Figures: `analysis/plots.py` and `analysis/animations.py` write `docs/figures/` (light and dark),
`analysis/cover.py` the cover, `analysis/export_figures.py` copies them into the blog. The flags of
every run are in [archive/research-post/run_commands.sh](archive/research-post/run_commands.sh);
the archive's [INDEX](archive/research-post/INDEX.md) lists the rest.

## Development

```bash
pip install pytest ruff aiohttp
pytest
ruff check . && ruff format --check .
```

## Acknowledgments

This project was built for the TorchTPU Sprint 2026. Google Cloud credits were provided for this
project. Thanks to the [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu) project for the
runtime this work builds on. The upstream changes from this work are proposed as
[#3864](https://github.com/vllm-project/vllm-torchtpu/pull/3864) (MTP drafter LM head),
[#3871](https://github.com/vllm-project/vllm-torchtpu/pull/3871) (a refactor that #3872 builds on),
[#3872](https://github.com/vllm-project/vllm-torchtpu/pull/3872) (W8A8 INT8 checkpoints) and
[#3878](https://github.com/vllm-project/vllm-torchtpu/pull/3878) (decode attention blocks).

## References

- Blog post: [The Bottleneck Wasn't the Experts](https://bzantium.github.io/posts/gemma4-moe-tpu/)
- [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu)
  ([documentation](https://vllm-torchtpu.readthedocs.io/)) and
  [Introducing vLLM TorchTPU](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)
- Models:
  [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it),
  [google/gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) (MTP drafter),
  [RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic) and
  [amd/gemma-4-26B-A4B-it-w8a8-llmcompressor](https://huggingface.co/amd/gemma-4-26B-A4B-it-w8a8-llmcompressor).
  Model weights are not in this repository; each follows the license on its model card.
- Datasets: ShareGPT conversations from
  [anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)
  and the GSM8K test set from [openai/grade-school-math](https://github.com/openai/grade-school-math).
- `analysis/xprof/xplane.proto` is trimmed from the XPlane profiler schema in
  [openxla/xla](https://github.com/openxla/xla) (Apache-2.0).

## License

Apache 2.0
