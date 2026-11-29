# Gemma 4 MoE on Cloud TPU v6e with vLLM-TorchTPU

Serving [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), a mixture-of-experts
model, on one TPU v6e-4 with [vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu): how fast
it gets, what limited it, and the four upstream fixes that came out of profiling it. The story is in the
[blog post](https://bzantium.github.io/posts/gemma4-moe-tpu/).

## Results at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bzantium/gemma4-moe-tpu/main/docs/figures/readme_v6e4-dark.png">
  <img alt="Up to 5.2x the stock setup on one TPU v6e-4: ShareGPT output tokens/s at 1, 8, 32 and 64 requests" src="https://raw.githubusercontent.com/bzantium/gemma4-moe-tpu/main/docs/figures/readme_v6e4.png">
</picture>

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

## Development

```bash
pip install pytest ruff aiohttp
pytest
ruff check . && ruff format --check .
```

## License

Apache 2.0
