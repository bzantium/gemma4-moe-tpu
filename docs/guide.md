# Guide: serve Gemma 4 26B-A4B on TPU v6e with vLLM-TorchTPU

Step by step, from an empty Google Cloud project to a benchmark sweep. The final configuration and
its numbers are in [results.md](results.md); the story behind them is in the [blog post](https://bzantium.github.io/posts/gemma4-moe-tpu/).

## 1. Create a TPU VM

You need a Google Cloud project with TPU v6e quota and the `gcloud` CLI.

```bash
gcloud compute tpus tpu-vm create tpu-v6e-1 \
  --zone=us-east1-d \
  --accelerator-type=v6e-1 \
  --version=v2-alpha-tpuv6e \
  --spot
```

Use `v6e-4` or `v6e-8` as the accelerator type for a larger slice. Both are single-host, so
one VM holds all the chips. Slices from `v6e-16` span several VMs.

Connect to the VM:

```bash
gcloud compute tpus tpu-vm ssh tpu-v6e-1 --zone=us-east1-d
```

> **Note:** A Spot VM can stop at any time. Keep your code on your own machine and copy
> results off the VM often.
>
> To avoid preemption, `TPU_MODE=flex TPU_VM=tpu-v6e-4 ./scripts/tpu.sh create` requests
> flex-start capacity on Compute Engine instead. A flex-start VM cannot be stopped, only
> deleted, so delete it once the results are copied.

## 2. Install vLLM-TorchTPU

`vllm-torchtpu` requires Python 3.12, and the VM ships an older version, so create an
environment with uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv venv --seed --python 3.12 ~/venv
~/venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu
```

Check that the TPU is visible:

```bash
~/venv/bin/tpu-info
```

## 3. Download the model

| Role | Checkpoint | Size |
|---|---|---:|
| Target | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` | about 27 GB |
| MTP drafter | `google/gemma-4-26B-A4B-it-assistant` | |

```bash
~/venv/bin/hf download RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
~/venv/bin/hf download google/gemma-4-26B-A4B-it-assistant
```

Both repositories are ungated, so no token is needed.

## 4. Serve the model

Start the server on one chip:

```bash
~/venv/bin/vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --tensor-parallel-size 1 \
  --max-model-len 2048 \
  --kv-cache-dtype fp8 \
  --num-gpu-blocks-override 900
```

| Flag | Purpose |
|---|---|
| `--tensor-parallel-size` | Chips that share one copy of the model |
| `--max-model-len` | Longest prompt plus output, in tokens |
| `--kv-cache-dtype fp8` | Stores the KV cache in 8 bits, doubling its capacity |
| `--num-gpu-blocks-override` | Fixes the KV cache size, so restarts reuse compiled graphs |

The first start compiles one graph for each input size bucket and takes about 15 minutes.
A restart with the same flags takes under 5 minutes.

Send a request from another terminal:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
    "messages": [{"role": "user", "content": "Why do TPUs use a torus?"}],
    "max_tokens": 64
  }'
```

## 5. Choose a parallelism layout

Three settings decide how a model spreads across a slice. Their product must equal the chip
count, except for expert parallelism, which adds no chips of its own.

| Setting | Flag | What it splits | Cost |
|---|---|---|---|
| Tensor parallelism (TP) | `--tensor-parallel-size N` | Every layer across N chips | A collective on every layer |
| Data parallelism (DP) | `--data-parallel-size N` | Requests across N model copies | Each copy must fit its memory |
| Expert parallelism (EP) | `--enable-expert-parallel` | MoE experts across the `TP * DP` chips | All-to-all token routing in MoE layers |

**Tensor parallelism** makes a large model fit, because each chip holds a share of every
layer. It adds communication to every layer.

**Data parallelism** runs independent copies, so throughput can grow with the number of
copies and attention stays on one chip. Alone, every chip must hold the whole model.

**Expert parallelism** targets MoE models. Gemma 4 26B A4B has 128 experts and routes each
token to only a few of them (about 4B of its 26B parameters are active), so most of its
weights are idle at any step. EP gives each chip
`128 / (TP * DP)` experts and sends tokens to the chip that holds their experts. Combined
with DP, attention stays local while the experts shard across the slice.

The [vLLM-TorchTPU guide](https://vllm-torchtpu.readthedocs.io/en/latest/user_guide/parallelism/)
recommends DP plus EP for large MoE models, and a TP and DP hybrid when HBM is tight. That
guidance targets TPU v7x, so this project measures it on v6e.

Layouts measured here:

| Slice | Layout | Flags |
|---|---|---|
| v6e-4 | TP=4 | `--tensor-parallel-size 4` |
| v6e-4 | TP=4, EP | `--tensor-parallel-size 4 --enable-expert-parallel` |
| v6e-4 | DP=4, EP | `--tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel` |
| v6e-4 | DP=2, TP=2, EP | `--tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel` |
| v6e-8 | DP=8, EP | `--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel` |
| v6e-8 | TP=8, EP | `--tensor-parallel-size 8 --enable-expert-parallel` |
| v6e-8 | DP=4, TP=2, EP | `--tensor-parallel-size 2 --data-parallel-size 4 --enable-expert-parallel` |

For example, this serves DP=4 with EP on v6e-4:

```bash
~/venv/bin/vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --tensor-parallel-size 1 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 8192 \
  --kv-cache-dtype fp8
```

## 6. Enable Multi-Token Prediction

MTP drafts several tokens with a small model, and the target verifies them in one step.

```bash
~/venv/bin/vllm serve RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 4}'
```

On v6e-1, MTP fits only with a short context: `--max-model-len 2048 --max-num-seqs 8
--gpu-memory-utilization 0.95`. With `--max-model-len 8192`, startup fails with
`RuntimeProgramAllocationFailure`.

With vllm-torchtpu 0.33.0, MTP needs the drafter fix from
[vllm-project/vllm-torchtpu#3864](https://github.com/vllm-project/vllm-torchtpu/pull/3864)
(`patches/patch_mtp_head.sh` applies it to an installed wheel). Without it, the drafter's
lm_head is never loaded and no draft token is accepted.

## 7. Run the benchmarks

Measure with the official `vllm bench serve` tool. Its default random dataset would
understate MTP, because drafts rarely match random text, so this repo generates natural
prompts.

```bash
~/venv/bin/python benchmarks/make_dataset.py --out data/w200.jsonl --words 200
~/venv/bin/vllm bench serve \
  --backend vllm \
  --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --endpoint /v1/completions \
  --dataset-name custom \
  --dataset-path data/w200.jsonl \
  --custom-output-len 128 \
  --num-prompts 64 \
  --max-concurrency 8 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,99 \
  --save-result
```

To run every layout for a slice, use the sweep. It starts each server, benchmarks it, saves
the result and skips finished runs, so you can rerun it after a Spot preemption.

```bash
~/venv/bin/python benchmarks/sweep.py --suite benchmarks/suite.json --slice v6e-4
~/venv/bin/python analysis/report.py results/v6e-1 results/v6e-4 results/v6e-8
```

`scripts/tpu.sh` automates these steps from your own machine.
