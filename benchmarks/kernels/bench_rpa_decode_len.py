"""Microbenchmark: RPA v3 decode time against KV length and compute chunk, no server.

  PYTHONPATH=<package dir> ~/venv/bin/python bench_rpa_decode_len.py [--seqs 64] [--layer sliding] [--lens 256,1024,4096,8000]

Per-rank Gemma 4 26B-A4B shapes under TP=4 (see bench_rpa_verify.py), FP8 (e5m2) KV cache, page size 256,
max-model-len 8192, so the decode fetch block is 8,192 tokens. Every sequence in a run has the same KV length.
Chunks: `one` computes the fetch block as one chunk (vllm-torchtpu main on v6); cN computes it in N-token chunks.
Each run is checked against the reference kernel, then timed (median of --iters calls after warmup).
Timing is wall-clock from the host around one jitted call, so it includes dispatch overhead: compare chunks,
not totals, and use XProf for in-server kernel time.
"""

from __future__ import annotations

import argparse
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

LAYERS = {"sliding": (4, 2, 256), "global": (4, 1, 512)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--layer", choices=LAYERS, default="sliding")
    ap.add_argument("--lens", default="256,1024,4096,8000")
    ap.add_argument("--chunks", default="one,512,1024,2048")
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--window",
        type=int,
        default=None,
        help="sliding window (Gemma 4 sliding layers: 1024); default none",
    )
    a = ap.parse_args()

    hq, hkv, hd = LAYERS[a.layer]
    n, page = a.seqs, a.page
    pps = a.max_len // page
    total_pages = n * pps
    qdt, kvdt = jnp.bfloat16, jnp.float8_e5m2
    cache_shape = K.get_kv_cache_shape(total_pages, page, hkv, hd, kvdt)
    cache = (jax.random.normal(jax.random.PRNGKey(0), cache_shape, jnp.float32) * 0.5).astype(kvdt)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    sm = hd**-0.5

    def rand(shape, seed):
        return (jax.random.normal(jax.random.PRNGKey(seed), shape, jnp.float32) * 0.5).astype(qdt)

    q, kk, vv = (
        rand((n, hq, hd), 1),
        rand((n, hkv, hd), 2).astype(kvdt),
        rand((n, hkv, hd), 3).astype(kvdt),
    )
    cu = jnp.arange(n + 1, dtype=jnp.int32)
    dist = jnp.asarray([n, n, n], jnp.int32)
    print(
        f"layer={a.layer} hq={hq} hkv={hkv} hd={hd} seqs={n} page={page} max_len={a.max_len} window={a.window}"
    )
    chunks = a.chunks.split(",")
    print(
        f"{'kv_len':>8}" + "".join(f"{c:>12}" for c in chunks) + "   (us; max abs err vs reference)"
    )
    for L in map(int, a.lens.split(",")):
        kv_lens = jnp.full((n,), L, jnp.int32)
        args = (q, kk, vv, cache, kv_lens, page_indices, cu, dist)
        ref = np.asarray(
            K.ref_ragged_paged_attention(*args, sm_scale=sm, sliding_window=a.window)[0], np.float32
        )
        row, errs = [], []
        for c in chunks:
            csz = a.max_len if c == "one" else int(c)
            f = jax.jit(
                lambda *x, csz=csz: K.ragged_paged_attention(
                    *x, sm_scale=sm, sliding_window=a.window, d_block_sizes=(1, a.max_len, 1, csz)
                )[0]
            )
            try:
                out = f(*args)
                out.block_until_ready()
            except Exception as e:  # noqa: BLE001
                row.append("FAIL")
                errs.append(f"{c}: {type(e).__name__}: {str(e)[:120]}")
                continue
            err = np.abs(np.asarray(out, np.float32) - ref).max()
            for _ in range(5):
                f(*args).block_until_ready()
            ts = []
            for _ in range(a.iters):
                t0 = time.perf_counter()
                f(*args).block_until_ready()
                ts.append(time.perf_counter() - t0)
            row.append(f"{statistics.median(ts) * 1e6:.1f}")
            errs.append(f"{c}:{err:.2g}")
        print(f"{L:>8}" + "".join(f"{x:>12}" for x in row) + "   " + " ".join(errs))


if __name__ == "__main__":
    main()
