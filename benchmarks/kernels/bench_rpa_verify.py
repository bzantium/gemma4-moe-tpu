"""Microbenchmark: RPA v3 on an MTP verify step (k + 1 query tokens per sequence), no server.

  PYTHONPATH=~/kp/pkg ~/venv/bin/python bench_rpa_verify.py [--k 3] [--seqs 64] [--kv-len 384] [--layer sliding]

Per-rank Gemma 4 26B-A4B shapes under TP=4: sliding layers 4 q heads / 2 kv heads / head_dim 256, global layers
4 / 1 / 512. FP8 (e5m2) KV cache, page size 256, max-model-len 8192 (32 pages per sequence).

Variants, all on the same cache and queries:
  decode1   one decode token per sequence (the no-MTP step, for scale)
  mixed     verify windows through the MIXED case (what vLLM-TorchTPU runs for Gemma 4 today)
  static    verify windows through the PREFILL case with static_q_len = k + 1 (the DeepSeek-V4 verify pass)
  static-bN static with custom PREFILL block sizes, see BLOCKS below
  flat      each verify token as its own decode row: (k + 1) * seqs decode rows whose kv_len is shortened by the
            tokens after it, so the causal mask comes from kv_len (the KV is read k + 1 times)
Each variant is checked against the reference kernel, then timed (median of --iters runs after warmup).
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
# (bq_sz, bkv_sz, bq_csz, bkv_csz) for the PREFILL case; bq is clipped to static_q_len by the kernel.
BLOCKS = {
    "b1": (8, 1024, 8, 512),
    "b2": (8, 8192, 8, 512),
    "b3": (8, 2048, 8, 256),
    "b4": (8, 8192, 8, 1024),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument(
        "--kv-len", type=int, default=384, help="mean KV length incl. the verify window"
    )
    ap.add_argument("--layer", choices=LAYERS, default="sliding")
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--variants", default="decode1,mixed,static,static-b1,static-b2,static-b3,static-b4,flat"
    )
    a = ap.parse_args()

    hq, hkv, hd = LAYERS[a.layer]
    q_len, n, page = a.k + 1, a.seqs, a.page
    pps = a.max_len // page
    rng = np.random.default_rng(0)
    kv_lens_np = np.clip(
        rng.integers(a.kv_len // 2, a.kv_len * 3 // 2, n), q_len, a.max_len
    ).astype(np.int32)
    total_pages = n * pps
    qdt, kvdt = jnp.bfloat16, jnp.float8_e5m2

    cache_shape = K.get_kv_cache_shape(total_pages, page, hkv, hd, kvdt)
    key = jax.random.PRNGKey(0)
    cache = (jax.random.normal(key, cache_shape, jnp.float32) * 0.5).astype(kvdt)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    sm = hd**-0.5

    def rand(shape, seed):
        return (jax.random.normal(jax.random.PRNGKey(seed), shape, jnp.float32) * 0.5).astype(qdt)

    # Verify step: q_len tokens per sequence; their K/V land at kv_len - q_len .. kv_len - 1.
    T = n * q_len
    # New K/V come in already quantized to the cache dtype, as in the serving path.
    q, kk, vv = (
        rand((T, hq, hd), 1),
        rand((T, hkv, hd), 2).astype(kvdt),
        rand((T, hkv, hd), 3).astype(kvdt),
    )
    kv_lens = jnp.asarray(kv_lens_np)
    cu = jnp.arange(n + 1, dtype=jnp.int32) * q_len

    def call(qq, kk_, vv_, kvl, pi, cuq, dist, **kw):
        f = jax.jit(lambda *x: K.ragged_paged_attention(*x, sm_scale=sm, **kw)[0])
        return f, (qq, kk_, vv_, cache, kvl, pi, cuq, dist)

    variants = {}
    variants["mixed"] = call(
        q, kk, vv, kv_lens, page_indices, cu, jnp.asarray([0, 0, n], jnp.int32)
    )
    variants["static"] = call(
        q,
        kk,
        vv,
        kv_lens,
        page_indices,
        cu,
        jnp.asarray([0, n, n], jnp.int32),
        chunk_prefill_size=q_len,
    )
    for name, bs in BLOCKS.items():
        variants[f"static-{name}"] = call(
            q,
            kk,
            vv,
            kv_lens,
            page_indices,
            cu,
            jnp.asarray([0, n, n], jnp.int32),
            chunk_prefill_size=q_len,
            p_block_sizes=bs,
        )
    # flat: row (s, j) is a decode row of sequence s with kv_len - (q_len - 1 - j); same pages.
    rows = np.repeat(np.arange(n), q_len)
    j = np.tile(np.arange(q_len), n)
    flat_lens = jnp.asarray(kv_lens_np[rows] - (q_len - 1 - j), jnp.int32)
    flat_pi = jnp.asarray(
        np.concatenate([np.arange(s * pps, (s + 1) * pps) for s in rows]), jnp.int32
    )
    # Only the last row of each sequence writes K/V; the others write the same token positions' values too
    # (identical inputs per position), so the cache ends the same.
    variants["flat"] = call(
        q,
        kk,
        vv,
        flat_lens,
        flat_pi,
        jnp.arange(T + 1, dtype=jnp.int32),
        jnp.asarray([T, T, T], jnp.int32),
    )
    # decode1: one token per sequence (scale reference, different input)
    variants["decode1"] = call(
        q[:n],
        kk[:n],
        vv[:n],
        kv_lens,
        page_indices,
        jnp.arange(n + 1, dtype=jnp.int32),
        jnp.asarray([n, n, n], jnp.int32),
    )

    ref = np.asarray(
        K.ref_ragged_paged_attention(
            q,
            kk,
            vv,
            cache,
            kv_lens,
            page_indices,
            cu,
            jnp.asarray([0, 0, n], jnp.int32),
            sm_scale=sm,
        )[0],
        np.float32,
    )
    print(
        f"layer={a.layer} hq={hq} hkv={hkv} hd={hd} k={a.k} seqs={n} mean_kv={kv_lens_np.mean():.0f} "
        f"page={page} max_len={a.max_len}"
    )
    print(f"{'variant':<12}{'us':>10}{'vs mixed':>10}  max_abs_err")
    base = None
    for name in a.variants.split(","):
        if name not in variants:
            continue
        f, args = variants[name]
        try:
            out = f(*args)
            out.block_until_ready()
        except Exception as e:  # noqa: BLE001
            print(f"{name:<12}{'FAIL':>10}  {type(e).__name__}: {str(e)[:160]}")
            continue
        err = "" if name == "decode1" else f"{np.abs(np.asarray(out, np.float32) - ref).max():.3g}"
        for _ in range(5):
            f(*args).block_until_ready()
        ts = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            f(*args).block_until_ready()
            ts.append(time.perf_counter() - t0)
        us = statistics.median(ts) * 1e6
        base = us if name == "mixed" else base
        rel = f"{us / base:.2f}x" if base else ""
        print(f"{name:<12}{us:>10.1f}{rel:>10}  {err}")


if __name__ == "__main__":
    main()
