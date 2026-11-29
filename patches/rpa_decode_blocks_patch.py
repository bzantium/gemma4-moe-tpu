"""Patch a private copy of vllm_torchtpu (0.33.0) for the decode attention block-size experiment.

Adds TPU_RPA_DECODE_BLOCKS="bkv_sz,bkv_csz" (registered in envs so it feeds the compile-cache hash)
and makes get_default_block_sizes use it for the v5/v6 DECODE case. Usage: python patches/rpa_decode_blocks_patch.py SITE_PACKAGES
"""

import pathlib
import sys

pkg = pathlib.Path(sys.argv[1]) / "vllm_torchtpu"
envs = pkg / "envs.py"
s = envs.read_text()
if "TPU_RPA_DECODE_BLOCKS" not in s:
    old = '    "TPU_SAMPLER_TOPK_CANDIDATES": env_nonnegative_int('
    assert s.count(old) == 1
    s = s.replace(
        old,
        '    # Experiment: "bkv_sz,bkv_csz" for the v5/v6 RPA v3 decode case ("" keeps the heuristic).\n'
        '    "TPU_RPA_DECODE_BLOCKS": env_str("TPU_RPA_DECODE_BLOCKS", ""),\n' + old,
    )
    s = s.replace(
        "    TPU_SAMPLER_TOPK_CANDIDATES: int = 0\n",
        '    TPU_SAMPLER_TOPK_CANDIDATES: int = 0\n    TPU_RPA_DECODE_BLOCKS: str = ""\n',
        1,
    )
    envs.write_text(s)
k = pkg / "kernels" / "ragged_paged_attention" / "v3" / "kernel.py"
s = k.read_text()
old = """        case 5 | 6:
            if case == RpaCase.DECODE:
                bq_sz = 1
                bkv_sz = min(min_bkv_sz_to_peak, max_kv)
                bq_csz = 1
                bkv_csz = min(min_bkv_sz_to_peak, max_kv)
"""
new = (
    old
    + """                if envs.TPU_RPA_DECODE_BLOCKS:
                    o_sz, o_csz = (int(x) for x in envs.TPU_RPA_DECODE_BLOCKS.split(","))
                    bkv_sz = min(o_sz, max_kv)
                    bkv_csz = min(o_csz, bkv_sz)
"""
)
if "TPU_RPA_DECODE_BLOCKS" not in s:
    assert s.count(old) == 1
    k.write_text(s.replace(old, new))
print("patched", pkg)
