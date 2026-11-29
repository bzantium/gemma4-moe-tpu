# Patches for vllm-torchtpu 0.33.0

Each patch stands in for an upstream pull request until it is released. Run them inside the venv
that has vllm-torchtpu installed; each is safe to run twice.

| Patch | Pull request | What it does |
|---|---|---|
| `patch_mtp_head.sh` (`patch_mtp_head.py` is the longer form) | [#3864](https://github.com/vllm-project/vllm-torchtpu/pull/3864) | loads the Gemma 4 MTP drafter's tied LM head |
| `patch_int8_ckpt.py` (`int8_ckpt.diff` is the same change as a diff) | [#3871](https://github.com/vllm-project/vllm-torchtpu/pull/3871), [#3872](https://github.com/vllm-project/vllm-torchtpu/pull/3872) | loads compressed-tensors W8A8 INT8 checkpoints |
| `rpa_decode_blocks_patch.py SITE_PACKAGES` | [#3878](https://github.com/vllm-project/vllm-torchtpu/pull/3878) (first change only) | adds `TPU_RPA_DECODE_BLOCKS=fetch,compute` for v6e decode attention |
| `static_verify_patch.py SITE_PACKAGES` | none | `TPU_SPEC_STATIC_VERIFY_Q_LEN`: MTP verify windows in the static RPA pass; measured and left off |

`SITE_PACKAGES` is `python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`.
