"""Patch a private copy of vllm_torchtpu (0.33.0): MTP verify windows in a static query-length RPA pass.

vllm-torchtpu already has a static verify pass, but it is gated to DeepSeek-V4: the runner puts the
full-length verify windows (1 + K tokens) first and counts them in request_distribution[1], and only
DeepSeek-V4's attention ops pass chunk_prefill_size = 1 + K to the RPA kernel. Every other model sends
the windows through the MIXED pass (dynamic query length).

TPU_SPEC_STATIC_VERIFY_Q_LEN=1+K (registered in envs so it feeds the compile-cache hash) turns the same
pass on for any model on the default RPA v3 kernel (not hd64, not the bundled or batched kernels):
static_verify_q_len() returns it for non-DeepSeek models, and sharded_ragged_paged_attention passes it
as chunk_prefill_size. It must equal num_speculative_tokens + 1 (checked).

Usage: python patches/static_verify_patch.py SITE_PACKAGES
"""

import pathlib
import sys

pkg = pathlib.Path(sys.argv[1]) / "vllm_torchtpu"
NAME = "TPU_SPEC_STATIC_VERIFY_Q_LEN"


def edit(path: pathlib.Path, old: str, new: str) -> None:
    s = path.read_text()
    if NAME in s and new in s:
        return
    assert s.count(old) == 1, (path, old[:60])
    path.write_text(s.replace(old, new))


envs = pkg / "envs.py"
edit(
    envs,
    '    "TPU_SPEC_STATIC_VERIFY": env_bool("TPU_SPEC_STATIC_VERIFY", default=True),\n',
    '    "TPU_SPEC_STATIC_VERIFY": env_bool("TPU_SPEC_STATIC_VERIFY", default=True),\n'
    "    # Experiment: 1 + K turns the static verify pass on for any model on the default RPA v3 kernel.\n"
    f'    "{NAME}": env_int("{NAME}", 0),\n',
)
edit(
    envs,
    "    TPU_SPEC_STATIC_VERIFY: bool = True\n",
    f"    TPU_SPEC_STATIC_VERIFY: bool = True\n    {NAME}: int = 0\n",
)

idx = pkg / "layers" / "adapter" / "custom_ops" / "deepseek_v4" / "deepseek_v4_indexer.py"
edit(
    idx,
    """    if getattr(hf_config, "model_type", None) not in STATIC_VERIFY_MODEL_TYPES:
        return None
""",
    f"""    if getattr(hf_config, "model_type", None) not in STATIC_VERIFY_MODEL_TYPES:
        if not envs.{NAME}:
            return None
        if envs.{NAME} != spec.num_speculative_tokens + 1:
            raise ValueError(
                f"{NAME}={{envs.{NAME}}} must be num_speculative_tokens + 1 "
                f"({{spec.num_speculative_tokens + 1}})"
            )
        return envs.{NAME}
""",
)
s = idx.read_text()
if "from vllm_torchtpu import envs" not in s and "import vllm_torchtpu.envs as envs" not in s:
    assert "envs." in s, "indexer does not import envs"

att = pkg / "layers" / "core" / "attention_interface.py"
edit(
    att,
    """    def _ragged_paged_attention(*args):
        return func(
            *args,
            sm_scale=sm_scale,
            sliding_window=attention_chunk_size,
""",
    f"""    if envs.{NAME}:
        if use_hd64 or func is not ragged_paged_attention:
            raise NotImplementedError(
                "{NAME} needs the default RPA v3 kernel (not hd64 or batched)"
            )
        block_kwargs["chunk_prefill_size"] = envs.{NAME}

    def _ragged_paged_attention(*args):
        return func(
            *args,
            sm_scale=sm_scale,
            sliding_window=attention_chunk_size,
""",
)
print("patched", pkg)
