"""Let vllm-torchtpu 0.33.0 load compressed-tensors W8A8 INT8 checkpoints.

Usage: ~/venv/bin/python patches/patch_int8_ckpt.py   (idempotent)

Checkpoints such as amd/gemma-4-26B-A4B-it-w8a8-llmcompressor store channel-wise symmetric INT8
weights (one scale per output channel) for every Linear, experts included. On 0.33.0 the dense
layers fail with "VllmCompressedTensorsW8A8Int8 is not implemented yet", and the MoE layers with
"Unsupported TPU FusedMoe scheme".

The FP8 path already handles the same layout for FP8 channel-wise checkpoints: it loads the
checkpoint weight and scale, dequantizes to float32 and requantizes into the runtime format
(MOE_REQUANTIZE_WEIGHT_DTYPE / REQUANTIZE_WEIGHT_DTYPE). The only difference for INT8 is the
dtype of the checkpoint weight parameter, so this patch reuses that path and allocates the
weight as int8. Run the server with MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8:
both default to FP8, so without them the INT8 checkpoint is requantized to FP8, the slow format on v6e.

With per-channel INT8 as the runtime format (no block size), the round trip through float32 is exact
only for channels whose largest value is +-127. Any other channel is rescaled to the full INT8 range,
so the weights are close to, but not exactly, the calibrated checkpoint. On GSM8K the difference was
within noise: 96.13% with this patch, against 96.21% (one problem of 1,319) when the values are kept.
vllm-project/vllm-torchtpu#3872, on top of the #3871 refactor, keeps them as they are and makes INT8
the default for this checkpoint. Once #3871 and #3872 are released, this patch and the two variables
are no longer needed.
"""

from __future__ import annotations

import pathlib
import sysconfig

PKG = (
    pathlib.Path(sysconfig.get_paths()["purelib"])
    / "vllm_torchtpu"
    / "layers"
    / "adapter"
    / "quantization"
)
MARK = "# int8-ckpt patch"


def patch(path: pathlib.Path, edits: list[tuple[str, str]]) -> None:
    text = path.read_text()
    if MARK in text:
        print("already patched:", path)
        return
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(
                f"{path}: expected one match for {old[:60]!r}, found {text.count(old)}"
            )
        text = text.replace(old, new)
    path.write_text(text)
    print("patched:", path)


# fp8.py: INT8 subclasses of the FP8 linear and MoE methods.
FP8_TAIL = f'''

{MARK}
def _as_int8(param: torch.nn.Parameter | None) -> None:
    """Re-allocate a checkpoint weight parameter as int8, keeping its loader attributes."""
    if param is not None:
        param.data = torch.empty_like(param.data, dtype=torch.int8)


class VllmInt8LinearMethodTPU(VllmFp8LinearMethodTPU):
    """Channel-wise INT8 checkpoint (compressed-tensors W8A8).

    Same dequantize -> requantize path as the FP8 channel-wise checkpoint; only the checkpoint
    weight dtype differs.
    """

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        _as_int8(getattr(layer, "weight", None))


class VllmInt8MoEMethodTPU(VllmFp8MoEMethodTPU):
    """Channel-wise INT8 MoE checkpoint; see VllmInt8LinearMethodTPU."""

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        _as_int8(getattr(layer, "w13_weight", None))
        _as_int8(getattr(layer, "w2_weight", None))
'''

CT = PKG / "compressed_tensors" / "compressed_tensors.py"
CT_EDITS = [
    (
        "from vllm_torchtpu.layers.adapter.quantization.fp8 import (\n    VllmFp8Config,\n    VllmFp8LinearMethodTPU,\n)",
        "from vllm_torchtpu.layers.adapter.quantization.fp8 import (\n    VllmFp8Config,\n    VllmFp8LinearMethodTPU,\n"
        f"    VllmInt8LinearMethodTPU,  {MARK}\n)",
    ),
    (
        "def _is_int4_w4aN(",
        f"""def _is_int8_channel(weight_quant: QuantizationArgs | None) -> bool:  {MARK}
    return (
        weight_quant is not None
        and weight_quant.type == QuantizationType.INT
        and int(weight_quant.num_bits) == 8
        and weight_quant.strategy == QuantizationStrategy.CHANNEL
        and weight_quant.symmetric
        and not weight_quant.dynamic
    )


def _is_int4_w4aN(""",
    ),
    (
        "    fp8_config = _build_fp8_config(weight_quant, input_quant)\n"
        "    return VllmFp8LinearMethodTPU(fp8_config, fp8_config.get_linear_config(layer))",
        "    fp8_config = _build_fp8_config(weight_quant, input_quant)\n"
        "    method = VllmInt8LinearMethodTPU if _is_int8_channel(weight_quant) else VllmFp8LinearMethodTPU\n"
        "    return method(fp8_config, fp8_config.get_linear_config(layer))",
    ),
    (
        "                if _is_weight_fp8(weight_quant):\n"
        "                    return _build_fp8_linear_method(layer, weight_quant, input_quant)",
        "                if _is_weight_fp8(weight_quant) or _is_int8_channel(weight_quant):\n"
        "                    return _build_fp8_linear_method(layer, weight_quant, input_quant)",
    ),
]

MOE = PKG / "compressed_tensors" / "compressed_tensors_moe" / "compressed_tensors_moe.py"
MOE_EDITS = [
    (
        "            _build_fp8_config,\n            _is_int4_w4aN,\n",
        f"            _build_fp8_config,\n            _is_int4_w4aN,\n            _is_int8_channel,  {MARK}\n",
    ),
    (
        "        # Fallback\n        raise RuntimeError(",
        f"""        # 4. Dispatch channel-wise INT8 MoE (compressed-tensors W8A8).  {MARK}
        if _is_int8_channel(weight_quant):
            from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmInt8MoEMethodTPU

            fp8_config = _build_fp8_config(weight_quant, input_quant)
            return VllmInt8MoEMethodTPU(
                fp8_config,
                quant_config.get_moe_config(layer),
                weight_scale_name="weight_scale",
            )
        # Fallback
        raise RuntimeError(""",
    ),
]


def main() -> None:
    fp8 = PKG / "fp8.py"
    text = fp8.read_text()
    if MARK not in text:
        fp8.write_text(text + FP8_TAIL)
        print("patched:", fp8)
    else:
        print("already patched:", fp8)
    patch(CT, CT_EDITS)
    patch(MOE, MOE_EDITS)


if __name__ == "__main__":
    main()
