"""Patch vllm_torchtpu so the Gemma-4 MTP drafter loads its own (tied) lm_head.

Bug: `_load_mtp_draft_sharing_head` (spec_decode/eagle3.py) swaps the target's
embed_tokens into the draft *before* loading weights, then drops every
checkpoint tensor whose name contains a shared key. Gemma4MTP keeps its own
draft-dim lm_head (`has_own_lm_head = True`), but that head is tied to the
draft's original embed_tokens parameter, and the only checkpoint entry holding
it is `model.embed_tokens.weight`. That entry is dropped, so the lm_head stays
at its uninitialised value: every draft token is garbage and the acceptance
rate is 0 regardless of the target's dtype (BF16 or FP8).

Fix: when the kept lm_head is tied to the replaced embed_tokens, load the
checkpoint's embed_tokens tensor into `lm_head.weight` instead of dropping it.
Usage: python patch_mtp_head.py  (idempotent; uses the active interpreter's package)
"""

import pathlib

import vllm_torchtpu.spec_decode.eagle3 as m

p = pathlib.Path(m.__file__)
src = p.read_text()
MARK = "# PATCH(gemma4-mtp-tied-head)"
if MARK in src:
    print("already patched:", p)
    raise SystemExit(0)

old = """            def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Any:
                return model_load_weights(
                    (name, weight)
                    for name, weight in weights
                    if not any(key in name for key in shared_keys)
                )
"""
new = """            # PATCH(gemma4-mtp-tied-head): a kept lm_head tied to the replaced
            # embed_tokens still needs that checkpoint tensor.
            _kept_head = after.get("lm_head")
            _old_embed = before.get("embed_tokens")
            tied_head = (
                "embed_tokens" in shared_keys
                and "lm_head" not in shared_keys
                and _kept_head is not None
                and _old_embed is not None
                and getattr(_kept_head, "weight", None)
                is getattr(_old_embed, "weight", 1)
            )
            if tied_head:
                logger.info(
                    "MTP draft: lm_head is tied to its own embed_tokens; loading "
                    "the checkpoint embed_tokens into lm_head.weight."
                )

            def _filtered(weights):
                for name, weight in weights:
                    if tied_head and name.endswith("embed_tokens.weight"):
                        yield "lm_head.weight", weight
                    elif not any(key in name for key in shared_keys):
                        yield name, weight

            def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Any:
                return model_load_weights(_filtered(weights))
"""
assert src.count(old) == 1, "upstream code changed; patch anchor not found"
src = src.replace(old, new)
# is_unused_checkpoint_weight must not report the embed tensor as unused either.
old2 = """            ) or any(key in name for key in shared_keys)
"""
new2 = """            ) or (
                any(key in name for key in shared_keys)
                and not (tied_head and name.endswith("embed_tokens.weight"))
            )
"""
assert src.count(old2) == 1, "is_unused anchor not found"
src = src.replace(old2, new2)
p.write_text(src)
print("patched:", p)
