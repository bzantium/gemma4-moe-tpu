#!/bin/bash
# Load the Gemma 4 MTP drafter's tied LM head (vllm-project/vllm-torchtpu#3864, minimal form).
# Run inside the venv that has vllm-torchtpu installed. Safe to run twice.
set -e
S=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
E=$S/vllm_torchtpu/spec_decode/eagle3.py
G=$S/vllm/model_executor/models/gemma4_mtp.py
# 1. Stop dropping the drafter's own embed_tokens tensor when sharing the target's embedding.
sed -i 's/any(key in name for key in shared_keys)$/any(key in name for key in shared_keys if key != "embed_tokens")/' $E
# 2. Map that tensor onto the drafter's LM head, which it is tied to.
grep -q '"model.embed_tokens.": "lm_head."' $G || \
  sed -i 's/"pre_projection.": "model.pre_projection.",/&\n            "model.embed_tokens.": "lm_head.",/' $G
grep -q 'key != "embed_tokens"' $E && grep -q '"model.embed_tokens.": "lm_head."' $G && echo "MTP head patch applied"
