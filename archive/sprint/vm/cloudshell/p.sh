# Applies the drafter lm_head fix (vllm-project/vllm-torchtpu#3864, minimal form) to an installed wheel.
S=~/venv/lib/python3.12/site-packages
sed -i 's/any(key in name for key in shared_keys)$/any(key in name for key in shared_keys if key != "embed_tokens")/' $S/vllm_torchtpu/spec_decode/eagle3.py
sed -i 's/"pre_projection.": "model.pre_projection.",/&\n            "model.embed_tokens.": "lm_head.",/' $S/vllm/model_executor/models/gemma4_mtp.py
grep -c 'key != "embed_tokens"' $S/vllm_torchtpu/spec_decode/eagle3.py; grep -A1 'model.pre_projection' $S/vllm/model_executor/models/gemma4_mtp.py
