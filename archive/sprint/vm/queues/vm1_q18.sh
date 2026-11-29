# VM1 stage 8: TPU check of the upstream INT8 PR (feat/ct-w8a8-int8) after q16.
# Restores the 0.33.0 files that patch_int8_ckpt.py edited, applies int8_ckpt.diff (no env vars needed),
# runs the quantization unit tests while the TPU is idle, then serves the AMD checkpoint: startup, r256, GSM8K.
until grep -q Q16DONE ~/res/status; do sleep 60; done
SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
cp -r ~/vm18/orig/. $SP/vllm_torchtpu/ && (cd $SP && patch -p1 --forward < ~/vm18/int8_ckpt.diff) > ~/res/int8pr.patch.log 2>&1 \
  && echo "int8pr patch ok" >> ~/res/status || { echo "INT8PR_PATCH_FAIL" >> ~/res/status; echo Q18DONE >> ~/res/status; exit; }
~/venv/bin/pip install -q pytest > /dev/null 2>&1
(cd ~/vm18 && ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_int8.py \
  tests/layers/adapter/quantization/test_compressed_tensors.py tests/layers/adapter/quantization/test_compressed_tensors_moe.py) \
  > ~/res/int8pr.pytest.log 2>&1; echo "int8pr pytest $(tail -1 ~/res/int8pr.pytest.log)" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
X "USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors" "r256 gsm" w4x-i8native-tp4-ep $EP
rm -rf ~/.cache/huggingface/hub/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
echo Q18DONE >> ~/res/status
