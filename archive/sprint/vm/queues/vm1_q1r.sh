# VM1 after the XProf queue: upstream PR #3872 review follow-up tests (private package copy).
until grep -q Q1PDONE ~/res/status; do sleep 30; done
if ! grep -q "^int8pr-r pytest" ~/res/status 2>/dev/null; then
  SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])'); rm -rf ~/pt && mkdir -p ~/pt/pkg && tar -xzf ~/pt.tgz -C ~/pt
  cp -r $SP/vllm_torchtpu ~/pt/pkg/ && (cd ~/pt/pkg && patch -p1 -s < ~/pt/src.diff) && (cd ~/pt && patch -p1 -s < tests.diff) > ~/res/int8pr-r.patch.log 2>&1
  ~/venv/bin/pip install -q pytest > /dev/null 2>&1
  (cd ~/pt && PYTHONPATH=~/pt/pkg ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_int8.py tests/layers/adapter/quantization/test_compressed_tensors.py tests/layers/adapter/quantization/test_compressed_tensors_moe.py tests/layers/adapter/quantization/test_fp8.py tests/compilation/test_tpu_compiler.py) > ~/res/int8pr-r.pytest.log 2>&1
  echo "int8pr-r pytest $(tail -1 ~/res/int8pr-r.pytest.log)" >> ~/res/status
fi
echo Q1RDONE >> ~/res/status
