# VM1 after q1e: kernel / settings sweep from the XProf analysis. INT8 (FP8 checkpoint requantized), TP4+EP, r256.
# Private package copy (~/kp/pkg = installed package + rpa_decode_blocks_patch.py) via PYTHONPATH; site-packages untouched.
until grep -q Q1EDONE ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
[ -f ~/kp/pkg/vllm_torchtpu/envs.py ] || { mkdir -p ~/kp/pkg && cp -r $SP/vllm_torchtpu ~/kp/pkg/ && ~/venv/bin/python ~/rpa_decode_blocks_patch.py ~/kp/pkg; }
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "$K" r256 w4k-i8-base $EP
X "$K TPU_RPA_DECODE_BLOCKS=8192,512" r256 w4k-i8-rpa8192x512 $EP
X "$K" r256 w4k-i8-mml1k $EP --max-model-len 1024
X "$K TPU_MOE_SKIP_PADDED_TOKENS=1" r256 w4k-i8-skippad $EP
X "$K TPU_SAMPLER_TOPK_CANDIDATES=128" r256 w4k-i8-topk128 $EP
X "$K TPU_RPA_DECODE_BLOCKS=1024,512" r256 w4k-i8-rpa1024x512 $EP
X "$K TPU_RPA_DECODE_BLOCKS=2048,256" r256 w4k-i8-rpa2048x256 $EP
echo Q1KDONE >> ~/res/status
