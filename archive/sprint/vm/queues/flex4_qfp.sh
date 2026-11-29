# Flex after qfx: XProf of MTP k=3 (decode fix + skip), mixed verify path vs static verify pass. Marker: QFP1129DONE.
until grep -q QFX1129DONE ~/res/status; do sleep 30; done
cd ~
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$K" prof w4k-i8-fix-mtp3-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-prof
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" prof w4k-i8-fix-mtp3-sv-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-sv-prof
echo QFP1129DONE >> ~/res/status
