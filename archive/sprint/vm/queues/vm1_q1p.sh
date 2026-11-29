# VM1: XProf traces (FP8 started by the first q1p), then INT8 and BF16.
while pgrep -f "run4x.sh w4x-fp8-prof" >/dev/null; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "USE_MOE_SPARSE_CORE=0" "prof" w4x-fp8-prof $EP $PF $HOME/prof/w4x-fp8-prof
X "$I8R" "prof" w4x-i8-prof $EP $PF $HOME/prof/w4x-i8-prof
X "$BF" "prof" w4x-bf16-prof $EP $PF $HOME/prof/w4x-bf16-prof
echo Q1PDONE >> ~/res/status
