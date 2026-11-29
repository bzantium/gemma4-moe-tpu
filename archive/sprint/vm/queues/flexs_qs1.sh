# qs1: (B) final configuration, no MTP / k=3 / k=7, ShareGPT twice on one server (sg, sg2) plus GSM8K with a working
# drafter; (A) the blog's "Try it yourself" block verbatim in a fresh venv; (C) XProf of k=3 with accepted drafts. Marker: QS1DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4s.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$B" "sg sg2 gsm" s-best $EP
X "$B" "sg sg2 gsm" s-best-mtp3 $EP $M "$(S 3)"
X "$B" "sg sg2 gsm" s-best-mtp7 $EP $M "$(S 7)"
grep -q "^tryit done" ~/res/status || bash ~/tryit.sh
X "$B" prof s-best-mtp3-prof $EP $M "$(S 3)" $PF $HOME/prof/s-best-mtp3-prof
echo QS1DONE >> ~/res/status
