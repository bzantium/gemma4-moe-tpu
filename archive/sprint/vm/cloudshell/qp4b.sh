# Extra v6e-4 (tpu-v6e-4p), stage 3 from the END of q12.sh: BF16 first, then ShareGPT k=4 and k=2. par.sh copies "done" lines to the main node.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
E=USE_MOE_SPARSE_CORE=0; M="--gpu-memory-utilization 0.6 --speculative-config"; T="--tensor-parallel-size 4 --enable-expert-parallel"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'; B="$E MODEL=google/gemma-4-26B-A4B-it"
H=~/.cache/huggingface/hub; export HF_XET_HIGH_PERFORMANCE=1
rm -rf $H/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic; ~/venv/bin/hf download google/gemma-4-26B-A4B-it > ~/res/bf16_dl4p.txt 2>&1
X "$B" "r256 sg" w4x-bf16-tp4-ep-mtp1 $T $M "${S}1}"
X "$B" "r256 sg" w4x-bf16-tp4-ep $T
rm -rf $H/models--google--gemma-4-26B-A4B-it; ~/venv/bin/hf download RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic >/dev/null 2>&1
X $E "sg sgt0" w4x-tp4-ep-mtp4 $T $M "${S}4}"
X $E "sg sgt0" w4x-tp4-ep-mtp2 $T $M "${S}2}"
echo PDONE >> ~/res/status
