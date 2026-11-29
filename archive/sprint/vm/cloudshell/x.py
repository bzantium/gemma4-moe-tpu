# Summarise vllm bench serve JSONs: run.cN output_tok_s median_ttft p99_ttft median_tpot p99_tpot median_itl (ms)
import json,glob,sys,os
for f in sorted(glob.glob(sys.argv[1]+'/*.c*.json')):
  d=json.load(open(f)); n=os.path.basename(f)[:-5]; print(n, *[round(d[k]) for k in ['output_throughput','median_ttft_ms','p99_ttft_ms','median_tpot_ms','p99_tpot_ms','median_itl_ms']])
