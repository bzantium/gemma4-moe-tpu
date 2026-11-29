# Print one line per vllm bench serve result in ~/res (run.concurrency, then the key metrics).
import json,glob,os
K=('max_concurrency','completed','duration','output_throughput','total_token_throughput','median_ttft_ms','p99_ttft_ms','median_tpot_ms','p99_tpot_ms','median_itl_ms')
for f in sorted(glob.glob(os.path.expanduser('~/res/*.c*.json'))):
    d=json.load(open(f)); print(os.path.basename(f)[:-5].ljust(22), *[str(round(d.get(k) or 0,1)).rjust(8) for k in K])
