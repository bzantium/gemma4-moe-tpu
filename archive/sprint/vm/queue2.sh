# EP retries: the default SparseCore ragged_gather_reduce v2 kernel asserts on v6e
# (num_row_partitions=16 must be <= num_simd_lanes=8), so try v3 and then SparseCore off.
until grep -q QUEUE_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
R RAGGED_GATHER_REDUCE_VERSION=v3 tp4-ep-v3 --tensor-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 tp4-ep-nosc --tensor-parallel-size 4 --enable-expert-parallel
if grep -q "^tp4-ep-v3 done" ~/res/status; then E=RAGGED_GATHER_REDUCE_VERSION=v3; X=v3; else E=USE_MOE_SPARSE_CORE=0; X=nosc; fi
R $E dp4-ep-$X --data-parallel-size 4 --enable-expert-parallel
R $E dp2-tp2-ep-$X --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE2_DONE >> ~/res/status
