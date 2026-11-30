#!/bin/bash
set -euo pipefail
r=logs/historical_protocol_20261126
d=logs/native_repeats_20261130
py=logs/historical_runtime_audit_20261129/torch21/bin/python
legacy=/home/zpengac/miniforge3/envs/mm/bin/python
tag=mmfi_seed3407_seeded_cu121_init_first
exec 9>"$r/runner.lock"
flock 9
test ! -e "$r/$tag"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3
export TORCH_EXTENSIONS_DIR="$PWD/$r/extensions" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 PATH="/usr/local/cuda-12.8/bin:$PATH"
args=(-u "$d/init_crossover.py" mmfi --seed 3407 --seeded-runtime)
CUDA_VISIBLE_DEVICES=0,1 "$py" "${args[@]}" --verify-batches a > "$d/crossover_verify.log" 2>&1
for rank in 0 1; do
    cmp "$r/${tag}_verify_a/batches_rank$rank.json" "$r/mmfi_seed3407_seeded_cu121_verify_a/batches_rank$rank.json"
done
CUDA_VISIBLE_DEVICES=0,1 "$py" "${args[@]}" > "$d/crossover_train.log" 2>&1
CUDA_VISIBLE_DEVICES=0 "$legacy" "${args[@]}" --test mmfi --eval-seed 3407 > "$d/crossover_test_mmfi.log" 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES=1 "$legacy" "${args[@]}" --test mmbody --eval-seed 3407 > "$d/crossover_test_mmbody.log" 2>&1 &
p2=$!
wait "$p1"
wait "$p2"
/home/zpengac/miniforge3/envs/emdul/bin/python "$r/summarize.py" mmfi 3407 _seeded_cu121_init_first
