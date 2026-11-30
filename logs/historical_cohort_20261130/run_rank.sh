#!/bin/bash
set -euo pipefail
d=logs/historical_cohort_20261130
r=logs/historical_protocol_20261126
tag=mmfi_seed3407_seeded_cu121_rank_shuffle
exec 9>"$r/runner.lock"
flock -n 9
test ! -e "$r/$tag"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
export CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3
export TORCH_EXTENSIONS_DIR="$PWD/$r/extensions" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 PATH="/usr/local/cuda-12.8/bin:$PATH"
args=(-u "$d/rank_replay.py" mmfi --seed 3407 --seeded-runtime)
CUDA_VISIBLE_DEVICES=0,1 logs/historical_runtime_audit_20261129/torch21/bin/python "${args[@]}" > "$d/train.log" 2>&1
py=/home/zpengac/miniforge3/envs/mm/bin/python
CUDA_VISIBLE_DEVICES=0 "$py" "${args[@]}" --test mmfi --eval-seed 3407 > "$d/test_mmfi.log" 2>&1 &
pid1=$!
CUDA_VISIBLE_DEVICES=1 "$py" "${args[@]}" --test mmbody --eval-seed 3407 > "$d/test_mmbody.log" 2>&1 &
pid2=$!
wait "$pid1"
wait "$pid2"
/home/zpengac/miniforge3/envs/emdul/bin/python "$r/summarize.py" mmfi 3407 _seeded_cu121_rank_shuffle
