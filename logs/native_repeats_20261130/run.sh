#!/bin/bash
set -euo pipefail
project="$PWD"
root="$PWD/logs/native_repeats_20261130"
py="$PWD/logs/historical_runtime_audit_20261129/torch21/bin/python"
exec 9>"$project/logs/historical_protocol_20261126/runner.lock"
flock -n 9
cd "$root/src"
unset PL_GLOBAL_SEED PL_SEED_WORKERS
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
for trial in first second; do
    test ! -d "logs/hmpear_mmfi_cvpr/$trial"
    mkdir -p "$root/$trial"
    NATIVE_REPLAY_ROOT="$root" NATIVE_TRIAL="$trial" PYTHONPATH="$root/boot" CUDA_VISIBLE_DEVICES=0,1 \
        "$py" -u main.py -g 2 -n 1 -w 8 -b 64 -e 16 --ours --exp_name hmpear_mmfi_cvpr \
        -c cfg/exp/cvpr/hmpear_mmfi.yml --version "$trial" > "$root/$trial/run.log" 2>&1
done
