#!/usr/bin/env bash
set -euo pipefail
root=logs/historical_protocol_20261126
audit=logs/historical_runtime_audit_20261129
tag=mmfi_seed3407_seeded_cu121
exec 9>"$root/runner.lock"
flock -n 9
trap 'status=$?; printf "%s %s\n" "$status" "$(date -Is)" > "$root/${tag}_exit_status"' EXIT
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
export CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3
export TORCH_EXTENSIONS_DIR="$PWD/$root/extensions" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 PATH="/usr/local/cuda-12.8/bin:$PATH"
old_python="$audit/torch21/bin/python"
legacy_python=/home/zpengac/miniforge3/envs/mm/bin/python
native_python=/home/zpengac/miniforge3/envs/emdul/bin/python
args=(-u "$root/replay.py" mmfi --seed 3407 --seeded-runtime)
test ! -e "$root/$tag"
for trial in a b; do
    printf '%s %s batch verification %s\n' "$(date -Is)" "$tag" "$trial"
    CUDA_VISIBLE_DEVICES=0,1 "$old_python" "${args[@]}" --verify-batches "$trial" \
        > "$root/${tag}_verify_${trial}.log" 2>&1
done
for rank in 0 1; do
    diff -u "$root/${tag}_verify_a/batches_rank$rank.json" "$root/${tag}_verify_b/batches_rank$rank.json"
done
printf '%s %s matching batch digests on both ranks\n' "$(date -Is)" "$tag"
printf '%s %s training\n' "$(date -Is)" "$tag"
CUDA_VISIBLE_DEVICES=0,1 "$old_python" "${args[@]}" > "$root/${tag}_train.log" 2>&1
printf '%s %s full testing\n' "$(date -Is)" "$tag"
CUDA_VISIBLE_DEVICES=0 "$legacy_python" "${args[@]}" --test mmfi --eval-seed 3407 > "$root/${tag}_test_mmfi.log" 2>&1 &
in_domain_pid=$!
CUDA_VISIBLE_DEVICES=1 "$legacy_python" "${args[@]}" --test mmbody --eval-seed 3407 > "$root/${tag}_test_mmbody.log" 2>&1 &
cross_domain_pid=$!
status=0
wait "$in_domain_pid" || status=1
wait "$cross_domain_pid" || status=1
test "$status" -eq 0
"$native_python" "$root/summarize.py" mmfi 3407 _seeded_cu121
