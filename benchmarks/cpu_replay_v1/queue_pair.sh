#!/usr/bin/env bash
# Run from the project root with two CPUs in the affinity mask and a read-only BONES store.
set -euo pipefail
umask 077
if [[ $# != 5 ]]; then
    echo 'Usage: bash queue_pair.sh WORK STORE XML SEED1_RUN SEED2_RUN' >&2
    exit 2
fi
py=$PWD/.venv/bin/python
work=$(realpath -m "$1")
store=$(realpath "$2")
xml=$(realpath "$3")
seeds=("" "$(realpath "$4")" "$(realpath "$5")")
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$py" -c 'import os,sys; sys.exit(0 if len(os.sched_getaffinity(0)) == 2 else "Pin the process to two CPUs")'
mkdir "$work"
ckpt=ckpt_002880.npz

measure_pair() {
    local round=$1 n seed src dst d target
    shift
    for n in "$@"; do
        d=$round/$n
        for seed in 1 2; do
            src=${seeds[$seed]}
            dst=$d/s$seed
            target=$dst/eval/$ckpt
            mkdir -p "$target" "$dst/weights"
            cp "$src"/{run,checkpoints}.json "$dst/"
            cp "$src/weights/$ckpt" "$dst/weights/"
            cp "$src/eval/$ckpt"/{policy.onnx,export.json,policy.check.npz,jax-replay-parity.json,jax-parity.json} "$target/"
            "$py" -m mimicplayground.cli queue add "$d/q" "$dst" --store "$store" \
                --stage dev --select "$ckpt" --xml "$xml" --python "$py" --batch 96 > "$d/add$seed.json"
        done
        echo START "$n" "$(date +%s.%N)"
        "$py" -m mimicplayground.cli queue run "$d/q" --workers 2 --reserve-cpus 0 \
            --reserve-mib 12288 --worker-mib 2048 --memory-wait-seconds 120 \
            --parallel-jobs "$n" --cache-selections > "$d/out.json"
        echo DONE "$n" "$(date +%s.%N)"
        "$py" -c 'import json,sys
if json.load(open(sys.argv[1]))["counts"] != {"done": 2}:
    sys.exit("Expected two completed jobs. Inspect the private queue.")' "$d/out.json"
    done
}

mkdir "$work"/{first,second}
measure_pair "$work/first" 2 1 > "$work/first/main.log" 2>&1
measure_pair "$work/second" 1 2 > "$work/second/main.log" 2>&1
"$py" benchmarks/cpu_replay_v1/queue_pair.py "$work/first" "$work/second" \
    --reference "${seeds[1]}" "${seeds[2]}" --out "$work/queue-pair.json"
