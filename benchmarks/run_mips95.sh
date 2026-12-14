#!/usr/bin/env bash
# Run from the repository root with two extension directories on disk.
set -eu
: "${RELEASE:?Set RELEASE to the ordinary extension directory}"
: "${TRIAL:?Set TRIAL to the bench-internals extension directory}"
python=${PYO3_PYTHON:-python3}
out=${OUT:-target/mips95/results}
data=${VIBE:-.data/vibe}
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=8
export PYTHONPATH="$TRIAL:$PWD/benchmarks"
mkdir -p "$out"

measure_mips() {
    local base="$out/$1"
    shift
    if [ -e "$base.json" ]; then
        echo "Record already exists at $base.json. Select a fresh OUT directory." >&2
        exit 1
    fi
    "$python" "$@" >"$base.tmp"
    mv "$base.tmp" "$base.json"
}

for name in llama yi; do
    for stage in rank penalty scale; do
        label=$stage
        if [ "$stage" = rank ]; then label=p1; fi
        measure_mips "$label-$name" benchmarks/mips95.py "$data/$name-128-ip.hdf5" --stage "$stage"
    done
done
for seed in 17011 17032 17053; do
    for name in llama yi; do
        measure_mips "batch-$name-$seed" benchmarks/mips95.py "$data/$name-128-ip.hdf5" \
            --stage batch --split confirmation --seed "$seed"
    done
done

for job in llama-30 llama-20 llama-50 yi-30; do
    measure_mips "scan-$job" benchmarks/mips95.py "$data/${job%-*}-128-ip.hdf5" \
        --stage scan --neighbors "${job#*-}"
done

compare_mips() {
    local stage=$1 name=$2 n=$3 seed=$4 arm=$5 src=$TRIAL
    shift 5
    if [ "$arm" = release ]; then src=$RELEASE; fi
    PYTHONPATH="$src:$PWD/benchmarks" measure_mips "$stage-$name-$n-$seed-$arm" \
        benchmarks/mips95_confirmation.py "$data/$name-128-ip.hdf5" "$arm" --neighbors "$n" --seed "$seed" "$@"
}

for job in llama-30 llama-20 yi-30 llama-50; do
    for seed in 18013 18034 18057; do
        case "$seed" in
            18013) order="rank8 release sq8" ;;
            18034) order="sq8 rank8 release" ;;
            18057) order="release sq8 rank8" ;;
        esac
        for arm in $order; do
            compare_mips confirm "${job%-*}" "${job#*-}" "$seed" "$arm"
        done
    done
done
(
    export RAYON_NUM_THREADS=1
    for n in 30 20; do
        for arm in release rank8 sq8; do
            compare_mips one llama "$n" 42 "$arm" --jobs 1 --split all --runs 5
        done
    done
)
"$python" benchmarks/summarize_mips95.py "$out"
