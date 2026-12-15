#!/usr/bin/env bash
# From RINND, with the release wheel installed and a patched VIBE checkout.
set -eu
data=${1:?usage: bash benchmarks/run_mips_public.sh DATA_DIR VIBE_DIR OUTPUT_DIR}
vibe=${2:?missing patched VIBE checkout}
out=${3:?missing new output directory}
python=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=1
"$python" benchmarks/check_vibe_mips.py "$vibe"
mkdir -p "$out"
printf '%s\n' '[[264,120,0.0],[264,200,0.0],[288,120,0.0],[288,200,0.0],[null,150,0.002],[null,120,0.0025],[null,135,0.0025]]' > "$out/llama.json"
printf '%s\n' '[[320,120,0.0],[352,120,0.0],[352,250,0.0],[384,200,0.0],[384,250,0.0],[null,150,0.005],[null,200,0.0025]]' > "$out/yi.json"
printf '%s\n' '[[0.0,120,264],[0.0,200,264],[0.0,120,288],[0.0,200,288],[0.002,150]]' > "$out/grid-llama.json"
printf '%s\n' '[[0.0,120,320],[0.0,120,352],[0.0,250,352],[0.0,200,384],[0.0,250,384],[0.005,150]]' > "$out/grid-yi.json"

# One fresh build per process. Reuse only completed files when resuming.
record() {
    local dest="$out/$1"
    shift
    if [ ! -s "$dest.json" ]; then
        "$python" "$@" > "$dest.tmp"
        mv "$dest.tmp" "$dest.json"
    fi
}

export RAYON_NUM_THREADS=8
for seed in 42 21013 21034 21057; do
    order="aware sq8"
    if [ "$seed" = 21034 ]; then order="sq8 aware"; fi
    for n in 30 20 50; do
        for name in llama yi; do
            for arm in $order; do
                if [ "$seed" = 42 ]; then
                    record "sweep-$name-$n-$arm" benchmarks/mips_public.py \
                        "$data/$name-128-ip.hdf5" "$arm" --neighbors "$n"
                else
                    record "held-$name-$n-$seed-$arm" benchmarks/mips_public.py \
                        "$data/$name-128-ip.hdf5" "$arm" --neighbors "$n" --seed "$seed" \
                        --points "$out/$name.json" --split confirmation --runs 3 --warmup 32
                fi
            done
        done
    done
done

export RAYON_NUM_THREADS=1
for n in 30 20 50; do
    order="sq4-aware sq8"
    if [ "$n" = 20 ]; then order="sq8 sq4-aware"; fi
    for name in llama yi; do
        for arm in $order; do
            record "runner-$name-$n-$arm" benchmarks/check_vibe_mips.py "$vibe" \
                --dataset "$data/$name-128-ip.hdf5" --neighbors "$n" --arm "$arm" \
                --points "$out/grid-$name.json"
        done
    done
done

export RAYON_NUM_THREADS=8
for name in lemur-2048 muvera-5120; do
    extra=
    if [ "$name" = lemur-2048 ]; then extra=--compact; fi
    for arm in aware sq8; do
        record "wide-${name%-*}-$arm" benchmarks/mips_public_wide.py \
            "$data/cqadupstack-$name-ip.hdf5" "$arm" ${extra:+"$extra"}
    done
done
"$python" benchmarks/summarize_mips_public.py "$out"
"$python" benchmarks/check_vibe_mips.py "$vibe" --results "$out"
