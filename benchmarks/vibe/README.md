# Run this branch on the VIBE CPU benchmark

The [patch](rinnd.patch) applies to the [VIBE checkout used for testing](https://github.com/vector-index-bench/vibe/tree/56586327f385f60c582504ad6427309eec3ca9f3).
It updates `vibe/algorithms/rinnd/{config.yml,module.py,image.def}`.
The image builds the [tested RINND source](https://github.com/lmcinnes/rinnd/commit/a182a22beddd1b70e37b9e8bd918425d69efcbae)
with native CPU instructions. It uses the ordinary Python package. The
package still reports version 0.5.2, so use the commit and the API check
below to identify the build.

From a checkout of this RINND branch on the benchmark machine, use a
fresh VIBE directory. This keeps the previous results and completion
markers separate. Reuse the existing HDF5 files in the new VIBE
`data/` directory if available. Build and run on matching CPU hardware.
Allow enough RAM for both the VIBE input arrays and the index. On
MUVERA the learn vectors alone occupy 25.4 GiB. VIBE loads them into
memory, and the index needs its own padded representation while
constructing the query tree. Avoid concurrent builds on a small host.

~~~sh
patch_file="$PWD/benchmarks/vibe/rinnd.patch"
git clone https://github.com/vector-index-bench/vibe.git ../vibe-rinnd
cd ../vibe-rinnd
git checkout --detach 56586327f385f60c582504ad6427309eec3ca9f3
git apply --check "$patch_file" && git apply "$patch_file"
./install.sh --algorithm rinnd --force
singularity exec images/rinnd.sif python -c 'import rinnd, inspect; print(inspect.signature(rinnd.RINND.query_one_indices_quantized))'
python3 run.py --dataset llama-128-ip --algorithm rinnd-sq --count 100 --parallelism 1
~~~

The printed signature should include `expansion_budget`. If you apply the
patch in an existing VIBE checkout, rebuild the image and use a separate
results directory. VIBE can reuse pre-existing SQ8 radius measurements
when it sees their completion markers. Using `run.py --force` overwrites
matching measurements.

~~~sh
for dataset in yi-128-ip cqadupstack-lemur-2048-ip cqadupstack-muvera-5120-ip; do
    python3 run.py --dataset "$dataset" --algorithm rinnd-sq --count 100 --parallelism 1
done
~~~

## Configuration

The IP matrix has the same six builds (20, 30 and 50 neighbors, each
with SQ8 or SQ4) and 32 explicit query settings per build. Twelve
retain epsilon stopping and 20 pair a budget with a width. Four of the
epsilon settings (ε .005 with widths 600, 800 and 1,200, and ε .0075
with width 150) keep recall above 97% reachable: without them the
measured throughput there fell by up to 40% on LeMUR and 16% on Yi on
an Ice Lake Xeon. Both
precisions use the same YAML list. The adapter sees positional pairs for
epsilon searches and triples for expansion budgets. The width sets both
candidate and rerank widths, so every finalist is rescored from the FP16
rows. All queries run individually on the calling thread with
`n_jobs=1`. The adapter uses no dataset names or test labels.

The `sq4-aware` entry requests ordinary SQ4 with `query_aware_sq4=True`
when VIBE supplies a learn split. Without a sample it falls back to
ordinary SQ4. SQ8 and SQ4 both retain graph and tree adaptation. The
adapter accepts the existing FP32 and non-IP settings unchanged.

The adapter reads `{epsilon: 0.0, candidate_width: 120, expansion_budget: 264}`
as a limit of 264 vertex expansions with 120 finalists. Omit the
`expansion_budget` key for a radius search. Keep the key order in
the patch because VIBE turns each mapping into a positional list.
The [local measurements](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/mips-public.md) identify which points to
look for near 95% recall@100. The same settings apply to every IP file.

If you already applied the patch from RINND commit `5ee9c50`, only
the YAML changed since then. To update that checkout, run these
commands from the latest RINND checkout, adjusting the VIBE path if
needed. Both patches are restricted to the RINND configuration.

~~~sh
config=vibe/algorithms/rinnd/config.yml
git show 5ee9c50:benchmarks/vibe/rinnd.patch | git -C ../vibe-rinnd apply --reverse --include="$config" -
git -C ../vibe-rinnd apply --include="$config" "$PWD/benchmarks/vibe/rinnd.patch"
~~~

## Check the integration locally

With the wheel, NumPy and h5py installed, run the following from RINND.
It uses VIBE's parser and checks every IP query argument group against
the public API on a small fixture, including switching back to epsilon.
The optional dataset run also requires VIBE's Python dependencies and
uses its CPU `run_individual_query` function.

~~~sh
python benchmarks/check_vibe_mips.py ../vibe-rinnd
python benchmarks/check_vibe_mips.py ../vibe-rinnd --dataset ../vibe-rinnd/data/llama-128-ip.hdf5 \
    --neighbors 30 --arm sq4-aware --runs 3 > llama.json
~~~
