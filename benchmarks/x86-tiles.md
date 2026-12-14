# Local joins on Intel and AMD

The optimization has two separable parts. The sampling and handoff
schedule changes how many pairs reach each scorer. Tiling changes how
much work the CPU does per pair. A reduction in pair count is portable
in principle, but the relative cost of FP32 joins, code scoring and
memory access can change the winning precision schedule. Even on
the M2 Max, SQ8 traded more FP32 work for fewer total pairs on Yi
and Llama. See the [paired policy study](precision-policy.md).

## Register pressure

In the [strip loop](../crates/rinnd-core/src/nndescent/progressive.rs),
each pair has its own vector accumulator. A 4×4 tile needs 16 before
accounting for codes, weights, masks and temporary results. SQ4 can
reuse each pair of decoded nibble planes across the queries. SQ8
benefits from reusing target loads. Both preserve the existing replay
order, so the resulting neighbor graph should be bit-identical
when only the tile shape changes on a given CPU.

[AArch64 Neon](https://developer.arm.com/community/arm-community-blogs/b/operating-systems-blog/posts/arm-neon-programming-quick-reference)
and [AVX-512 in 64-bit mode](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-avx-512-instructions.html)
each have 32 architectural vector registers. VEX-encoded AVX2 and AVX-VNNI
have 16. Physical register renaming cannot supply more architectural
register names to the compiler. With a VNNI instruction, the unsigned
code bytes multiply signed weights directly. Arm's signed dot product
uses a bias correction for SQ8. The x86 implementation uses the
[non-saturating dot product](https://doc.rust-lang.org/stable/core/arch/x86_64/fn._mm512_dpbusd_epi32.html).

### What the compiler actually emitted

I compiled the Rust tile bodies with runtime row lengths using
rustc 1.100.1, opt-level 3, for x86_64-apple-darwin. The table counts
distinct vector register names and stack memory references in the
inner accumulation loop of standalone wrappers. It excludes the
function prologue, horizontal reduction, and all caller overhead.
The 4-row YMM variants are diagnostic instantiations only.

| Instruction set | Codes | Shape | Registers | Stack references per loop |
| --- | --- | --- | ---: | ---: |
| AVX-512 VNNI | SQ4 | 4×4 | 27 | 0 |
| AVX-512 VNNI | SQ8 | 4×4 | 21 | 0 |
| AVX-VNNI | SQ4 | 4×4 | 16 | 52 |
| AVX-VNNI | SQ4 | 2×4 | 15 | 0 |
| AVX-VNNI | SQ8 | 4×4 | 16 | 12 |
| AVX-VNNI | SQ8 | 2×4 | 11 | 0 |
| AVX2 | SQ4 | 2×4, first attempt | 16 | 4 |
| AVX2 | SQ4 | two 2×2 blocks | 14 | 0 per block |
| AVX2 | SQ8 | 4×4 | 16 | 14 |
| AVX2 | SQ8 | 2×4 | 12 | 0 |

For SQ4 on AVX2 the split reloads the weights for the second pair of
columns but avoids spilling live accumulators. The available register
count alone does not predict which is faster. The compiler, operand
layout, load bandwidth and CPU generation matter. For example, AMD
documents different internal vector datapaths on
[EPYC Zen 4](https://www.amd.com/content/dam/amd/en/documents/products/epyc/4th-gen-epyc-processor-architecture-white-paper.pdf#page=9)
and [EPYC Zen 5](https://www.amd.com/en/blogs/2025/leadership-hpc-performance-with-5th-generation-amd.html).

### Estimating where to start

[LLVM MCA](https://llvm.org/docs/CommandGuide/llvm-mca.html) 22.1
modeled the generated loops. These are theoretical reciprocal throughputs,
in cycles per 1,024 scalar byte products, normalized for compiler
unrolling. They exclude cache misses, pointer gathering, short-list
padding, reductions and update emission. They only compare the modeled
inner loops. A 1×4 VNNI loop uses a one-row tile instantiation.

| CPU model | ISA | SQ4, 1 → 2 → 4 rows | SQ8, 1 → 2 → 4 rows |
| --- | --- | ---: | ---: |
| Ice Lake server | AVX-512 VNNI | 16 → 12 → 10 | 10.4 → 8 → 8 |
| Sapphire Rapids | AVX-512 VNNI | 24 → 20 → 18 | 16 → 16 → 16 |
| Zen 4 | AVX-512 VNNI | 36 → 34 → 33 | 32 → 32 → 32 |
| Alder Lake | AVX-VNNI | 24 → 20 → 23.5 | 16 → 16 → 16 |

The strongest case for testing 4×4 on x86 is SQ4 on AVX-512 VNNI.
For SQ8 the model often predicts no extra arithmetic throughput over
2×4. Larger tiles may still help cache traffic. At 129 dimensions,
SQ4 has two padded 64-byte blocks, so setup and reductions can outweigh
a gain in the inner loop. Wider rows should be tested separately.

## Implementation and validation

Release defaults are unchanged. AVX-512 VNNI already had optional
4×4 and 2×4 paths. The new [256-bit kernels](../crates/rinnd-core/src/distance/int_dot/tiles256.rs)
can be enabled with the `x86-tiles` Cargo feature. They are also
available in x86-64 tests and `bench-internals` builds.

- With [AVX-VNNI](https://doc.rust-lang.org/stable/core/arch/x86_64/fn._mm256_dpbusd_avx_epi32.html),
  use 2×4 for both precisions, decoding each SQ4 row once per two queries.
- On AVX2 without VNNI, each pair of SQ4 nibbles times signed bytes
  fits in a signed 16-bit word. Its range is −3,840 to 3,810. Even
  the sum of the two planes fits. The implementation uses
  [VPMADDUBSW followed by widening accumulation](https://cdrdv2-public.intel.com/821612/248966-Optimization-Reference-Manual-V1-050.pdf#page=299).
  Full SQ8 can give −65,280 in a single pair. Widening both operands
  before VPMADDWD avoids saturation and preserves the score.
- The Mac translated an x86-64 executable but advertised neither AVX2
  nor VNNI. For an additional functional check, the optimized LLVM IR
  from the Rust wrappers was retargeted to Arm, replacing four x86
  intrinsics by vector arithmetic including signed saturation. All
  3,456 calls matched direct int32 products across random, extreme and
  unaligned inputs. The hardware-gated Rust tests are still necessary
  to check actual instruction execution.

## Detecting the hardware

The selector uses one code path for both native and portable builds.
Enable the experiment with `--features x86-tiles` on either crate.
The feature is separate from the precision policy. These are the
choices when enabled.

| Features visible to this process | Selected implementation | Query rows × targets |
| --- | --- | --- |
| AArch64 dotprod | NEON dot product, also used by default | 4×4 |
| x86-64 AVX-512F + BW + VNNI | AVX-512 VNNI | 4×4 |
| x86-64 AVX2 + AVX-VNNI | VEX dot product | 2×4 |
| x86-64 AVX2 | Widened SQ8 or unpacked SQ4 | 2×4, split for SQ4 |
| Other | Existing untiled scorer | Off |

The [detection code](../crates/rinnd-core/src/distance/int_dot.rs) uses
Rust's [CPU feature macros](https://doc.rust-lang.org/std/macro.is_x86_feature_detected.html).
A check for a feature enabled at compile time becomes true. A portable
binary can check the features exposed by the running OS and CPU. The
encoder caches the verified backend, then the builder selects one strip
height for the code phase. Neither the strip loop nor the tile functions
re-detect the ISA. Ordinary fallback distance routines have their own
existing dispatch. `build_stats["join_tile_kernel"]` and
`build_stats["join_tile_rows"]` show the chosen path. They describe
the configured scorer. Short lists and tails can use ordinary scoring.

I cross-compiled the isolated selector for eight targets. Ice Lake
Server, Zen 4, Zen 5 and Apple M2 reduced the width calculation to
returning 4. Haswell, Zen 3 and Alder Lake had a minimum width of 2
and could still test for wider features at runtime. Generic x86-64
retained runtime detection and the untiled fallback.

```sh
# Local native build. All crates may use the build machine's features.
RUSTFLAGS="-C target-cpu=native" cargo build --release -p rinnd-core --features x86-tiles

# Portable build for different x86-64 machines, with runtime selection.
cargo build --release -p rinnd-core --features x86-tiles
```

The native binary can assume every instruction enabled globally by
`target-cpu=native`. Dynamic tile dispatch cannot make that binary
safe on an older CPU missing those instructions. For a distributed
wheel use a baseline CPU target, with specialized instructions confined
to [target-feature functions](https://doc.rust-lang.org/std/arch/index.html).

## Native benchmark

Build the release extension with `bench-internals`. Without `x86-tiles` or an explicit
benchmark override, x86 uses the pre-existing scorers. On
AVX-512 VNNI use tile heights 0, 2 and 4. On AVX2, with or without
AVX-VNNI, compare 0 and 2. The zero setting disables tiling. This
changes construction only. Search quantization stays fixed.

```sh
python benchmarks/progressive_vibe.py "$VIBE/yi-128-ip.hdf5" \
    --jobs 8 --sample 4096 --sample-seed 100499 --graph-hits \
    --truth-cache target/precision-policy/truth --runs 1 \
    --seeds 509 641 773 907 1031 --modes sq4 sq8 --tile-rows 0 auto
```

The runner rotates order and checks hashes for the complete graph
including distances, pruned graph, search tree, returned IDs and
reranked distances. It also compares update counts and recall hits.
For a graph-only comparison add `--graph-only`. On AVX-512 VNNI,
`--tile-rows 0 2 4` measures the smaller strip as well. The benchmark
build also accepts `RINND_SQ4_TILE` and `RINND_SQ8_TILE` independently
for experiments with `--handoff`. Leave them unset with `--tile-rows`.

Record actual wall time, graph generation time, the CPU model and
selected kernel. Repeat on a wide dataset as well as the short-vector
suite. Native results should decide whether any x86 default changes.
