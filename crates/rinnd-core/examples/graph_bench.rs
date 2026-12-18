//! Time a graph-only build (the UMAP-style path) and print one JSON line.
//!
//! Usage: graph_bench <data.f32> <n> <dim> <k> <seed> <forest> [out_indices.i32]
//!   forest = depth | bfs<W> (breadth-first, batch width W in 1..=8)
//! Candidate construction follows the build's features; with `blocked-candidates`,
//! RINND_BLOCKED_CANDIDATES=0 selects the original algorithm at runtime.
//! RINND_PROGRESSIVE=auto|sq4|sq8|1|0 selects early build precision
//! (default auto); RINND_CODE_TREES=1|0 whether a progressive build's
//! forest splits its codes (default 1); RINND_N_TREES the forest size (default the builder's);
//! RINND_CANDIDATE_CAP the candidate cap multiplier (default: the builder's, 1.5; 0 disables it);
//! RINND_N_ITERS sets the overall iteration limit across both precisions.
//! RINND_SINGLE_PASS=1 enables single-pass candidate sampling (default 0);
//! RINND_ONE_SIDED=0 disables per-endpoint threshold checks (default 1);
//! With --features bench-internals, RINND_SKIP_EMPTY_OLD=0 restores empty work,
//! RINND_SQ8_TILE=0|1|2|4 selects the old, 1x4, 2x4 or 4x4 join kernel,
//! RINND_SQ4_TILE=0|2|4 selects the original 1x4, 2x4 or 4x4 SQ4 kernel,
//! RINND_EMEANS_TREES replaces that many RP trees with e-means partitions,
//! RINND_EMEANS_STEPS sets mini-batches per split (0 for random prototypes).
//! RINND_STRIPED_OWNERS=0 contiguous-block vertex ownership for update
//! application (default 1: hashed stripes). RINND_CANDIDATE_CAP sets the
//! candidate cap multiplier (default 1.5; 0 disables the cap).

use rinnd_core::distance::SquaredEuclidean;
use rinnd_core::index::{NNDescentBuilder, DEFAULT_CANDIDATE_CAP_MULTIPLIER};
use rinnd_core::ProgressiveBuild;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: graph_bench <data.f32> <n> <dim> <k> <seed> <forest> [out.i32]");
        std::process::exit(2);
    }
    let n: usize = a[2].parse().unwrap();
    let dim: usize = a[3].parse().unwrap();
    let k: usize = a[4].parse().unwrap();
    let seed: u64 = a[5].parse().unwrap();
    let forest = a[6].as_str();
    let bytes = std::fs::read(&a[1]).unwrap();
    let data: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(data.len(), n * dim);

    let progressive = match std::env::var("RINND_PROGRESSIVE").as_deref() {
        Ok("1") | Ok("sq8") => ProgressiveBuild::Always,
        Ok("sq4") => ProgressiveBuild::Sq4,
        Ok("0") => ProgressiveBuild::Never,
        Ok("auto") | Err(_) => ProgressiveBuild::Auto,
        Ok(other) => panic!("RINND_PROGRESSIVE must be auto, sq4, sq8, 1 or 0, not {other}"),
    };
    let code_trees = std::env::var("RINND_CODE_TREES").map_or(true, |value| value != "0");
    let mut builder = NNDescentBuilder::new(&data, n, dim)
        .n_neighbors(k)
        .random_seed(seed)
        .progressive_build(progressive)
        .code_trees(code_trees);
    let cap: f32 = std::env::var("RINND_CANDIDATE_CAP")
        .map_or(DEFAULT_CANDIDATE_CAP_MULTIPLIER, |v| v.parse().expect("RINND_CANDIDATE_CAP must be a number"));
    let one_sided = std::env::var("RINND_ONE_SIDED").map_or(true, |v| v != "0");
    let single_pass = std::env::var("RINND_SINGLE_PASS").is_ok_and(|v| v == "1");
    builder = builder.candidate_cap_multiplier(cap).single_pass_candidates(single_pass).one_sided_updates(one_sided);
    if let Ok(trees) = std::env::var("RINND_N_TREES") {
        builder = builder.n_trees(trees.parse().expect("RINND_N_TREES must be an integer"));
    }
    if let Ok(iters) = std::env::var("RINND_N_ITERS") {
        builder = builder.n_iters(iters.parse().expect("RINND_N_ITERS must be an integer"));
    }
    builder = match forest {
        "depth" => builder.depth_first_tree_build(),
        f if f.starts_with("bfs") => builder.breadth_first_tree_batch_width(f[3..].parse().unwrap()),
        _ => panic!("forest must be depth or bfs<W>"),
    };
    let started = Instant::now();
    let result = builder.build_graph_with_distance(SquaredEuclidean, None);
    let wall = started.elapsed().as_secs_f64();
    let s = &result.stats.nn_descent;
    if let Some(path) = a.get(7) {
        std::fs::write(path, result.graph.indices.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    let sum = |v: &Vec<f64>| v.iter().sum::<f64>();
    let phase = |f: fn(&rinnd_core::nndescent::CandidateBuildStats) -> f64| s.candidate_phases.iter().map(f).sum::<f64>();
    println!(
        "{{\"forest_mode\":\"{}\",\"cand_mode\":\"{}\",\"n\":{},\"dim\":{},\"k\":{},\"seed\":{},\"wall\":{:.4},\
\"forest\":{:.4},\"leaf_init\":{:.4},\"candidates\":{:.4},\"cand_init\":{:.4},\"cand_forward\":{:.4},\"cand_reverse\":{:.4},\
\"cand_mark\":{:.4},\"generation\":{:.4},\"application\":{:.4},\"iters\":{},\"updates\":{:?},\
\"cap\":{},\"single_pass\":{},\"one_sided\":{},\"cand_occurrence\":{:.4},\"join_pairs\":{:?},\"emitted_updates\":{:?},\"distinct_join_pairs\":{:?},\"apply_imbalance\":{:?},\"striped_owners\":\"{}\",\
\"progressive\":\"{:?}\",\"code_trees\":{},\"code\":{:.4},\"progressive_bits\":{},\"progressive_bytes\":{},\"approximate_width\":{},\"approx_iters\":{},\"rescore\":{:.4},\"generation_per_iter\":{:?},\"first_candidates\":{:.6}}}",
        forest, std::env::var("RINND_BLOCKED_CANDIDATES").unwrap_or_else(|_| "default".into()),
        n, dim, k, seed, wall, s.forest_seconds, s.leaf_initialization_seconds, sum(&s.candidate_seconds),
        phase(|p| p.initialization_seconds), phase(|p| p.forward_seconds), phase(|p| p.reverse_seconds),
        phase(|p| p.mark_seconds), sum(&s.update_generation_seconds), sum(&s.update_application_seconds),
        s.updates.len(), s.updates, cap, single_pass, one_sided, phase(|p| p.occurrence_seconds), s.join_pairs, s.emitted_updates, s.distinct_join_pairs,
        s.apply_imbalance.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
        std::env::var("RINND_STRIPED_OWNERS").unwrap_or_else(|_| "1".into()), progressive, code_trees, s.code_seconds,
        s.progressive_bits, s.progressive_bytes, s.approximate_width, s.approximate_iterations, s.rescore_seconds,
        s.update_generation_seconds,
        s.candidate_seconds.first().copied().unwrap_or_default(),
    );
}
