//! NN-Descent algorithm implementation.
//!
//! This module implements the core NN-Descent algorithm for approximate
//! k-nearest neighbor graph construction.

#[cfg(feature = "bench-internals")]
mod allocation;
mod candidates;
mod degree;
mod handoff;
mod leaves;
#[cfg(feature = "bench-internals")]
mod join_experiment;
#[cfg(feature = "bench-internals")]
mod exposure;
#[cfg(feature = "bench-internals")]
mod priority;
#[cfg(feature = "bench-internals")]
mod refinement;
#[cfg(feature = "bench-internals")]
mod routes;
#[cfg(feature = "bench-internals")]
mod emeans;
pub mod progressive;
mod update;

pub use candidates::{CandidateBuildStats, CandidateSets};
pub use progressive::ProgressiveBuild;
pub use update::{apply_updates, UpdateArray};

use crate::distance::Distance;
use crate::heap::NeighborHeap;
use crate::rng::FastRng;
use crate::tree::build_rp_leaf_forest;
use crate::tree::projection;
#[cfg(not(feature = "hybrid-forest"))]
use crate::tree::build_breadth_first_leaf_forest;
#[cfg(feature = "hybrid-forest")]
use crate::tree::{build_hybrid_leaf_forest, build_space_forest, local_points_for, local_points_for_row_bytes, CodeSpace};

use rayon::prelude::*;

/// The name of a tiled local-join kernel. An alias, so that serde's derive
/// does not see the `'static` lifetime and require `'de: 'static`.
pub type TileKernelName = &'static str;

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NNDescentStats {
    pub forest_seconds: f64,
    pub leaf_initialization_seconds: f64,
    pub candidate_seconds: Vec<f64>,
    pub candidate_phases: Vec<CandidateBuildStats>,
    pub update_seconds: Vec<f64>,
    pub update_generation_seconds: Vec<f64>,
    pub update_application_seconds: Vec<f64>,
    pub updates: Vec<usize>,
    /// Local-join pairs per iteration: sum over vertices of nn(nn-1)/2 + nn*no
    /// for nn new and no old candidates (an upper bound on distances computed).
    pub join_pairs: Vec<usize>,
    /// Update records written to destination buckets per iteration.
    pub emitted_updates: Vec<usize>,
    /// Update application load imbalance per iteration: summed over rounds,
    /// the busiest owner thread's records over the mean (1 = balanced).
    pub apply_imbalance: Vec<f64>,
    /// Distinct unordered pairs among `join_pairs`, per iteration; only
    /// measured with `bench-internals` and `RINND_DISTINCT_PAIRS=1`.
    pub distinct_join_pairs: Vec<usize>,
    /// Bits per feature during progressive construction, or zero for exact builds.
    pub progressive_bits: u32,
    /// Selected SIMD path for tiled local joins, None when disabled.
    #[cfg_attr(feature = "serde", serde(with = "tile_kernel_name"))]
    pub join_tile_kernel: Option<TileKernelName>,
    /// Number of query rows per strip. Zero for the untiled scorer.
    pub join_tile_rows: usize,
    /// Slots per row before exact rescoring, or zero without a progressive stage.
    pub approximate_width: usize,
    /// Bytes in code and weight rows, records and code norms during construction.
    pub progressive_bytes: usize,
    /// Encoding the progressive build's codes (zero without one).
    pub code_seconds: f64,
    /// Iterations (the first ones) run on the codes.
    pub approximate_iterations: usize,
    /// Re-scoring the graph at each change of precision.
    pub rescore_seconds: f64,
    /// Optional SQ8 pass between SQ4 and FP32. These figures are included
    /// in approximate_iterations, code_seconds and rescore_seconds above.
    #[cfg(feature = "bench-internals")]
    pub intermediate_iterations: usize,
    #[cfg(feature = "bench-internals")]
    pub intermediate_width: usize,
    #[cfg(feature = "bench-internals")]
    pub intermediate_code_seconds: f64,
    #[cfg(feature = "bench-internals")]
    pub intermediate_rescore_seconds: f64,
    /// Up to this many nearest edges per heap were marked new at rescore.
    pub rescore_refresh: usize,
    /// Use sampled in-degree priorities and the early packed overlap filter.
    pub degree_weighting: bool,
    /// Configured initial sampling window, including automatic policies.
    pub initial_single_pass_rounds: usize,
    /// Whether the adaptive schedule was active on this build.
    pub adaptive_handoff: bool,
    /// Wall time of the SQ8 membership probe, zero if skipped.
    pub handoff_probe_seconds: f64,
    /// Fraction of eligible extra slots promoted into the top k by FP32.
    /// None when no full heap was sampled or the probe did not run.
    pub handoff_promoted_fraction: Option<f64>,
    /// Switched to FP32 after two SQ8 rounds on advice of the probe.
    pub handoff_early_sq8: bool,
    /// The adaptive rule ended refinement before convergence or the limit.
    pub handoff_stopped: bool,
}

/// Serializes [`NNDescentStats::join_tile_kernel`] by name and maps it back
/// to the kernel's static name on load.
#[cfg(feature = "serde")]
mod tile_kernel_name {
    use crate::distance::int_dot::DetectedKernel;

    pub fn serialize<S: serde::Serializer>(name: &Option<&'static str>, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(name, serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<&'static str>, D::Error> {
        let name: Option<String> = serde::Deserialize::deserialize(deserializer)?;
        name.map(|name| {
            DetectedKernel::TILE_NAMES.iter().copied().find(|&known| known == name)
                .ok_or_else(|| serde::de::Error::custom(format!("unknown join tile kernel {name:?}")))
        }).transpose()
    }
}

impl NNDescentStats {
    pub fn total_seconds(&self) -> f64 {
        self.forest_seconds
            + self.code_seconds
            + self.leaf_initialization_seconds
            + self.candidate_seconds.iter().sum::<f64>()
            + self.update_seconds.iter().sum::<f64>()
            + self.handoff_probe_seconds
            + self.rescore_seconds
    }
}

/// NN-Descent algorithm parameters.
#[derive(Clone, Debug)]
pub struct NNDescentParams {
    /// Number of neighbors to find
    pub n_neighbors: usize,
    /// Number of RP trees for initialization
    pub n_trees: usize,
    /// Maximum leaf size in RP trees
    pub leaf_size: usize,
    /// New and old candidates sampled per point each iteration, used as given
    /// (as pynndescent does; builders default to `min(60, n_neighbors)`)
    pub max_candidates: usize,
    /// Maximum iterations
    pub n_iters: usize,
    /// Convergence threshold (fraction of updates)
    pub delta: f32,
    /// Whether to use angular trees
    pub angular: bool,
    /// Maximum tree depth
    pub max_depth: usize,
    /// Verbose output
    pub verbose: bool,
    /// Precision of the early phases (see [`progressive`]).
    pub progressive: ProgressiveBuild,
    /// Whether a progressive build's (breadth-first) forest splits its
    /// codes, as pynndescent's does with `tree_codes="auto"`. Builds without
    /// a progressive phase always split the data.
    pub code_trees: bool,
    /// Keep each point in about `candidate_cap_multiplier * max_candidates`
    /// new-candidate lists per iteration at most (see
    /// [`CandidateSets::build_from_graph_capped`]); 0 disables the cap.
    /// Defaults to 1.5.
    pub candidate_cap_multiplier: f32,
    /// Use sampled in-degree priorities in all rounds and filter old
    /// candidates by packed overlap in rounds two and three. Off by default.
    pub degree_weighting: bool,
    /// Sample new edges once, favoring reverse candidates (experimental).
    pub single_pass_candidates: bool,
    /// Limit single-pass sampling to this many initial iterations, keeping
    /// the default precision schedule. Zero disables it.
    pub initial_single_pass_rounds: usize,
    /// Adapt the handoff and float stopping criterion on short progressive builds.
    /// Explicit single-pass sampling settings take precedence in this struct.
    pub adaptive_handoff: bool,
    /// Check each endpoint's threshold before queuing its update (default true).
    /// Packed local joins still use two-sided records.
    pub one_sided_updates: bool,
}

impl Default for NNDescentParams {
    fn default() -> Self {
        Self {
            n_neighbors: 30,
            n_trees: 8,
            leaf_size: 64,
            max_candidates: 60,
            n_iters: 10,
            delta: 0.001,
            angular: false,
            max_depth: 200,
            verbose: false,
            progressive: ProgressiveBuild::Auto,
            code_trees: true,
            candidate_cap_multiplier: 1.5,
            degree_weighting: false,
            single_pass_candidates: false,
            initial_single_pass_rounds: 0,
            adaptive_handoff: false,
            one_sided_updates: true,
        }
    }
}

impl NNDescentParams {
    pub fn new(n_neighbors: usize) -> Self {
        Self {
            n_neighbors,
            ..Default::default()
        }
    }
}

/// Run the NN-Descent algorithm to build a k-NN graph, initialized from the
/// leaves of a depth-first RP forest.
///
/// # Arguments
/// * `data` - Flattened data array (n_points × dim)
/// * `n_points` - Number of data points
/// * `dim` - Dimension of each point
/// * `distance` - Distance function
/// * `params` - Algorithm parameters
/// * `rng` - Random number generator (FastRng for performance)
///
/// # Returns
/// A `NeighborHeap` containing the k-nearest neighbors for each point.
pub fn nn_descent<D: Distance<f32> + Sync>(
    data: &[f32],
    n_points: usize,
    dim: usize,
    distance: &D,
    params: &NNDescentParams,
    rng: &mut FastRng,
) -> (NeighborHeap, NNDescentStats) {
    nn_descent_impl(data, n_points, dim, distance, params, rng, None)
}

/// Like [`nn_descent`]; with a batch width, the forest is built breadth first
/// (by the hybrid builder), `breadth_first_batch_width` trees per pass.
pub(crate) fn nn_descent_graph<D: Distance<f32> + Sync>(
    data: &[f32],
    n_points: usize,
    dim: usize,
    distance: &D,
    params: &NNDescentParams,
    rng: &mut FastRng,
    breadth_first_batch_width: Option<usize>,
) -> (NeighborHeap, NNDescentStats) {
    nn_descent_impl(data, n_points, dim, distance, params, rng, breadth_first_batch_width)
}

#[allow(clippy::too_many_arguments)]
fn nn_descent_impl<D: Distance<f32> + Sync>(
    data: &[f32],
    n_points: usize,
    dim: usize,
    distance: &D,
    params: &NNDescentParams,
    rng: &mut FastRng,
    breadth_first_batch_width: Option<usize>,
) -> (NeighborHeap, NNDescentStats) {
    use std::time::Instant;

    #[cfg(feature = "bench-internals")]
    let experiment = join_experiment::Schedule::from_env();
    let mut effective_max_candidates = params.max_candidates;

    // A progressive build encodes first: its forest can split the codes.
    let code_started = Instant::now();
    let sq4 = params.progressive == ProgressiveBuild::Sq4;
    let codes = progressive::code_kind(params.progressive, distance, n_points, dim, params.n_neighbors)
        .map(|kind| progressive::CodePairs::encode(data, dim, kind, sq4));
    let code_seconds = if codes.is_some() { code_started.elapsed().as_secs_f64() } else { 0.0 };

    let t_forest_start = Instant::now();

    let rp_trees = params.n_trees;
    #[cfg(feature = "bench-internals")]
    let rp_trees = rp_trees.checked_sub(emeans::option("RINND_EMEANS_TREES", 0))
        .expect("more e-means partitions than trees");
    // pynndescent builds the forest of wide data on a random projection, with
    // more trees, unless the forest splits a progressive build's codes.
    let splits_codes = params.code_trees && codes.is_some();
    let projected = projection::projects(params.progressive, distance.build_code_kind().is_some(), dim, splits_codes)
        .then(|| projection::project_for_trees(data, n_points, dim, rng.next_u64()));
    let (tree_data, tree_dim, n_trees) = match &projected {
        Some(projected) => (&projected[..], projection::TREE_DIMENSION, projection::projected_trees(rp_trees)),
        None => (data, dim, rp_trees),
    };

    if params.verbose {
        match projected {
            Some(_) => println!("Building RP forest with {n_trees} trees on a {tree_dim}-feature projection..."),
            None => println!("Building RP forest with {n_trees} trees..."),
        }
    }

    // A progressive build's forest splits its codes, as pynndescent's
    // does (tree_codes="auto": only alongside a progressive build). Only
    // leaves are kept, so their splits need no data-space form.
    #[cfg(feature = "hybrid-forest")]
    let code_forest = match breadth_first_batch_width.filter(|_| params.code_trees && rp_trees > 0) {
        Some(batch_width) => {
            let forest_codes = codes.as_ref().map(|codes| codes.codes());
            forest_codes.map(|forest_codes| {
                let space = CodeSpace { data, dim, angular: params.angular, codes: forest_codes };
                build_space_forest(
                    &space,
                    n_points,
                    rp_trees,
                    params.leaf_size,
                    rng,
                    params.max_depth,
                    batch_width,
                    local_points_for_row_bytes(forest_codes.stride()),
                )
            })
        }
        None => None,
    };
    #[cfg(not(feature = "hybrid-forest"))]
    let code_forest: Option<Vec<Vec<i32>>> = None;

    let leaf_array = if rp_trees == 0 {
        vec![]
    } else if let Some(leaves) = code_forest {
        leaves
    } else if let Some(batch_width) = breadth_first_batch_width {
        #[cfg(feature = "hybrid-forest")]
        let leaves = build_hybrid_leaf_forest(
            tree_data,
            n_points,
            tree_dim,
            n_trees,
            params.leaf_size,
            rng,
            params.angular,
            params.max_depth,
            batch_width,
            local_points_for(tree_dim),
        );
        #[cfg(not(feature = "hybrid-forest"))]
        let leaves = build_breadth_first_leaf_forest(
            tree_data,
            n_points,
            tree_dim,
            n_trees,
            params.leaf_size,
            rng,
            params.angular,
            params.max_depth,
            batch_width,
        );
        leaves
    } else {
        build_rp_leaf_forest(
            tree_data,
            n_points,
            tree_dim,
            n_trees,
            params.leaf_size,
            rng,
            params.angular,
            params.max_depth,
        )
    };

    #[cfg(feature = "bench-internals")]
    let leaf_array = {
        let mut leaves = leaf_array;
        if rp_trees < params.n_trees {
            let mut partition_rng = rng.clone();
            partition_rng.jump();
            for _ in rp_trees..params.n_trees {
                leaves.extend(emeans::partition(data, dim, params, partition_rng.fork()));
            }
        }
        leaves
    };

    drop(projected);
    let t_forest = t_forest_start.elapsed();

    let mut candidate_seconds = Vec::with_capacity(params.n_iters);
    let mut candidate_phases = Vec::with_capacity(params.n_iters);
    let mut update_seconds = Vec::with_capacity(params.n_iters);
    let mut update_generation_seconds = Vec::with_capacity(params.n_iters);
    let mut update_application_seconds = Vec::with_capacity(params.n_iters);
    let mut updates = Vec::with_capacity(params.n_iters);
    let mut join_pairs = Vec::with_capacity(params.n_iters);
    let mut emitted_updates = Vec::with_capacity(params.n_iters);
    let mut apply_imbalance = Vec::with_capacity(params.n_iters);
    #[allow(unused_mut)]
    let mut distinct_join_pairs: Vec<usize> = Vec::new();
    #[cfg(feature = "bench-internals")]
    let mut partners = None;
    #[cfg(feature = "bench-internals")]
    let mut budget = allocation::Budget::from_env();
    #[cfg(feature = "bench-internals")]
    let replay = budget.rounds();
    #[cfg(not(feature = "bench-internals"))]
    let replay: Option<usize> = None;
    #[cfg(feature = "bench-internals")]
    if let Some(rounds) = replay {
        assert!(rounds <= params.n_iters && experiment.code_iters <= rounds
            && experiment.intermediate_rounds(0, rounds) == 0 && codes.is_some(),
            "replay requires a valid two-stage precision schedule");
    }
    let mut actual_iters = 0;
    #[cfg(feature = "bench-internals")]
    let refinement = refinement::Policy::from_env();
    #[cfg(feature = "bench-internals")]
    let mut first_exact = None;
    let adaptive_handoff = params.adaptive_handoff
        && !params.single_pass_candidates
        && params.initial_single_pass_rounds == 0
        && codes.is_some()
        && dim < progressive::MIN_DIMENSION
        && params.n_iters > 2;
    let initial_rounds = if adaptive_handoff { 2 } else { params.initial_single_pass_rounds };
    let mut handoff_early_sq8 = false;
    let mut handoff_probe_seconds = 0.0;
    let mut handoff_promoted_fraction = None;
    let mut handoff_stopped = false;
    let slots = n_points * params.n_neighbors;
    #[cfg(feature = "candidate-workspace")]
    let mut candidate_workspace = candidates::CandidateWorkspace::default();
    let threshold = (params.delta * params.n_neighbors as f32 * n_points as f32) as usize;

    // Only the very first iteration is guaranteed to have no old edges.
    // Rescoring preserves flags, even when the workspace is reset.
    #[cfg(feature = "candidate-workspace")]
    let skip_empty_old = !cfg!(feature = "bench-internals")
        || !std::env::var("RINND_SKIP_EMPTY_OLD").is_ok_and(|v| v == "0");

    // One NN-descent iteration on `$graph` with the distances of `$source`;
    // evaluates to the number of graph changes.
    macro_rules! iterate {
        ($graph:expr, $source:expr, $label:expr) => {{
            actual_iters += 1;
            // Build candidate sets (separating new from old); this also marks
            // sampled neighbors (all existing edges in single-pass mode) as old.
            let t_cand_start = Instant::now();
            let settings = (
                effective_max_candidates,
                params.candidate_cap_multiplier,
                params.single_pass_candidates || actual_iters <= initial_rounds,
            );
            #[cfg(feature = "bench-internals")]
            let settings = experiment.round(actual_iters, settings, rng);
            let (round_width, round_cap, round_single_pass) = settings;
            #[cfg(not(feature = "candidate-workspace"))]
            let mut candidate_workspace = candidates::CandidateWorkspace::default();
            if params.degree_weighting {
                candidate_workspace.sampling.begin($graph, actual_iters);
            }
            #[cfg(all(feature = "bench-internals", feature = "candidate-workspace"))]
            {
                candidate_workspace.incoming.prepare(n_points, actual_iters, &mut candidate_workspace.sampling.packed);
                candidate_workspace.sampler.begin($graph, actual_iters, round_width, round_single_pass);
            }
            #[cfg(feature = "candidate-workspace")]
            let (candidates, phases) = CandidateSets::build_from_graph_reusing(
                $graph, round_width, rng, &mut candidate_workspace,
                round_cap, round_single_pass,
                skip_empty_old && actual_iters == 1,
            );
            #[cfg(not(feature = "candidate-workspace"))]
            let (candidates, phases) =
                CandidateSets::build_from_graph_profiled(
                    &mut candidate_workspace, $graph, round_width, rng, round_cap, round_single_pass,
                );
            #[cfg(feature = "bench-internals")]
            let candidates = exposure::filter(
                $graph, candidates, actual_iters,
                #[cfg(feature = "candidate-workspace")]
                &candidate_workspace.incoming,
                #[cfg(not(feature = "candidate-workspace"))]
                &exposure::Incoming::default(),
            );
            #[cfg(feature = "bench-internals")]
            let candidates = {
                let mut lists = candidates;
                if first_exact == Some(actual_iters) {
                    refinement.trim(&mut lists);
                }
                #[cfg(feature = "candidate-workspace")]
                let degrees = candidate_workspace.sampler.degrees();
                #[cfg(not(feature = "candidate-workspace"))]
                let degrees = &[];
                budget.apply(&mut lists, actual_iters, degrees);
                lists
            };
            #[cfg(feature = "bench-internals")]
            {
                if actual_iters == 1 {
                    partners = priority::audit_first_join($graph, &candidates);
                }
                if let Some(trace) = &mut partners {
                    trace.observe(&candidates);
                }
            }
            candidate_seconds.push(t_cand_start.elapsed().as_secs_f64());
            candidate_phases.push(phases);

            #[cfg(feature = "bench-internals")]
            if std::env::var("RINND_DISTINCT_PAIRS").is_ok_and(|v| v == "1") {
                distinct_join_pairs.push(candidates.distinct_join_pairs());
            }

            let t_upd_start = Instant::now();
            let (n_changes, generation_seconds, application_seconds, load) =
                update_iteration_counted($graph, &candidates, $source, params.one_sided_updates);
            join_pairs.push(load.pairs);
            emitted_updates.push(load.emitted);
            apply_imbalance.push(load.imbalance());
            update_seconds.push(t_upd_start.elapsed().as_secs_f64());
            update_generation_seconds.push(generation_seconds);
            update_application_seconds.push(application_seconds);
            updates.push(n_changes);
            #[cfg(feature = "candidate-workspace")]
            candidate_workspace.recycle(candidates);

            if params.verbose {
                println!("Iteration {}{}: {} updates", actual_iters, $label, n_changes);
            }
            n_changes
        }};
    }

    let exact = FloatPairs { data, dim, distance };
    let progressive_bits = codes.as_ref().map_or(0, |pairs| pairs.codes().bits);
    let progressive_bytes = codes.as_ref().map_or(0, progressive::CodePairs::storage_bytes);
    let join_tile_rows = codes.as_ref().map_or(0, |pairs| pairs.tile_rows);
    let join_tile_kernel = codes.as_ref().filter(|pairs| pairs.tile_rows != 0)
        .map(|pairs| pairs.codes().detected_kernel().tile_name());
    let mut approximate_width = 0;
    let mut approximate_iterations = 0;
    let mut rescore_seconds = 0.0;
    let mut rescore_refresh = 0;
    #[cfg(feature = "bench-internals")]
    let mut intermediate_iterations = 0;
    #[cfg(feature = "bench-internals")]
    let mut intermediate_width = 0;
    #[cfg(feature = "bench-internals")]
    let mut intermediate_code_seconds = 0.0;
    #[cfg(feature = "bench-internals")]
    let mut intermediate_rescore_seconds = 0.0;
    #[cfg(feature = "bench-internals")]
    let mut intermediate_bytes = 0;
    let t_init;
    let mut neighbor_graph = if let Some(codes) = codes {
        // Leaf join and early iterations on codes, with wider heaps.
        let width = progressive::approximate_width(params.n_neighbors, n_points, sq4);
        #[cfg(feature = "bench-internals")]
        let width = experiment.heap_width(width, params.n_neighbors, n_points);
        approximate_width = width;
        if params.verbose {
            println!(
                "Progressive build: {:.1} MB of {progressive_bits}-bit codes in {:.2}s; heaps {} wide",
                progressive_bytes as f64 / 1e6,
                code_seconds,
                width,
            );
            println!("Initializing graph from {} leaves (sq{progressive_bits})...", leaf_array.len());
        }
        let mut approximate = NeighborHeap::new(n_points, width);
        let t_init_start = Instant::now();
        initialize_from_leaves_source(
            &mut approximate, &leaf_array, params.leaf_size, &codes, params.one_sided_updates,
        );
        // pynndescent fills the approximate heaps with exact distances too.
        fill_random(&mut approximate, &exact, rng);
        // Rescoring only needs the first visit to each vertex. Keep that
        // permutation instead of all trees throughout the code iterations.
        let rescore_order = progressive::leaf_order(&leaf_array, n_points);
        drop(leaf_array);
        t_init = t_init_start.elapsed();
        // Updates on the codes do not measure exact convergence: converging
        // on them only switches to exact distances.
        // On short rows exact joins are cheap enough to switch while there
        // are still many new edges. Both SQ4 and single-pass sampling can
        // otherwise leave too few opportunities for exact refinement.
        let switch_early = dim < progressive::MIN_DIMENSION
            && (sq4 || params.single_pass_candidates);
        let limit = if switch_early {
            params.n_iters.min(2)
        } else {
            params.n_iters
        };
        #[cfg(feature = "bench-internals")]
        let limit = limit.min(experiment.code_iters);
        let label = if sq4 { " (sq4)" } else { " (sq8)" };
        while actual_iters < limit {
            approximate_iterations += 1;
            if iterate!(&mut approximate, &codes, label) <= threshold && replay.is_none() {
                break;
            }
            if adaptive_handoff && !sq4 && approximate_iterations == 2 {
                let started = Instant::now();
                handoff_promoted_fraction =
                    handoff::promotions(&approximate, &exact, params.n_neighbors);
                handoff_early_sq8 = handoff::switch_sq8(&updates, slots, handoff_promoted_fraction);
                handoff_probe_seconds = started.elapsed().as_secs_f64();
                if handoff_early_sq8 && replay.is_none() {
                    break;
                }
            }
        }
        #[cfg(not(feature = "bench-internals"))]
        drop(codes);
        #[cfg(feature = "bench-internals")]
        {
            let rounds = experiment.intermediate_rounds(actual_iters, params.n_iters);
            if sq4 && rounds > 0 {
                let started = Instant::now();
                let middle = codes.into_sq8(data, dim);
                intermediate_code_seconds = started.elapsed().as_secs_f64();
                intermediate_bytes = middle.storage_bytes();
                let started = Instant::now();
                let k = params.n_neighbors;
                intermediate_width = experiment.intermediate_width(
                    progressive::approximate_width(k, n_points, false), k, width,
                );
                progressive::rescore_in_place(
                    &mut approximate, &middle, intermediate_width, experiment.sq8_refresh,
                );
                intermediate_rescore_seconds = started.elapsed().as_secs_f64();
                // Sampling width is unchanged. Recycle the candidate arrays
                // as for any other iteration, retaining the new/old flags.
                for _ in 0..rounds {
                    approximate_iterations += 1;
                    intermediate_iterations += 1;
                    if iterate!(&mut approximate, &middle, " (sq8)") <= threshold {
                        break;
                    }
                }
            } else {
                drop(codes);
            }
        }
        // The exact phase starts with a fresh workspace. Free the old one
        // before allocating the exact heap alongside the approximate heap.
        #[cfg(feature = "candidate-workspace")]
        {
            candidate_workspace = candidates::CandidateWorkspace::default();
        }
        if switch_early && !sq4 {
            // With single-pass sampling the early SQ8 handoff leaves many
            // new edges. Refine them against a half-width sample on floats.
            // SQ4 needs the full sample to recover from coarser scores.
            let full_width = cfg!(feature = "bench-internals")
                && std::env::var("RINND_FULL_SQ8_REFINEMENT").is_ok_and(|v| v == "1");
            if !full_width {
                effective_max_candidates = effective_max_candidates.div_ceil(2);
            }
        }
        let started = Instant::now();
        // Single-pass sampling retires all old edges. If adaptive SQ8
        // switches during that window with fewer insertions than rows,
        // many heaps have no new edges to start the first float join.
        // Reuse the short SQ4 refresh in that case.
        let refresh_sq4 = sq4 && switch_early && (params.single_pass_candidates || initial_rounds > 0);
        let sparse_sq8 = adaptive_handoff && !sq4 && actual_iters <= initial_rounds
            && updates.last().is_some_and(|&count| count < n_points);
        let refresh_count = if (refresh_sq4 || sparse_sq8) && actual_iters < params.n_iters {
            3.min(params.n_neighbors)
        } else {
            0
        };
        #[cfg(feature = "bench-internals")]
        let refresh_count = experiment.refresh.unwrap_or(refresh_count);
        rescore_refresh = refresh_count;
        #[cfg(feature = "bench-internals")]
        let refresh_count = if refinement.redistribute(rescore_refresh) { 0 } else { refresh_count };
        let graph = progressive::rescore(
            &approximate,
            &exact,
            params.n_neighbors,
            &rescore_order,
            refresh_count,
        );
        #[cfg(feature = "bench-internals")]
        let graph = {
            let mut graph = graph;
            refinement.refresh(&mut graph, rescore_refresh);
            first_exact = Some(actual_iters + 1);
            refinement::audit(&approximate, &graph);
            graph
        };
        rescore_seconds = started.elapsed().as_secs_f64();
        if params.verbose {
            println!("Re-scored with exact distances in {:.2}s", rescore_seconds);
        }
        graph
    } else {
        let mut graph = NeighborHeap::new(n_points, params.n_neighbors);
        let t_init_start = Instant::now();
        if params.verbose {
            println!("Initializing graph from {} leaves...", leaf_array.len());
        }
        initialize_from_leaves(
            &mut graph, &leaf_array, data, dim, distance, params.leaf_size, params.one_sided_updates,
        );
        fill_random(&mut graph, &exact, rng);
        drop(leaf_array);
        t_init = t_init_start.elapsed();
        graph
    };

    if params.verbose {
        println!(
            "Running NN-descent for up to {} iterations...",
            params.n_iters - actual_iters
        );
    }

    #[cfg(feature = "bench-internals")]
    if let Some(trace) = &mut partners {
        trace.start_exact();
    }
    while actual_iters < replay.unwrap_or(params.n_iters) {
        if iterate!(&mut neighbor_graph, &exact, "") <= threshold && replay.is_none() {
            if params.verbose {
                println!("Converged after {} iterations", actual_iters);
            }
            break;
        }
        if adaptive_handoff && replay.is_none()
            && actual_iters < params.n_iters
            && handoff::finish(&updates, approximate_iterations, slots, sq4, handoff_early_sq8)
        {
            handoff_stopped = true;
            break;
        }
    }

    #[cfg(feature = "bench-internals")]
    if let Some(trace) = partners {
        trace.report();
    }
    #[cfg(feature = "candidate-workspace")]
    {
        let started = Instant::now();
        drop(candidate_workspace);
        let elapsed = started.elapsed().as_secs_f64();
        if let (Some(total), Some(phases)) = (candidate_seconds.last_mut(), candidate_phases.last_mut()) {
            *total += elapsed;
            phases.release_seconds += elapsed;
        }
    }

    if params.verbose {
        let t_candidates_total: f64 = candidate_seconds.iter().sum();
        let t_updates_total: f64 = update_seconds.iter().sum();
        println!("\n=== Timing Breakdown ===");
        println!(
            "Forest building:    {:>8.3}ms",
            t_forest.as_secs_f64() * 1000.0
        );
        println!(
            "Leaf initialization:{:>8.3}ms",
            t_init.as_secs_f64() * 1000.0
        );
        println!(
            "Candidate building: {:>8.3}ms ({} iters)",
            t_candidates_total * 1000.0,
            actual_iters
        );
        println!(
            "Update iterations:  {:>8.3}ms ({} iters)",
            t_updates_total * 1000.0,
            actual_iters
        );
        let total =
            t_forest.as_secs_f64() + t_init.as_secs_f64() + t_candidates_total + t_updates_total;
        println!("Total measured:     {:>8.3}ms", total * 1000.0);
    }

    #[cfg(feature = "bench-internals")]
    let (progressive_bytes, code_seconds, rescore_seconds) = (
        progressive_bytes.max(intermediate_bytes),
        code_seconds + intermediate_code_seconds,
        rescore_seconds + intermediate_rescore_seconds,
    );
    let stats = NNDescentStats {
        forest_seconds: t_forest.as_secs_f64(),
        leaf_initialization_seconds: t_init.as_secs_f64(),
        candidate_seconds,
        candidate_phases,
        update_seconds,
        update_generation_seconds,
        update_application_seconds,
        updates,
        join_pairs,
        emitted_updates,
        apply_imbalance,
        distinct_join_pairs,
        progressive_bits,
        join_tile_rows,
        join_tile_kernel,
        progressive_bytes,
        approximate_width,
        code_seconds,
        approximate_iterations,
        rescore_seconds,
        #[cfg(feature = "bench-internals")]
        intermediate_iterations,
        #[cfg(feature = "bench-internals")]
        intermediate_width,
        #[cfg(feature = "bench-internals")]
        intermediate_code_seconds,
        #[cfg(feature = "bench-internals")]
        intermediate_rescore_seconds,
        rescore_refresh,
        degree_weighting: params.degree_weighting,
        initial_single_pass_rounds: initial_rounds,
        adaptive_handoff,
        handoff_probe_seconds,
        handoff_promoted_fraction,
        handoff_early_sq8,
        handoff_stopped,
    };

    (neighbor_graph, stats)
}

/// NN-descent from the leaves of an already built forest, with the
/// distances of `source`: for data the dense forest builders cannot split
/// (sparse rows). Runs the same leaf join, candidate building and update
/// iterations as the exact phase of [`nn_descent`], with the same sampling
/// options; there is no progressive phase, so the options that only steer
/// one (`adaptive_handoff`) have no effect. `forest_seconds` is recorded in
/// the stats.
pub(crate) fn nn_descent_from_leaves<S: PairSource>(
    leaves: &[Vec<i32>],
    n_points: usize,
    source: &S,
    params: &NNDescentParams,
    rng: &mut FastRng,
    forest_seconds: f64,
) -> (NeighborHeap, NNDescentStats) {
    use std::time::Instant;

    let effective_max_candidates = params.max_candidates;
    let threshold = (params.delta * params.n_neighbors as f32 * n_points as f32) as usize;
    let mut stats = NNDescentStats { forest_seconds, ..Default::default() };

    let mut graph = NeighborHeap::new(n_points, params.n_neighbors);
    let started = Instant::now();
    if params.verbose {
        println!("Initializing graph from {} leaves...", leaves.len());
    }
    initialize_from_leaves_source(&mut graph, leaves, params.leaf_size, source, params.one_sided_updates);
    fill_random(&mut graph, source, rng);
    stats.leaf_initialization_seconds = started.elapsed().as_secs_f64();

    let mut candidate_workspace = candidates::CandidateWorkspace::default();
    for iteration in 1..=params.n_iters {
        let started = Instant::now();
        let single_pass = params.single_pass_candidates || iteration <= params.initial_single_pass_rounds;
        if params.degree_weighting {
            candidate_workspace.sampling.begin(&graph, iteration);
        }
        // As in nn_descent: only the first iteration follows the leaf join
        // directly, so only it is known to have no old edges.
        #[cfg(feature = "candidate-workspace")]
        let (candidates, phases) = CandidateSets::build_from_graph_reusing(
            &mut graph, effective_max_candidates, rng, &mut candidate_workspace,
            params.candidate_cap_multiplier, single_pass, iteration == 1,
        );
        #[cfg(not(feature = "candidate-workspace"))]
        let (candidates, phases) = CandidateSets::build_from_graph_profiled(
            &mut candidate_workspace, &mut graph, effective_max_candidates, rng,
            params.candidate_cap_multiplier, single_pass,
        );
        stats.candidate_seconds.push(started.elapsed().as_secs_f64());
        stats.candidate_phases.push(phases);

        let started = Instant::now();
        let (changes, generation_seconds, application_seconds, load) =
            update_iteration_counted(&mut graph, &candidates, source, params.one_sided_updates);
        stats.join_pairs.push(load.pairs);
        stats.emitted_updates.push(load.emitted);
        stats.apply_imbalance.push(load.imbalance());
        stats.update_seconds.push(started.elapsed().as_secs_f64());
        stats.update_generation_seconds.push(generation_seconds);
        stats.update_application_seconds.push(application_seconds);
        stats.updates.push(changes);
        #[cfg(feature = "candidate-workspace")]
        candidate_workspace.recycle(candidates);

        if params.verbose {
            println!("Iteration {iteration}: {changes} updates");
        }
        if changes <= threshold {
            if params.verbose {
                println!("Converged after {iteration} iterations");
            }
            break;
        }
    }
    (graph, stats)
}

/// pynndescent's `init_random`: each heap the leaf join left short gets as
/// many random points (flagged new, never the point itself) as it lacks,
/// drawn in point order. A drawn point already in the heap is not redrawn, so
/// a heap can stay short, as in pynndescent.
fn fill_random<S: PairSource>(graph: &mut NeighborHeap, source: &S, rng: &mut FastRng) {
    let n_points = graph.n_points;
    if n_points < 2 || graph.k == 0 {
        return;
    }
    for point in 0..n_points {
        let (indices, _, _) = graph.get_row(point);
        if indices[0] >= 0 {
            continue;
        }
        let missing = indices.iter().filter(|&&neighbor| neighbor < 0).count();
        for _ in 0..missing {
            let mut other = rng.next_index(n_points);
            while other == point {
                other = rng.next_index(n_points);
            }
            let mut distance = 0.0;
            source.distances(point as i32, &[other as i32], false, |_, _, d| distance = d);
            graph.checked_flagged_push(point, other as i32, distance, true);
        }
    }
}

fn leaf_update_capacity(block_size: usize, max_leaf_size: usize, n_threads: usize) -> usize {
    block_size
        .saturating_mul(max_leaf_size)
        .saturating_mul(max_leaf_size)
        .checked_div(n_threads.saturating_mul(2))
        .unwrap_or(0)
        .clamp(1024, 1 << 20)
}

/// Initialize the neighbor graph from RP tree leaves (parallel version).
///
/// This uses a block-based approach similar to PyNNDescent for efficient
/// parallel updates without locks.
fn initialize_from_leaves<D: Distance<f32> + Sync>(
    graph: &mut NeighborHeap,
    leaves: &[Vec<i32>],
    data: &[f32],
    dim: usize,
    distance: &D,
    leaf_size: usize,
    one_sided: bool,
) {
    let leaves = leaf_chunks(leaves, leaf_size);
    let n_points = graph.n_points;
    let n_leaves = leaves.len();

    // Process in blocks - generate updates in parallel, apply in parallel by vertex block
    let n_threads = rayon::current_num_threads();
    let block_size = (n_threads * 64).max(128);

    // Pre-allocate update storage per thread
    // Estimate max updates: block_size * leaf_size^2 / 2 per thread
    let max_leaf_size = leaves.iter().map(|l| l.len()).max().unwrap_or(0);
    let updates_per_thread = leaf_update_capacity(block_size, max_leaf_size, n_threads);

    let ownership = Ownership::from_env(n_points, n_threads);
    let mut updates: Vec<LeafBuckets> = (0..n_threads)
        .map(|_| LeafBuckets::new(&ownership, updates_per_thread))
        .collect();

    // Process leaves in blocks
    for block_start in (0..n_leaves).step_by(block_size) {
        let block_end = (block_start + block_size).min(n_leaves);
        let leaf_block = &leaves[block_start..block_end];

        // Generate updates in parallel (each thread handles a slice of leaves)
        updates
            .par_iter_mut()
            .enumerate()
            .for_each(|(t, thread_updates)| {
                thread_updates.clear();
                let leaves_per_thread = (leaf_block.len() + n_threads - 1) / n_threads;
                let start_leaf = t * leaves_per_thread;
                let end_leaf = (start_leaf + leaves_per_thread).min(leaf_block.len());
                #[cfg(feature = "tiled-leaves")]
                let (mut leaf_rows, mut leaf_distances): (Vec<&[f32]>, Vec<f32>) = (Vec::new(), Vec::new());
                #[cfg(feature = "tiled-leaves")]
                let mut use_tiles = true;

                for leaf_idx in start_leaf..end_leaf {
                    let leaf = leaf_block[leaf_idx];

                    if cfg!(feature = "batched-leaves") && D::USE_DISTANCE_FOUR && dim >= 32 {
                        let valid_len = leaf.iter().position(|&point| point < 0).unwrap_or(leaf.len());
                        #[cfg(feature = "tiled-leaves")]
                        if use_tiles && valid_len >= 2 {
                            leaf_rows.clear();
                            leaf_rows.extend(leaf[..valid_len].iter().map(|&point| {
                                &data[point as usize * dim..(point as usize + 1) * dim]
                            }));
                            leaf_distances.resize(valid_len * valid_len, 0.0);
                            if distance.distance_upper(&leaf_rows, &mut leaf_distances) {
                                // Same pair order and thresholds as the per-pair path below.
                                for position in 0..valid_len {
                                    let point = leaf[position];
                                    let point_threshold = graph.max_distance(point as usize);
                                    let row = &leaf_distances[position * valid_len..(position + 1) * valid_len];
                                    for other in position + 1..valid_len {
                                        let neighbor = leaf[other];
                                        let value = row[other];
                                        thread_updates.emit(
                                            point, neighbor, value, point_threshold,
                                            graph.max_distance(neighbor as usize), one_sided, &ownership,
                                        );
                                    }
                                }
                                continue;
                            }
                            use_tiles = false;
                        }
                        for position in 0..valid_len {
                            let point = leaf[position];
                            let point_threshold = graph.max_distance(point as usize);
                            candidate_distances(
                                point, &leaf[position + 1..valid_len], false, data, dim, distance,
                                |_, neighbor, value| {
                                    thread_updates.emit(
                                        point, neighbor, value, point_threshold,
                                        graph.max_distance(neighbor as usize), one_sided, &ownership,
                                    );
                                },
                            );
                        }
                        continue;
                    }

                    for i in 0..leaf.len() {
                        let p = leaf[i];
                        if p < 0 {
                            break;
                        }
                        let p_usize = p as usize;
                        let point_p = &data[p_usize * dim..(p_usize + 1) * dim];

                        for j in (i + 1)..leaf.len() {
                            let q = leaf[j];
                            if q < 0 {
                                break;
                            }
                            let q_usize = q as usize;
                            let point_q = &data[q_usize * dim..(q_usize + 1) * dim];

                            let d = distance.distance(point_p, point_q);

                            thread_updates.emit(
                                p, q, d, graph.max_distance(p_usize), graph.max_distance(q_usize),
                                one_sided, &ownership,
                            );
                        }
                    }
                }
            });

        apply_leaf_updates(graph, &updates, ownership);
    }
}

/// The valid points of each leaf, in chunks of at most `leaf_size`.
fn leaf_chunks(leaves: &[Vec<i32>], leaf_size: usize) -> Vec<&[i32]> {
    leaves
        .iter()
        .flat_map(|leaf| {
            let valid_len = leaf.iter().position(|&point| point < 0).unwrap_or(leaf.len());
            leaf[..valid_len].chunks(leaf_size.max(1))
        })
        .collect()
}

/// One producer thread's leaf-join updates, bucketed by the owner of their
/// destination vertices, so each owner reads only its own updates.
///
/// The first endpoint is always local. A negative second endpoint encodes
/// a single push, as in [`Ownership::route`].
struct LeafBuckets {
    buckets: Vec<Vec<(i32, i32, f32)>>,
}

impl LeafBuckets {
    fn new(ownership: &Ownership, updates_per_thread: usize) -> Self {
        let per_owner = updates_per_thread / ownership.n_owners + 64;
        Self { buckets: (0..ownership.n_owners).map(|_| Vec::with_capacity(per_owner)).collect() }
    }

    fn clear(&mut self) {
        self.buckets.iter_mut().for_each(Vec::clear);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn emit(&mut self, p: i32, q: i32, d: f32, threshold_p: f32, threshold_q: f32, one_sided: bool, ownership: &Ownership) {
        let (to_p, to_q) = if one_sided {
            (d < threshold_p, d < threshold_q)
        } else {
            let any = d < threshold_p.max(threshold_q);
            (any, any)
        };
        ownership.route(p, q, to_p, to_q, |owner, target, other| {
            self.buckets[owner].push((target, other, d));
        });
    }
}

/// Apply leaf-join updates in parallel by vertex owner. Each vertex receives
/// its updates in producer order, as from an unbucketed scan of all updates.
fn apply_leaf_updates(graph: &mut NeighborHeap, updates: &[LeafBuckets], ownership: Ownership) {
    let rows = RawRows::new(graph);
    (0..ownership.n_owners).into_par_iter().for_each(|owner| {
        for producer in updates {
            for &(p, q, d) in &producer.buckets[owner] {
                // SAFETY: route only sends local destinations to this owner.
                unsafe { rows.push_owned(p, q, d) };
            }
        }
    });
}

/// Initialize the neighbor graph from RP tree leaves with the distances of
/// `source` (all pairs of each leaf, as [`initialize_from_leaves`] does).
fn initialize_from_leaves_source<S: PairSource>(
    graph: &mut NeighborHeap,
    leaves: &[Vec<i32>],
    leaf_size: usize,
    source: &S,
    one_sided: bool,
) {
    let leaves = leaf_chunks(leaves, leaf_size);
    if graph.k == 0 || graph.n_points == 0 {
        return;
    }
    let (tile, direct) = (cfg!(feature = "tiled-leaves"), true);
    #[cfg(feature = "bench-internals")]
    let (tile, direct) = match std::env::var("RINND_CODE_LEAVES").as_deref() {
        Ok("tile") => (true, false),
        Ok("direct") => (false, true),
        Ok("both") => (true, true),
        Ok("off") => (false, false),
        Err(_) => (tile, direct),
        Ok(name) => panic!("unknown leaf policy {name}"),
    };
    if direct && source.direct_leaves(graph, &leaves, tile) {
        return;
    }
    let n_points = graph.n_points;
    let n_threads = rayon::current_num_threads();
    let block_size = (n_threads * 64).max(128);
    let max_leaf_size = leaves.iter().map(|leaf| leaf.len()).max().unwrap_or(0);
    let updates_per_thread = leaf_update_capacity(block_size, max_leaf_size, n_threads);
    let ownership = Ownership::from_env(n_points, n_threads);
    let mut updates: Vec<LeafBuckets> = (0..n_threads)
        .map(|_| LeafBuckets::new(&ownership, updates_per_thread))
        .collect();
    for leaf_block in leaves.chunks(block_size) {
        let graph_ref = &*graph;
        let leaves_per_thread = leaf_block.len().div_ceil(n_threads);
        updates
            .par_iter_mut()
            .enumerate()
            .for_each(|(t, thread_updates)| {
                thread_updates.clear();
                let start = (t * leaves_per_thread).min(leaf_block.len());
                let end = (start + leaves_per_thread).min(leaf_block.len());
                let mine = &leaf_block[start..end];
                if let Some(first) = mine.first() {
                    source.prefetch_points(first);
                }
                for (position, leaf) in mine.iter().enumerate() {
                    if let Some(next) = mine.get(position + 1) {
                        source.prefetch_points(next);
                    }
                    source.leaf_pairs(leaf, tile, |point, neighbor, value| {
                        thread_updates.emit(
                            point, neighbor, value, graph_ref.max_distance(point as usize),
                            graph_ref.max_distance(neighbor as usize), one_sided, &ownership,
                        );
                    });
                }
            });
        apply_leaf_updates(graph, &updates, ownership);
    }
}

/// Which thread applies graph updates to each vertex.
///
/// Updates are applied by the thread owning their destination vertex, so no
/// locks are needed. Contiguous blocks of n / threads vertices are the
/// default. On data whose order groups similar points (sorted by class,
/// source or time) neighbours have nearby ids, so a round of updates from
/// consecutive rows lands almost entirely in one block and one thread applies
/// it alone. Striped ownership deals out stripes of 64 consecutive vertices to
/// threads by a multiplicative hash instead (as lmcinnes/pynndescent#309).
/// Each vertex still receives its updates in producer order, so the graph does
/// not depend on the scheme. Stripes are the default;
/// `RINND_STRIPED_OWNERS=0` selects contiguous blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ownership {
    n_owners: usize,
    block_size: usize,
    striped: bool,
}

impl Ownership {
    const STRIPE_SHIFT: u32 = 6;

    pub(crate) fn new(n_points: usize, n_owners: usize, striped: bool) -> Self {
        let n_owners = n_owners.max(1);
        Self { n_owners, block_size: n_points.div_ceil(n_owners).max(1), striped }
    }

    pub(crate) fn from_env(n_points: usize, n_owners: usize) -> Self {
        let striped = std::env::var("RINND_STRIPED_OWNERS").map_or(true, |value| value != "0");
        Self::new(n_points, n_owners, striped)
    }

    /// The thread that applies updates to vertex `v`.
    #[inline(always)]
    pub(crate) fn owner(&self, v: usize) -> usize {
        if self.striped {
            // multiply-shift range reduction of a 32-bit hash: no division
            let hash = ((v >> Self::STRIPE_SHIFT) as u64).wrapping_mul(2_654_435_761) & 0xFFFF_FFFF;
            ((hash * self.n_owners as u64) >> 32) as usize
        } else {
            v / self.block_size
        }
    }

    /// Write only to the owners of eligible endpoints. Each owner receives
    /// its own target first, so application needs no ownership test. If both
    /// heaps are local, share a record. Otherwise !other marks a single push.
    #[inline(always)]
    fn route(self, p: i32, q: i32, to_p: bool, to_q: bool, mut emit: impl FnMut(usize, i32, i32)) {
        match (to_p, to_q) {
            (true, true) => {
                let first = self.owner(p as usize);
                let second = self.owner(q as usize);
                if first == second {
                    emit(first, p, q);
                } else {
                    emit(first, p, !q);
                    emit(second, q, !p);
                }
            }
            (true, false) => emit(self.owner(p as usize), p, !q),
            (false, true) => emit(self.owner(q as usize), q, !p),
            (false, false) => {}
        }
    }

    #[inline(always)]
    pub(crate) fn owns(&self, owner: usize, v: usize) -> bool {
        if self.striped {
            self.owner(v) == owner
        } else {
            v >= owner * self.block_size && v < (owner + 1) * self.block_size
        }
    }
}

/// Raw view of a graph's rows for parallel writes to rows owned by one thread.
#[derive(Clone, Copy)]
struct RawRows {
    indices: *mut i32,
    distances: *mut f32,
    flags: *mut u8,
    degree: usize,
}

unsafe impl Send for RawRows {}
unsafe impl Sync for RawRows {}

impl RawRows {
    fn new(graph: &mut NeighborHeap) -> Self {
        Self {
            indices: graph.indices.as_mut_ptr(),
            distances: graph.distances.as_mut_ptr(),
            flags: graph.flags.as_mut_ptr(),
            degree: graph.k,
        }
    }

    /// SAFETY: the record must come from [`Ownership::route`] for the
    /// current owner, and each owner must have exclusive access to its rows.
    #[inline(always)]
    unsafe fn push_owned(self, target: i32, other: i32, distance: f32) -> usize {
        let neighbor = if other < 0 { !other } else { other };
        let mut changes = self.push(target as usize, neighbor, distance) as usize;
        if other >= 0 {
            changes += self.push(other as usize, target, distance) as usize;
        }
        changes
    }

    /// SAFETY: `row` must be in bounds and written by no other thread meanwhile.
    #[inline(always)]
    unsafe fn push(self, row: usize, neighbor: i32, distance: f32) -> bool {
        let start = row * self.degree;
        NeighborHeap::checked_flagged_push_row(
            std::slice::from_raw_parts_mut(self.indices.add(start), self.degree),
            std::slice::from_raw_parts_mut(self.distances.add(start), self.degree),
            std::slice::from_raw_parts_mut(self.flags.add(start), self.degree),
            neighbor,
            distance,
            true,
        )
    }
}

/// A potential update to the neighbor graph, stored as compact 12-byte struct.
#[derive(Clone, Copy)]
#[repr(C)]
struct PotentialUpdate {
    point: i32,
    neighbor: i32,
    distance: f32,
}

const UPDATE_BLOCK_SIZE: usize = 16384;

// On x86, whole-vector prefetch above this dimension slowed generation.
const GENERATION_PREFETCH_MAX_DIM: usize = 256;

/// Prefetch a hub's candidate vectors and their heap roots.
#[inline(always)]
fn prefetch_hub(candidates: &CandidateSets, hub: usize, data: &[f32], dim: usize, graph: &NeighborHeap) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let lines = (dim * 4).div_ceil(64);
        for &candidate in candidates.get_new(hub).iter().chain(candidates.get_old(hub)) {
            if candidate < 0 {
                continue;
            }
            let vector = data.as_ptr().add(candidate as usize * dim) as *const i8;
            for line in 0..lines {
                _mm_prefetch(vector.add(line * 64), _MM_HINT_T0);
            }
            _mm_prefetch(graph.distances.as_ptr().add(candidate as usize * graph.k) as *const i8, _MM_HINT_T0);
        }
    }
    #[cfg(target_arch = "aarch64")]
    for &candidate in candidates.get_new(hub).iter().chain(candidates.get_old(hub)) {
        if candidate < 0 {
            continue;
        }
        let start = candidate as usize * dim;
        let row = &data[start..start + dim];
        let root = &graph.distances[candidate as usize * graph.k];
        // Stage the next hub in L2. A hint per 128 bytes bounds the
        // prefetch work even when a row spans many cache lines.
        // SAFETY: PRFM is a read hint. Every address is inside the row
        // or points to the actual heap root.
        unsafe {
            for offset in (0..dim).step_by(32) {
                core::arch::asm!("prfm pldl2keep, [{addr}]",
                    addr = in(reg) row.as_ptr().add(offset), options(nostack, preserves_flags, readonly));
            }
            core::arch::asm!("prfm pldl2keep, [{addr}]",
                addr = in(reg) root, options(nostack, preserves_flags, readonly));
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (candidates, hub, data, dim, graph);
}

trait UpdateRecord: Copy + Send + Sync {
    /// Whether the record can carry one-sided updates (`neighbor` stored as `!neighbor`).
    const ONE_SIDED: bool;

    fn encode(
        update: PotentialUpdate,
        row_offset: usize,
        point_slot: usize,
        neighbor_slot: usize,
        neighbor_is_old: bool,
    ) -> Self;

    fn decode(self, candidates: &CandidateSets, block_start: usize) -> PotentialUpdate;
}

impl UpdateRecord for PotentialUpdate {
    const ONE_SIDED: bool = true;

    #[inline(always)]
    fn encode(update: Self, _: usize, _: usize, _: usize, _: bool) -> Self {
        update
    }

    #[inline(always)]
    fn decode(self, _: &CandidateSets, _: usize) -> Self {
        self
    }
}

#[inline(always)]
fn bucket_update<Record: UpdateRecord>(
    buckets: &mut [Vec<Record>],
    update: PotentialUpdate,
    row_offset: usize,
    point_slot: usize,
    neighbor_slot: usize,
    neighbor_is_old: bool,
    ownership: &Ownership,
) {
    let point_block = ownership.owner(update.point as usize);
    let record = Record::encode(
        update, row_offset, point_slot, neighbor_slot, neighbor_is_old,
    );
    buckets[point_block].push(record);
    let neighbor_block = ownership.owner(update.neighbor as usize);
    if point_block != neighbor_block {
        buckets[neighbor_block].push(record);
    }
}

#[cfg(any(feature = "packed-updates", feature = "bench-internals", test))]
#[derive(Clone, Copy)]
#[repr(transparent)]
struct CandidateRefUpdate(u64);

#[cfg(any(feature = "packed-updates", feature = "bench-internals", test))]
impl CandidateRefUpdate {
    const MAX_ROWS: usize = 1 << 14;
    const MAX_CANDIDATES: usize = 1 << 6;

    fn supports(block_size: usize, max_candidates: usize) -> bool {
        block_size <= Self::MAX_ROWS && max_candidates <= Self::MAX_CANDIDATES
    }

    #[inline(always)]
    fn pack(
        row_offset: usize,
        point_slot: usize,
        neighbor_slot: usize,
        neighbor_is_old: bool,
        distance: f32,
    ) -> Self {
        assert!(row_offset < Self::MAX_ROWS);
        assert!(point_slot < Self::MAX_CANDIDATES);
        assert!(neighbor_slot < Self::MAX_CANDIDATES);
        Self(
            u64::from(distance.to_bits())
                | ((row_offset as u64) << 32)
                | ((point_slot as u64) << 46)
                | ((neighbor_slot as u64) << 52)
                | (u64::from(neighbor_is_old) << 58),
        )
    }

    #[inline(always)]
    fn unpack(self, candidates: &CandidateSets, block_start: usize) -> PotentialUpdate {
        let row = block_start + ((self.0 >> 32) & 0x3fff) as usize;
        let point_slot = ((self.0 >> 46) & 0x3f) as usize;
        let neighbor_slot = ((self.0 >> 52) & 0x3f) as usize;
        let neighbors = if self.0 & (1 << 58) != 0 {
            candidates.get_old(row)
        } else {
            candidates.get_new(row)
        };
        PotentialUpdate {
            point: candidates.get_new(row)[point_slot],
            neighbor: neighbors[neighbor_slot],
            distance: f32::from_bits(self.0 as u32),
        }
    }
}

#[cfg(any(feature = "packed-updates", feature = "bench-internals", test))]
impl UpdateRecord for CandidateRefUpdate {
    const ONE_SIDED: bool = false;

    #[inline(always)]
    fn encode(
        update: PotentialUpdate,
        row_offset: usize,
        point_slot: usize,
        neighbor_slot: usize,
        neighbor_is_old: bool,
    ) -> Self {
        Self::pack(row_offset, point_slot, neighbor_slot, neighbor_is_old, update.distance)
    }

    #[inline(always)]
    fn decode(self, candidates: &CandidateSets, block_start: usize) -> PotentialUpdate {
        self.unpack(candidates, block_start)
    }
}

/// Distances between points for NN-descent's local joins: exact float
/// distances ([`FloatPairs`]) or approximate ones from codes (see
/// [`progressive`]).
pub(crate) trait PairSource: Sync {
    /// Call `apply(slot, neighbor, distance)` for each of `candidates`, skipping
    /// negative entries (and `point` itself with `skip_self`); `slot` is the
    /// candidate's position.
    fn distances(&self, point: i32, candidates: &[i32], skip_self: bool, apply: impl FnMut(usize, i32, f32));

    /// Score a prefix of the new rows. Report original query and neighbor
    /// slots in replay order, including whether the neighbor belongs to old
    /// and both immutable roots. A scorer can gather roots once per hub.
    #[inline(always)]
    fn tiled_prefix(
        &self, _new: &[i32], _old: &[i32], _root: impl Fn(i32) -> f32,
        _apply: impl FnMut(usize, usize, i32, bool, f32, f32, f32),
    ) -> usize {
        0
    }

    /// Hint that `hub`'s candidates are joined next.
    #[inline(always)]
    fn prefetch_hub(&self, _candidates: &CandidateSets, _hub: usize, _graph: &NeighborHeap) {}

    /// Hint that `points` are joined (all pairs) next.
    #[inline(always)]
    fn prefetch_points(&self, _points: &[i32]) {}

    /// Call `emit(leaf[i], leaf[j], distance)` for every pair `i < j` of a
    /// leaf, for each `i` in order; `tile` allows a tiled scorer that visits
    /// the same ordered pairs.
    #[inline(always)]
    fn leaf_pairs(&self, leaf: &[i32], _tile: bool, mut emit: impl FnMut(i32, i32, f32)) {
        for (i, &point) in leaf.iter().enumerate() {
            self.distances(point, &leaf[i + 1..], false, |_, neighbor, value| emit(point, neighbor, value));
        }
    }

    /// Join all `leaves` into `graph` at once if this source has a direct
    /// writer for them; false leaves the join to the generic blocked path.
    #[inline(always)]
    fn direct_leaves(&self, _graph: &mut NeighborHeap, _leaves: &[&[i32]], _tile: bool) -> bool {
        false
    }
}

/// Exact distances between rows of the data.
pub(crate) struct FloatPairs<'a, D> {
    pub data: &'a [f32],
    pub dim: usize,
    pub distance: &'a D,
}

impl<D: Distance<f32> + Sync> PairSource for FloatPairs<'_, D> {
    fn tiled_prefix(
        &self, new: &[i32], old: &[i32], root: impl Fn(i32) -> f32,
        mut apply: impl FnMut(usize, usize, i32, bool, f32, f32, f32),
    ) -> usize {
        let Some(score) = D::JOIN_STRIP else { return 0 };
        const WIDTH: usize = 60;
        if !(64..=512).contains(&self.dim) || new.len() < 4 || new.len() > WIDTH || old.len() > WIDTH {
            return 0;
        }
        // Compact holes once per hub, retaining the original slot numbers
        // required by packed updates. The new-new triangle always precedes
        // the new-old rectangle for a given query.
        let mut slots = [0u8; 2 * WIDTH];
        let mut rows: [&[f32]; 2 * WIDTH] = [&[]; 2 * WIDTH];
        let mut count = 0;
        let mut n_new = 0;
        for (is_old, ids) in [(false, new), (true, old)] {
            if is_old {
                n_new = count;
                if n_new < 2 {
                    return 0;
                }
            }
            for (slot, &id) in ids.iter().enumerate() {
                if id >= 0 {
                    let offset = id as usize * self.dim;
                    slots[count] = slot as u8;
                    rows[count] = &self.data[offset..offset + self.dim];
                    count += 1;
                }
            }
        }

        let mut scores = [[0.0; 4]; 2 * WIDTH];
        // Two or three residual rows still benefit from sharing the target
        // loads. Leave singletons for the ordinary one-query path.
        let end = n_new - usize::from(n_new % 4 == 1);
        for base in (0..end).step_by(4) {
            let queries = std::array::from_fn(|i| rows[(base + i).min(end - 1)]);
            score(queries, &rows[base + 1..count], &mut scores[base + 1..count]);
            // Replay in the same order as candidate_distances. Ignore
            // scores below the diagonal and self-pairs across new and old.
            for lane in 0..(end - base).min(4) {
                let j = base + lane;
                let query_slot = slots[j] as usize;
                for col in j + 1..count {
                    let slot = slots[col] as usize;
                    let is_old = col >= n_new;
                    let id = if is_old { old[slot] } else { new[slot] };
                    if !is_old || id != new[query_slot] {
                        apply(query_slot, slot, id, is_old, scores[col][lane], root(new[query_slot]), root(id));
                    }
                }
            }
        }
        // The caller scores any remaining new rows using the ordinary path.
        slots[end - 1] as usize + 1
    }

    #[inline(always)]
    fn distances(&self, point: i32, candidates: &[i32], skip_self: bool, apply: impl FnMut(usize, i32, f32)) {
        candidate_distances(point, candidates, skip_self, self.data, self.dim, self.distance, apply);
    }

    #[inline(always)]
    fn prefetch_hub(&self, candidates: &CandidateSets, hub: usize, graph: &NeighborHeap) {
        let supported = if cfg!(target_arch = "aarch64") {
            D::JOIN_STRIP.is_some() && (64..=512).contains(&self.dim)
        } else {
            self.dim <= GENERATION_PREFETCH_MAX_DIM
        };
        if cfg!(feature = "generation-prefetch") && supported {
            prefetch_hub(candidates, hub, self.data, self.dim, graph);
        }
    }
}

#[inline(always)]
fn candidate_distances<D: Distance<f32>>(
    point: i32,
    candidates: &[i32],
    skip_self: bool,
    data: &[f32],
    dim: usize,
    distance: &D,
    mut apply: impl FnMut(usize, i32, f32),
) {
    let query = &data[point as usize * dim..(point as usize + 1) * dim];
    let mut offset = 0;
    if D::USE_DISTANCE_FOUR && dim >= 32 {
        while offset + 4 <= candidates.len() {
            let group = &candidates[offset..offset + 4];
            if group.iter().all(|&neighbor| neighbor >= 0 && (!skip_self || neighbor != point)) {
                let vectors = std::array::from_fn(|position| {
                    let start = group[position] as usize * dim;
                    &data[start..start + dim]
                });
                let distances = distance.distance_four(query, vectors);
                for position in 0..4 {
                    apply(offset + position, group[position], distances[position]);
                }
                offset += 4;
            } else {
                let neighbor = candidates[offset];
                if neighbor >= 0 && (!skip_self || neighbor != point) {
                    let start = neighbor as usize * dim;
                    apply(offset, neighbor, distance.distance(query, &data[start..start + dim]));
                }
                offset += 1;
            }
        }
    }
    for (position, &neighbor) in candidates.iter().enumerate().skip(offset) {
        if neighbor >= 0 && (!skip_self || neighbor != point) {
            let start = neighbor as usize * dim;
            apply(position, neighbor, distance.distance(query, &data[start..start + dim]));
        }
    }
}

/// Run one iteration of NN-descent updates using block-based processing.
///
/// Matches PyNNDescent's `process_candidates` / `generate_graph_update_array`:
/// - Processes candidate rows in blocks of BLOCK_SIZE (16384)
/// - Within each block, rows are split across threads
/// - Each thread writes to pre-allocated update storage (no dynamic allocation)
/// - Updates applied via block-based vertex ownership
///
/// This avoids the per-point Vec allocation of the previous approach, which
/// created n_points separate allocations per iteration.
#[allow(dead_code)]
fn update_iteration<D: Distance<f32> + Sync>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    data: &[f32],
    dim: usize,
    distance: &D,
) -> (usize, f64, f64) {
    update_iteration_source(graph, candidates, &FloatPairs { data, dim, distance })
}

/// [`update_iteration`] with the distances of `source`.
pub(crate) fn update_iteration_source<S: PairSource>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    source: &S,
) -> (usize, f64, f64) {
    #[cfg(feature = "packed-updates")]
    if CandidateRefUpdate::supports(UPDATE_BLOCK_SIZE, candidates.max_candidates) {
        return update_iteration_observed_source::<S, CandidateRefUpdate>(graph, candidates, source, false, |_, _, _| {});
    }
    update_iteration_observed_source::<S, PotentialUpdate>(graph, candidates, source, false, |_, _, _| {})
}

#[derive(Default)]
struct UpdateLoad {
    pairs: usize,
    emitted: usize,
    max_sum: usize,
    mean_sum: f64,
}

impl UpdateLoad {
    fn imbalance(&self) -> f64 {
        if self.mean_sum > 0.0 { self.max_sum as f64 / self.mean_sum } else { 1.0 }
    }
}

/// [`update_iteration_source`] that also returns pair counts, the number of update records
/// written to destination buckets and the application load imbalance (summed
/// over rounds, the largest owner's records over the mean owner's: 1 is
/// perfectly balanced, the thread count fully serial), optionally sending updates only to the
/// endpoints whose heaps can take them (`one_sided`; ignored by the packed
/// record format).
fn update_iteration_counted<S: PairSource>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    source: &S,
    one_sided: bool,
) -> (usize, f64, f64, UpdateLoad) {
    fn count<Record>(load: &mut UpdateLoad) -> impl FnMut(&[Vec<Vec<Record>>], usize, usize) + '_ {
        move |buckets, _, pairs| {
            load.pairs += pairs;
            let n_owners = buckets.first().map_or(0, Vec::len);
            let per_owner = (0..n_owners).map(|owner| buckets.iter().map(|producer| producer[owner].len()).sum::<usize>());
            let (total, max) = per_owner.fold((0, 0), |(total, max), records| (total + records, max.max(records)));
            load.emitted += total;
            load.max_sum += max;
            load.mean_sum += total as f64 / n_owners.max(1) as f64;
        }
    }
    let mut load = UpdateLoad::default();
    #[cfg(feature = "packed-updates")]
    if CandidateRefUpdate::supports(UPDATE_BLOCK_SIZE, candidates.max_candidates) {
        let (changes, generation, application) = update_iteration_observed_source::<S, CandidateRefUpdate>(
            graph, candidates, source, one_sided, count(&mut load),
        );
        return (changes, generation, application, load);
    }
    let (changes, generation, application) = update_iteration_observed_source::<S, PotentialUpdate>(
        graph, candidates, source, one_sided, count(&mut load),
    );
    (changes, generation, application, load)
}

#[allow(dead_code)]
fn update_iteration_with<D: Distance<f32> + Sync, Record: UpdateRecord>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    data: &[f32],
    dim: usize,
    distance: &D,
) -> (usize, f64, f64) {
    update_iteration_observed::<D, Record>(graph, candidates, data, dim, distance, |_, _| {})
}

#[allow(dead_code)]
fn update_iteration_observed<D: Distance<f32> + Sync, Record: UpdateRecord>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    data: &[f32],
    dim: usize,
    distance: &D,
    mut observe: impl FnMut(&[Vec<Vec<Record>>], usize),
) -> (usize, f64, f64) {
    update_iteration_observed_source::<_, Record>(
        graph, candidates, &FloatPairs { data, dim, distance }, false,
        |buckets, start, _| observe(buckets, start),
    )
}

fn update_iteration_observed_source<S: PairSource, Record: UpdateRecord>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    source: &S,
    one_sided: bool,
    observe: impl FnMut(&[Vec<Vec<Record>>], usize, usize),
) -> (usize, f64, f64) {
    let ownership = Ownership::from_env(graph.n_points, rayon::current_num_threads());
    #[cfg(feature = "bench-internals")]
    if let Some(mut audit) = exposure::Audit::start(graph, candidates) {
        priority::audit(candidates);
        let mut observe = observe;
        let stats = update_iteration_owned::<S, Record>(
            graph, candidates, source, one_sided, ownership, |buckets, start, pairs| {
                observe(buckets, start, pairs);
                audit.observe(buckets, start, candidates, ownership);
            },
        );
        audit.finish();
        return stats;
    }
    update_iteration_owned::<S, Record>(graph, candidates, source, one_sided, ownership, observe)
}

fn update_iteration_owned<S: PairSource, Record: UpdateRecord>(
    graph: &mut NeighborHeap,
    candidates: &CandidateSets,
    source: &S,
    one_sided: bool,
    ownership: Ownership,
    mut observe: impl FnMut(&[Vec<Vec<Record>>], usize, usize),
) -> (usize, f64, f64) {
    use std::time::Instant;

    // CandidateRefUpdate reconstructs the original order from slot IDs.
    // Only the explicit format can encode a directed, owner-local record.
    let one_sided = one_sided && Record::ONE_SIDED;
    let mut generation_seconds = 0.0;
    let mut application_seconds = 0.0;
    let n_points = graph.n_points;
    let n_threads = rayon::current_num_threads().max(1);
    let max_candidates = candidates.max_candidates;

    if n_points == 0 || graph.k == 0 || max_candidates == 0 {
        return (0, 0.0, 0.0);
    }

    let rows_per_block = UPDATE_BLOCK_SIZE.min(n_points);
    let old_width = if candidates.old_indices.is_empty() { 0 } else { max_candidates };
    let max_updates_per_thread = ((max_candidates * old_width
        + max_candidates * (max_candidates - 1) / 2)
        * rows_per_block
        / n_threads)
        + 1024;

    // Per-thread, per-destination-owner update buckets
    // thread_buckets[gen_thread][dest_owner] = Vec<Record>
    let n_vertex_blocks = ownership.n_owners;

    #[cfg(feature = "candidate-workspace")]
    let mut thread_buckets: Vec<Vec<Vec<Record>>> = (0..n_threads)
        .into_par_iter()
        .map(|_| {
            (0..n_vertex_blocks)
                .map(|_| Vec::with_capacity(max_updates_per_thread / n_vertex_blocks + 64))
                .collect()
        })
        .collect();
    #[cfg(not(feature = "candidate-workspace"))]
    let mut thread_buckets: Vec<Vec<Vec<Record>>> = (0..n_threads)
        .map(|_| {
            (0..n_vertex_blocks)
                .map(|_| Vec::with_capacity(max_updates_per_thread / n_vertex_blocks + 64))
                .collect()
        })
        .collect();

    let mut total_changes = 0;

    let n_blocks = n_points.div_ceil(UPDATE_BLOCK_SIZE);

    for block_idx in 0..n_blocks {
        let block_start = block_idx * UPDATE_BLOCK_SIZE;
        let block_end = ((block_idx + 1) * UPDATE_BLOCK_SIZE).min(n_points);
        let block_len = block_end - block_start;
        let rows_per_thread = (block_len + n_threads - 1) / n_threads;

        // Clear all buckets
        for thread_buck in thread_buckets.iter_mut() {
            for bucket in thread_buck.iter_mut() {
                bucket.clear();
            }
        }

        // Generate updates and bucket by destination vertex block
        let generation_started = Instant::now();
        let pairs = thread_buckets.par_iter_mut().enumerate().map(|(t, local_buckets)| {
            let row_start = block_start + t * rows_per_thread;
            let row_end = (row_start + rows_per_thread).min(block_end);
            let mut pairs = 0usize;

            for i in row_start..row_end {
                // Count while these lists are hot. Heaps can have holes.
                // In sparse rounds most hubs have no work, including some
                // with one new entry but no old partners.
                let new_cands = candidates.get_new(i);
                let new = new_cands.iter().filter(|&&id| id >= 0).count();
                if new == 0 {
                    continue;
                }
                let old_cands = candidates.get_old(i);
                let old = old_cands.iter().filter(|&&id| id >= 0).count();
                if new == 1 && old == 0 {
                    continue;
                }
                pairs += new * (new - 1) / 2 + new * old;
                if i + 1 < row_end {
                    source.prefetch_hub(candidates, i + 1, graph);
                }

                let mut emit = |j: usize, p: i32, thresh_p: f32, slot: usize, neighbor: i32,
                                is_old: bool, value: f32, thresh_q: f32| {
                    if one_sided {
                        // Roots only fall while this block is applied. An offer that
                        // fails the strict heap test now can never pass it later.
                        ownership.route(p, neighbor, value < thresh_p, value < thresh_q, |owner, point, neighbor| {
                            let update = PotentialUpdate { point, neighbor, distance: value };
                            local_buckets[owner].push(Record::encode(
                                update, i - block_start, j, slot, is_old,
                            ));
                        });
                    } else if value <= thresh_p.max(thresh_q) {
                        let update = PotentialUpdate { point: p, neighbor, distance: value };
                        bucket_update(local_buckets, update, i - block_start, j, slot, is_old, &ownership);
                    }
                };
                let root = |id: i32| graph.max_distance(id as usize);
                let start = source.tiled_prefix(
                    new_cands, old_cands, root, |j, slot, neighbor, is_old, value, p_root, q_root| {
                        emit(j, new_cands[j], p_root, slot, neighbor, is_old, value, q_root);
                    },
                );
                for j in start..max_candidates {
                    let p = new_cands[j];
                    if p < 0 {
                        continue;
                    }
                    let thresh_p = graph.max_distance(p as usize);
                    for (neighbors, slot_base, skip_self) in
                        [(&new_cands[j + 1..], j + 1, false), (old_cands, 0, true)]
                    {
                        if neighbors.is_empty() {
                            continue;
                        }
                        source.distances(p, neighbors, skip_self, |slot, neighbor, value| {
                            emit(j, p, thresh_p, slot_base + slot, neighbor, skip_self, value, root(neighbor));
                        });
                    }
                }
            }
            pairs
        }).sum::<usize>();

        generation_seconds += generation_started.elapsed().as_secs_f64();
        observe(&thread_buckets, block_start, pairs);

        // Apply updates - each thread only reads buckets destined for the vertices it owns
        let thread_buckets_apply = &thread_buckets;

        let application_started = Instant::now();
        let rows = RawRows::new(graph);
        total_changes += (0..n_vertex_blocks)
            .into_par_iter()
            .map(|owner| {
                let mut local_changes = 0usize;
                for producer in thread_buckets_apply {
                    for record in &producer[owner] {
                        let update = record.decode(candidates, block_start);
                        let (p, q, d) = (update.point, update.neighbor, update.distance);
                        if one_sided {
                            // SAFETY: only explicit records from route reach this path.
                            // Each owner writes its own rows in original producer order.
                            local_changes += unsafe { rows.push_owned(p, q, d) };
                        } else {
                            // A two-sided record may also name a different owner's row.
                            // SAFETY: only this thread writes the rows it owns.
                            if ownership.owns(owner, p as usize) {
                                local_changes += unsafe { rows.push(p as usize, q, d) } as usize;
                            }
                            if ownership.owns(owner, q as usize) {
                                local_changes += unsafe { rows.push(q as usize, p, d) } as usize;
                            }
                        }
                    }
                }
                local_changes
            })
            .sum::<usize>();
        application_seconds += application_started.elapsed().as_secs_f64();
    }

    (total_changes, generation_seconds, application_seconds)
}

#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod benchmark {
    use super::*;

    #[derive(Debug, Default)]
    pub struct UpdateBufferStats {
        pub records: usize,
        pub duplicate_records: usize,
        pub nonempty_buckets: usize,
        pub peak_live_bytes: usize,
        pub peak_capacity_bytes: usize,
        pub bucket_metadata_bytes: usize,
    }

    pub fn replay<D: Distance<f32>>(
        graph: &mut NeighborHeap,
        candidates: &CandidateSets,
        data: &[f32],
        dim: usize,
        distance: &D,
        packed: bool,
    ) -> (usize, f64, f64) {
        if packed && CandidateRefUpdate::supports(UPDATE_BLOCK_SIZE, candidates.max_candidates) {
            update_iteration_with::<D, CandidateRefUpdate>(graph, candidates, data, dim, distance)
        } else {
            update_iteration_with::<D, PotentialUpdate>(graph, candidates, data, dim, distance)
        }
    }

    pub fn buffer_stats<D: Distance<f32>>(
        graph: &mut NeighborHeap,
        candidates: &CandidateSets,
        data: &[f32],
        dim: usize,
        distance: &D,
        packed: bool,
    ) -> UpdateBufferStats {
        if packed && CandidateRefUpdate::supports(UPDATE_BLOCK_SIZE, candidates.max_candidates) {
            collect::<D, CandidateRefUpdate>(graph, candidates, data, dim, distance)
        } else {
            collect::<D, PotentialUpdate>(graph, candidates, data, dim, distance)
        }
    }

    fn collect<D: Distance<f32>, Record: UpdateRecord>(
        graph: &mut NeighborHeap,
        candidates: &CandidateSets,
        data: &[f32],
        dim: usize,
        distance: &D,
    ) -> UpdateBufferStats {
        let threads = rayon::current_num_threads().max(1);
        let vertex_span = (graph.n_points + threads - 1) / threads;
        let mut stats = UpdateBufferStats::default();
        update_iteration_observed::<D, Record>(graph, candidates, data, dim, distance, |buckets, block_start| {
            let mut live = 0;
            let mut capacity = 0;
            for producer in buckets {
                for (destination, bucket) in producer.iter().enumerate() {
                    live += bucket.len();
                    capacity += bucket.capacity();
                    stats.nonempty_buckets += usize::from(!bucket.is_empty());
                    for record in bucket {
                        let update = record.decode(candidates, block_start);
                        let point_owner = update.point as usize / vertex_span;
                        let neighbor_owner = update.neighbor as usize / vertex_span;
                        stats.duplicate_records += usize::from(
                            point_owner != neighbor_owner && destination == neighbor_owner,
                        );
                    }
                }
            }
            stats.records += live;
            stats.peak_live_bytes = stats.peak_live_bytes.max(live * std::mem::size_of::<Record>());
            stats.peak_capacity_bytes = stats.peak_capacity_bytes.max(capacity * std::mem::size_of::<Record>());
            stats.bucket_metadata_bytes = std::mem::size_of_val(buckets)
                + buckets.iter().map(|producer| producer.capacity() * std::mem::size_of::<Vec<Record>>()).sum::<usize>();
        });
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::SquaredEuclidean;

    #[test]
    fn exact_join_preserves_distances_and_slot_order() {
        use crate::distance::{AlternativeDot, DirectNormalizedCosine};

        fn check<D: Distance<f32>>(metric: D) {
            for dim in [63, 64, 65, 127, 129, 200, 384, 511, 512, 513] {
                let data: Vec<f32> = (0..67 * dim)
                    .map(|i| ((i * 37 % 997) as f32 - 498.0) * 0.0007)
                    .collect();
                let pairs = FloatPairs { data: &data, dim, distance: &metric };
                for (width, filled) in [
                    (3, 3), (4, 4), (12, 0), (15, 1), (16, 2), (16, 3), (23, 4),
                    (30, 5), (30, 6), (30, 7), (30, 30), (60, 55), (60, 60), (61, 61),
                ] {
                    let mut new = vec![-1; width];
                    for i in 0..filled {
                        new[(i * 7 + 3) % width] = i as i32;
                    }
                    // Include holes as well as entries already in the new list.
                    let old: Vec<i32> = (0..width)
                        .map(|i| if i % 5 == 3 { -1 } else { (i * 13 % 67) as i32 })
                        .collect();
                    for old in [old.as_slice(), &[]] {
                        let mut got = Vec::new();
                        let start = pairs.tiled_prefix(&new, old, |id| id as f32, |j, slot, id, is_old, score, a, b| {
                            assert_eq!((a, b), (new[j] as f32, id as f32));
                            got.push((j, slot, id, is_old, score.to_bits()));
                        });
                        if D::JOIN_STRIP.is_some() && (64..=512).contains(&dim)
                            && (4..=60).contains(&width) && filled >= 4
                        {
                            assert!(start > 0);
                        }
                        let mut expected = Vec::new();
                        for (j, &p) in new.iter().enumerate().take(start) {
                            if p < 0 {
                                continue;
                            }
                            let row = |id: i32| &data[id as usize * dim..(id as usize + 1) * dim];
                            for (is_old, ids, first) in [(false, new.as_slice(), j + 1), (true, old, 0)] {
                                for (slot, &q) in ids.iter().enumerate().skip(first) {
                                    if q >= 0 && !(is_old && p == q) {
                                        let score = metric.distance(row(p), row(q));
                                        expected.push((j, slot, q, is_old, score.to_bits()));
                                    }
                                }
                            }
                        }
                        assert_eq!(got, expected, "{} d={dim} n={filled}", metric.name());
                    }
                }
            }
        }
        check(SquaredEuclidean);
        check(DirectNormalizedCosine);
        check(AlternativeDot);
    }

    #[test]
    fn packed_update_layout_and_limits() {
        assert_eq!(std::mem::size_of::<PotentialUpdate>(), 12);
        assert_eq!(std::mem::size_of::<CandidateRefUpdate>(), 8);
        assert_eq!(std::mem::align_of::<CandidateRefUpdate>(), std::mem::align_of::<u64>());
        for width in [0, 1, 60, 64] {
            assert!(CandidateRefUpdate::supports(16384, width));
        }
        assert!(!CandidateRefUpdate::supports(16385, 60));
        assert!(!CandidateRefUpdate::supports(16384, 65));
        assert_eq!(CandidateRefUpdate::pack(16383, 63, 63, true, f32::from_bits(u32::MAX)).0,
            (1u64 << 59) - 1);
    }

    #[test]
    fn packed_update_fields_preserve_all_distance_bits() {
        for row in [0, 1, 16383] {
            for point_slot in [0, 1, 59, 63] {
                for neighbor_slot in [0, 1, 59, 63] {
                    for old in [false, true] {
                        for bits in [0, 1, 0x80000000, 0x3f800000, 0x7f7fffff,
                            0xff7fffff, 0x7f800000, 0xff800000, 0x7fc01234, u32::MAX] {
                            let packed = CandidateRefUpdate::pack(row, point_slot, neighbor_slot,
                                old, f32::from_bits(bits));
                            assert_eq!(packed.0 as u32, bits);
                            assert_eq!(((packed.0 >> 32) & 0x3fff) as usize, row);
                            assert_eq!(((packed.0 >> 46) & 0x3f) as usize, point_slot);
                            assert_eq!(((packed.0 >> 52) & 0x3f) as usize, neighbor_slot);
                            assert_eq!(packed.0 & (1 << 58) != 0, old);
                            assert_eq!(packed.0 >> 59, 0);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_update_decodes_candidate_ids_without_narrowing() {
        let block_start = UPDATE_BLOCK_SIZE;
        let n_vertices = block_start + UPDATE_BLOCK_SIZE;
        let mut candidates = CandidateSets {
            new_indices: vec![-1; n_vertices * 64],
            old_indices: vec![-1; n_vertices * 64],
            n_vertices,
            max_candidates: 64,
        };
        for offset in [0, UPDATE_BLOCK_SIZE - 1] {
            let start = (block_start + offset) * 64;
            candidates.new_indices[start] = 0;
            candidates.new_indices[start + 63] = i32::MAX;
            candidates.old_indices[start + 63] = i32::MAX - 1;
            for old in [false, true] {
                let update = CandidateRefUpdate::pack(offset, 0, 63, old, -0.0)
                    .unpack(&candidates, block_start);
                assert_eq!(update.point, 0);
                assert_eq!(update.neighbor, i32::MAX - i32::from(old));
                assert_eq!(update.distance.to_bits(), (-0.0f32).to_bits());
            }
        }
    }

    fn ordered_update_reference(
        graph: &mut NeighborHeap,
        candidates: &CandidateSets,
        data: &[f32],
        dimension: usize,
    ) -> usize {
        let mut changes = 0;
        for block_start in (0..graph.n_points).step_by(UPDATE_BLOCK_SIZE) {
            let block_end = (block_start + UPDATE_BLOCK_SIZE).min(graph.n_points);
            let mut updates = Vec::new();
            for row in block_start..block_end {
                let new = candidates.get_new(row);
                let old = candidates.get_old(row);
                for (slot, &point) in new.iter().enumerate() {
                    if point < 0 {
                        continue;
                    }
                    for (neighbors, skip_self) in [(&new[slot + 1..], false), (old, true)] {
                        for &neighbor in neighbors {
                            if neighbor < 0 || (skip_self && neighbor == point) {
                                continue;
                            }
                            let point_start = point as usize * dimension;
                            let neighbor_start = neighbor as usize * dimension;
                            let value = SquaredEuclidean.distance(
                                &data[point_start..point_start + dimension],
                                &data[neighbor_start..neighbor_start + dimension],
                            );
                            if value <= graph.max_distance(point as usize)
                                .max(graph.max_distance(neighbor as usize)) {
                                updates.push(PotentialUpdate { point, neighbor, distance: value });
                            }
                        }
                    }
                }
            }
            for update in updates {
                changes += usize::from(graph.checked_flagged_push(
                    update.point as usize, update.neighbor, update.distance, true,
                ));
                changes += usize::from(graph.checked_flagged_push(
                    update.neighbor as usize, update.point, update.distance, true,
                ));
            }
        }
        changes
    }

    fn assert_same_heap(actual: &NeighborHeap, expected: &NeighborHeap) {
        assert_eq!(actual.indices, expected.indices);
        assert_eq!(actual.flags, expected.flags);
        assert!(actual.distances.iter().zip(&expected.distances)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()));
    }

    #[test]
    fn packed_updates_match_ordered_replay() {
        for (n_points, dimension, width) in [
            (0, 7, 6), (3, 7, 0), (3, 7, 1), (19, 7, 6), (19, 35, 6),
            (19, 100, 60), (19, 35, 64), (19, 35, 65), (UPDATE_BLOCK_SIZE + 7, 35, 6),
        ] {
            let data: Vec<f32> = (0..n_points * dimension)
                .map(|position| ((position * 17) % 23) as f32).collect();
            let mut candidates = CandidateSets {
                new_indices: vec![-1; n_points * width],
                old_indices: vec![-1; n_points * width],
                n_vertices: n_points,
                max_candidates: width,
            };
            for row in 0..n_points {
                for slot in 0..width {
                    if (row + slot) % 7 != 0 {
                        candidates.new_indices[row * width + slot] =
                            ((row * 11 + slot * 3) % n_points) as i32;
                    }
                    if (row + slot) % 5 != 0 {
                        candidates.old_indices[row * width + slot] =
                            ((row * 5 + slot * 7) % n_points) as i32;
                    }
                }
            }
            let initial = NeighborHeap::new(n_points, 5);
            let mut expected = initial.clone();
            let expected_changes = ordered_update_reference(&mut expected, &candidates, &data, dimension);
            for threads in [1, 4, 8] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let mut wide = initial.clone();
                    let changes = update_iteration_with::<_, PotentialUpdate>(
                        &mut wide, &candidates, &data, dimension, &SquaredEuclidean,
                    ).0;
                    assert_eq!(changes, expected_changes);
                    assert_same_heap(&wide, &expected);
                    let mut directed = initial.clone();
                    let mut pairs = 0;
                    let changes = update_iteration_observed_source::<_, PotentialUpdate>(
                        &mut directed, &candidates,
                        &FloatPairs { data: &data, dim: dimension, distance: &SquaredEuclidean },
                        true, |_, _, count| pairs += count,
                    ).0;
                    assert_eq!(pairs, candidates.join_pairs());
                    assert_eq!(changes, expected_changes);
                    assert_same_heap(&directed, &expected);
                    if CandidateRefUpdate::supports(UPDATE_BLOCK_SIZE, width) {
                        let mut packed = initial.clone();
                        let changes = update_iteration_with::<_, CandidateRefUpdate>(
                            &mut packed, &candidates, &data, dimension, &SquaredEuclidean,
                        ).0;
                        assert_eq!(changes, expected_changes);
                        assert_same_heap(&packed, &expected);
                    }
                    let mut selected = initial.clone();
                    let changes = update_iteration(
                        &mut selected, &candidates, &data, dimension, &SquaredEuclidean,
                    ).0;
                    assert_eq!(changes, expected_changes);
                    assert_same_heap(&selected, &expected);
                });
            }
        }
    }

    #[test]
    fn packed_updates_preserve_convergence() {
        check_packed_convergence(SquaredEuclidean);
        check_packed_convergence(crate::distance::AlternativeDot);
        check_packed_convergence(crate::distance::DirectNormalizedCosine);
        check_packed_convergence(crate::distance::InnerProduct);
    }

    #[cfg(feature = "bench-internals")]
    #[test]
    fn packed_update_buffer_accounting_matches_routing() {
        let mut candidates = CandidateSets {
            new_indices: vec![-1; 16],
            old_indices: vec![-1; 16],
            n_vertices: 8,
            max_candidates: 2,
        };
        candidates.new_indices[..4].copy_from_slice(&[0, 7, 2, 3]);
        let data = create_test_data(8, 1);
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut wide = NeighborHeap::new(8, 1);
                let mut packed = wide.clone();
                let wide_stats = benchmark::buffer_stats(&mut wide, &candidates, &data, 1, &SquaredEuclidean, false);
                let packed_stats = benchmark::buffer_stats(&mut packed, &candidates, &data, 1, &SquaredEuclidean, true);
                // An update is written once per distinct owner of its endpoints.
                let ownership = Ownership::from_env(8, threads);
                let duplicates = usize::from(ownership.owner(0) != ownership.owner(7))
                    + usize::from(ownership.owner(2) != ownership.owner(3));
                assert_same_heap(&wide, &packed);
                assert_eq!(wide_stats.records, 2 + duplicates);
                assert_eq!(wide_stats.duplicate_records, duplicates);
                assert_eq!(packed_stats.records, wide_stats.records);
                assert_eq!(packed_stats.duplicate_records, duplicates);
                assert_eq!(packed_stats.peak_live_bytes * 3, wide_stats.peak_live_bytes * 2);
                assert_eq!(packed_stats.peak_capacity_bytes * 3, wide_stats.peak_capacity_bytes * 2);
                assert_eq!(packed_stats.bucket_metadata_bytes, wide_stats.bucket_metadata_bytes);
                assert_eq!(packed_stats.nonempty_buckets, wide_stats.nonempty_buckets);
            });
        }
    }

    fn check_packed_convergence<D: Distance<f32>>(distance: D) {
        let n_points = 128;
        let dimension = 35;
        let mut rng = FastRng::new(7);
        let data: Vec<f32> = (0..n_points * dimension)
            .map(|_| (rng.next_float() - 0.5) / dimension as f32).collect();
        for degree in [15, 30] {
            let mut initial = NeighborHeap::new(n_points, degree);
            for point in 0..n_points {
                for offset in 1..=degree {
                    let neighbor = (point + offset * 13) % n_points;
                    let value = distance.distance(
                        &data[point * dimension..(point + 1) * dimension],
                        &data[neighbor * dimension..(neighbor + 1) * dimension],
                    );
                    initial.checked_flagged_push(point, neighbor as i32, value, true);
                }
            }
            for threads in [1, 4] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let mut wide = initial.clone();
                    let mut packed = initial.clone();
                    let mut wide_rng = FastRng::new(42);
                    let mut packed_rng = FastRng::new(42);
                    let mut converged = false;
                    for _ in 0..10 {
                        let wide_candidates = CandidateSets::build_from_graph(&mut wide, degree, &mut wide_rng);
                        let packed_candidates = CandidateSets::build_from_graph(&mut packed, degree, &mut packed_rng);
                        assert_eq!(wide_candidates.new_indices, packed_candidates.new_indices);
                        assert_eq!(wide_candidates.old_indices, packed_candidates.old_indices);
                        let wide_changes = update_iteration_with::<_, PotentialUpdate>(
                            &mut wide, &wide_candidates, &data, dimension, &distance,
                        ).0;
                        let packed_changes = update_iteration_with::<_, CandidateRefUpdate>(
                            &mut packed, &packed_candidates, &data, dimension, &distance,
                        ).0;
                        assert_eq!(wide_changes, packed_changes);
                        assert_same_heap(&wide, &packed);
                        if wide_changes == 0 {
                            converged = true;
                            break;
                        }
                    }
                    assert!(converged, "metric={}", distance.name());
                });
            }
        }
    }

    #[test]
    #[should_panic]
    fn packed_update_rejects_truncated_rows() {
        CandidateRefUpdate::pack(16384, 0, 0, false, 1.0);
    }

    #[test]
    #[should_panic]
    fn packed_update_rejects_truncated_slots() {
        CandidateRefUpdate::pack(0, 64, 0, false, 1.0);
    }

    fn create_test_data(n: usize, dim: usize) -> Vec<f32> {
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                data.push((i * dim + j) as f32 * 0.1);
            }
        }
        data
    }

    fn random_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = FastRng::new(seed);
        (0..n * dim).map(|_| rng.next_float()).collect()
    }

    fn exact_neighbors(data: &[f32], n: usize, dim: usize, k: usize) -> Vec<Vec<i32>> {
        (0..n)
            .map(|i| {
                let mut row: Vec<(f32, i32)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| (SquaredEuclidean.distance(&data[i * dim..(i + 1) * dim], &data[j * dim..(j + 1) * dim]), j as i32))
                    .collect();
                row.sort_by(|a, b| a.0.total_cmp(&b.0));
                row.into_iter().take(k).map(|(_, j)| j).collect()
            })
            .collect()
    }

    #[test]
    fn fill_random_tops_up_short_heaps_as_pynndescent() {
        let (n, dim, k) = (200, 4, 6);
        let data = random_data(n, dim, 3);
        let pairs = FloatPairs { data: &data, dim, distance: &SquaredEuclidean };
        let row = |point: usize| &data[point * dim..(point + 1) * dim];
        let mut graph = NeighborHeap::new(n, k);
        // Point 0 is full, point 1 has two neighbours (not new), the rest none.
        for neighbor in 1..=k {
            graph.checked_flagged_push(0, neighbor as i32, SquaredEuclidean.distance(row(0), row(neighbor)), false);
        }
        for neighbor in [5, 9] {
            graph.checked_flagged_push(1, neighbor, SquaredEuclidean.distance(row(1), row(neighbor as usize)), false);
        }
        let full_row = graph.get_row(0).0.to_vec();
        fill_random(&mut graph, &pairs, &mut FastRng::new(7));

        assert_eq!(graph.get_row(0).0, &full_row[..], "full heaps are left alone");
        let (indices, _, flags) = graph.get_row(1);
        assert!(indices.contains(&5) && indices.contains(&9));
        assert_eq!(flags.iter().filter(|&&f| f == 0).count(), 2, "only drawn points are new");
        let mut filled = 0;
        for point in 1..n {
            let (indices, distances, flags) = graph.get_row(point);
            for slot in 0..k {
                let neighbor = indices[slot];
                if neighbor < 0 {
                    continue;
                }
                filled += 1;
                assert_ne!(neighbor as usize, point);
                assert_eq!(distances[slot], SquaredEuclidean.distance(row(point), row(neighbor as usize)));
                assert!(point == 1 || flags[slot] == 1);
            }
        }
        // A repeated draw is not redrawn, so a few slots may stay empty.
        assert!(filled >= (n - 1) * k * 95 / 100, "{filled}");
    }

    #[test]
    fn directed_records_reach_each_eligible_row_once() {
        for striped in [false, true] {
            for threads in [1, 3, 8] {
                let owners = Ownership::new(257, threads, striped);
                for (p, q) in [(0, 1), (1, 0), (0, 256), (256, 0), (63, 64)] {
                    for (to_p, to_q) in [(false, false), (true, false), (false, true), (true, true)] {
                        let mut graph = NeighborHeap::new(257, 1);
                        let rows = RawRows::new(&mut graph);
                        let mut records = 0;
                        let mut changes = 0;
                        owners.route(p, q, to_p, to_q, |owner, target, other| {
                            records += 1;
                            assert!(owners.owns(owner, target as usize));
                            if other >= 0 {
                                assert!(owners.owns(owner, other as usize));
                            }
                            // SAFETY: this is the only writer and route uses valid point IDs.
                            changes += unsafe { rows.push_owned(target, other, 1.0) };
                        });
                        let shared = owners.owner(p as usize) == owners.owner(q as usize);
                        assert_eq!(changes, to_p as usize + to_q as usize);
                        assert_eq!(records, changes - (shared && to_p && to_q) as usize);
                        assert_eq!(graph.indices[p as usize], if to_p { q } else { -1 });
                        assert_eq!(graph.indices[q as usize], if to_q { p } else { -1 });
                    }
                }
            }
        }
    }

    #[test]
    fn one_sided_updates_preserve_graph() {
        let (n, dim, k) = (1500, 8, 12);
        let data = random_data(n, dim, 5);
        let pairs = FloatPairs { data: &data, dim, distance: &SquaredEuclidean };
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut rng = FastRng::new(11);
                let mut two_sided = NeighborHeap::new(n, k);
                for point in 0..n {
                    for _ in 0..k {
                        let neighbor = rng.next_index(n);
                        if neighbor != point {
                            let d = SquaredEuclidean.distance(&data[point * dim..(point + 1) * dim], &data[neighbor * dim..(neighbor + 1) * dim]);
                            two_sided.checked_flagged_push(point, neighbor as i32, d, true);
                        }
                    }
                }
                let mut one_sided = two_sided.clone();
                for _ in 0..4 {
                    let seed = rng.next_u64();
                    let candidates = CandidateSets::build_from_graph(&mut two_sided, k, &mut FastRng::new(seed));
                    let same = CandidateSets::build_from_graph(&mut one_sided, k, &mut FastRng::new(seed));
                    assert_eq!(candidates.new_indices, same.new_indices);
                    let (changes, _, _, load) = update_iteration_counted(&mut two_sided, &candidates, &pairs, false);
                    let (one_changes, _, _, directed) = update_iteration_counted(&mut one_sided, &candidates, &pairs, true);
                    assert_eq!(load.pairs, candidates.join_pairs());
                    assert_eq!(load.pairs, directed.pairs);
                    assert_eq!(two_sided.indices, one_sided.indices);
                    assert_eq!(two_sided.distances, one_sided.distances);
                    assert_eq!(two_sided.flags, one_sided.flags);
                    assert_eq!(changes, one_changes);
                    assert!(directed.emitted <= load.emitted);
                    // Packed records reconstruct both endpoints from candidate slots.
                    if cfg!(feature = "packed-updates") {
                        assert_eq!(directed.emitted, load.emitted);
                    } else if changes > 0 {
                        assert!(directed.emitted < load.emitted);
                    }
                }
            });
        }
    }

    #[test]
    fn one_sided_updates_preserve_built_graphs() {
        let (n, dim, k) = (1500, 48, 10);
        let data = random_data(n, dim, 31);
        for progressive in [ProgressiveBuild::Never, ProgressiveBuild::Always, ProgressiveBuild::Sq4] {
            for threads in [1, 4] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let build = |one_sided_updates| {
                        let params = NNDescentParams {
                            n_neighbors: k, n_trees: 2, leaf_size: 30, max_candidates: k, n_iters: 6,
                            progressive, one_sided_updates, ..Default::default()
                        };
                        let (graph, stats) = nn_descent(&data, n, dim, &SquaredEuclidean, &params, &mut FastRng::new(42));
                        (graph, stats.approximate_iterations)
                    };
                    let ((two, approx), (one, _)) = (build(false), build(true));
                    assert_eq!(approx > 0, progressive != ProgressiveBuild::Never);
                    assert_eq!(two.indices, one.indices);
                    assert_eq!(two.distances, one.distances);
                    assert_eq!(two.flags, one.flags);
                });
            }
        }
    }

    #[test]
    fn capped_candidates_keep_recall() {
        let (n, dim, k) = (2000, 6, 10);
        let data = random_data(n, dim, 9);
        let truth = exact_neighbors(&data, n, dim, k);
        let recall = |multiplier: f32, one_sided: bool| {
            let params = NNDescentParams {
                n_neighbors: k, n_trees: 2, leaf_size: 20, max_candidates: k, n_iters: 12,
                progressive: ProgressiveBuild::Never, candidate_cap_multiplier: multiplier,
                one_sided_updates: one_sided, ..Default::default()
            };
            let (graph, stats) = nn_descent(&data, n, dim, &SquaredEuclidean, &params, &mut FastRng::new(42));
            assert_eq!(stats.join_pairs.len(), stats.updates.len());
            let hits: usize = (0..n)
                .map(|i| graph.get_row(i).0.iter().filter(|j| truth[i].contains(j)).count())
                .sum();
            (hits as f64 / (n * k) as f64, stats.join_pairs.iter().sum::<usize>())
        };
        let (uncapped, _) = recall(0.0, false);
        let (capped, capped_pairs) = recall(1.5, false);
        let (both, both_pairs) = recall(1.5, true);
        assert!(uncapped > 0.95, "uncapped recall {uncapped}");
        assert!(capped > uncapped - 0.02, "capped recall {capped} vs {uncapped}");
        assert_eq!((both, both_pairs), (capped, capped_pairs));
    }

    #[test]
    fn striped_ownership_preserves_graph() {
        let (n, dim, k) = (3001, 8, 12);
        let data = random_data(n, dim, 21);
        let pairs = FloatPairs { data: &data, dim, distance: &SquaredEuclidean };
        let distance = |p: usize, q: usize| SquaredEuclidean.distance(&data[p * dim..(p + 1) * dim], &data[q * dim..(q + 1) * dim]);
        for threads in [1, 3, 8] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let owners = [Ownership::new(n, threads, false), Ownership::new(n, threads, true)];
                // Leaf-style updates between nearby ids, as on sorted data.
                let mut rng = FastRng::new(3);
                let updates: Vec<Vec<(i32, i32, f32)>> = (0..threads)
                    .map(|_| {
                        (0..4000)
                            .map(|_| {
                                let p = rng.next_index(n);
                                let q = (p + 1 + rng.next_index(200)) % n;
                                (p as i32, q as i32, distance(p, q))
                            })
                            .collect()
                    })
                    .collect();
                let mut graphs = [NeighborHeap::new(n, k), NeighborHeap::new(n, k)];
                for (graph, ownership) in graphs.iter_mut().zip(owners) {
                    let buckets: Vec<LeafBuckets> = updates
                        .iter()
                        .map(|producer| {
                            let mut buckets = LeafBuckets::new(&ownership, producer.len());
                            for &(p, q, d) in producer {
                                buckets.emit(p, q, d, f32::INFINITY, f32::INFINITY, false, &ownership);
                            }
                            buckets
                        })
                        .collect();
                    apply_leaf_updates(graph, &buckets, ownership);
                }
                assert_eq!(graphs[0].indices, graphs[1].indices);
                assert_eq!(graphs[0].distances, graphs[1].distances);

                for _ in 0..3 {
                    let seed = rng.next_u64();
                    let mut changes = [0; 2];
                    for ((graph, ownership), changes) in graphs.iter_mut().zip(owners).zip(&mut changes) {
                        let candidates = CandidateSets::build_from_graph(graph, k, &mut FastRng::new(seed));
                        *changes = update_iteration_owned::<_, PotentialUpdate>(
                            graph, &candidates, &pairs, true, ownership, |_, _, _| {},
                        ).0;
                    }
                    assert_eq!(changes[0], changes[1]);
                    assert_eq!(graphs[0].indices, graphs[1].indices);
                    assert_eq!(graphs[0].distances, graphs[1].distances);
                    assert_eq!(graphs[0].flags, graphs[1].flags);
                }
            });
        }
    }

    #[test]
    fn striped_owners_are_in_range_and_spread_runs_of_ids() {
        for threads in [1, 3, 8] {
            let ownership = Ownership::new(200_000, threads, true);
            let owners: Vec<usize> = (0..200_000).map(|v| ownership.owner(v)).collect();
            assert!(owners.iter().enumerate().all(|(v, &owner)| owner < threads && ownership.owns(owner, v)));
            // constant within stripes of 64
            assert!(owners.chunks(64).all(|stripe| stripe.iter().all(|&owner| owner == stripe[0])));
            // a run of 16384 consecutive ids is spread over all owners
            let mut load = vec![0usize; threads];
            owners[50_000..66_384].iter().for_each(|&owner| load[owner] += 1);
            let mean = 16384.0 / threads as f64;
            assert!(*load.iter().max().unwrap() as f64 <= 1.25 * mean, "{load:?}");
        }
    }

    #[test]
    fn leaf_update_reserve_is_bounded_for_degenerate_leaves() {
        assert_eq!(leaf_update_capacity(512, 64, 8), 131072);
        assert_eq!(leaf_update_capacity(512, 73429, 8), 1 << 20);
        assert_eq!(leaf_update_capacity(512, usize::MAX, 8), 1 << 20);
        assert_eq!(leaf_update_capacity(128, 0, 1), 1024);
    }

    #[test]
    fn leaf_initialization_matches_ordered_reference() {
        for n_points in [3, 37] {
            let dim = 100;
            let data: Vec<f32> = (0..n_points * dim)
                .map(|position| ((position * 17) % 23) as f32)
                .collect();
            let leaves: Vec<Vec<i32>> = (0..600)
                .map(|leaf_index| {
                    let mut leaf: Vec<i32> = (0..n_points.min(15))
                        .map(|offset| ((leaf_index + offset) % n_points) as i32)
                        .collect();
                    leaf.push(-1);
                    leaf
                })
                .collect();
            for degree in [15, 30] {
                let mut expected = NeighborHeap::new(n_points, degree);
                for leaf in &leaves {
                    for (position, &point) in leaf.iter().take_while(|&&point| point >= 0).enumerate() {
                        for &neighbor in leaf[position + 1..].iter().take_while(|&&neighbor| neighbor >= 0) {
                            let distance = SquaredEuclidean.distance(
                                &data[point as usize * dim..(point as usize + 1) * dim],
                                &data[neighbor as usize * dim..(neighbor as usize + 1) * dim],
                            );
                            expected.checked_flagged_push(point as usize, neighbor, distance, true);
                            expected.checked_flagged_push(neighbor as usize, point, distance, true);
                        }
                    }
                }
                for threads in [1, 2, 4, 8] {
                    for one_sided in [false, true] {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                        let mut actual = NeighborHeap::new(n_points, degree);
                        pool.install(|| {
                            initialize_from_leaves(&mut actual, &leaves, &data, dim, &SquaredEuclidean, 64, one_sided)
                        });
                        assert_eq!(actual.indices, expected.indices, "threads={threads} one_sided={one_sided}");
                        assert_eq!(actual.distances, expected.distances, "threads={threads} one_sided={one_sided}");
                        assert_eq!(actual.flags, expected.flags, "threads={threads} one_sided={one_sided}");
                    }
                }
            }
        }
    }

    #[test]
    fn oversized_leaf_initialization_matches_bounded_groups() {
        let n_points = 1025;
        let dim = 100;
        let data = create_test_data(n_points, dim);
        let mut leaf: Vec<i32> = (0..n_points as i32).collect();
        leaf.extend([-1, i32::MAX]);
        let groups: Vec<Vec<i32>> = leaf[..n_points].chunks(16).map(|group| group.to_vec()).collect();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut expected = NeighborHeap::new(n_points, 15);
            let mut actual = NeighborHeap::new(n_points, 15);
            pool.install(|| {
                initialize_from_leaves(&mut expected, &groups, &data, dim, &SquaredEuclidean, 16, false);
                initialize_from_leaves(&mut actual, &[leaf.clone()], &data, dim, &SquaredEuclidean, 16, true);
            });
            assert_eq!(actual.indices, expected.indices);
            assert_eq!(actual.distances, expected.distances);
            assert_eq!(actual.flags, expected.flags);
            for point in 0..n_points {
                assert!(actual.indices[point * 15..(point + 1) * 15].iter()
                    .all(|&neighbor| neighbor < 0 || neighbor as usize / 16 == point / 16));
            }
        }
    }

    #[test]
    fn batched_updates_match_individual_distances() {
        check_batched_updates(SquaredEuclidean, false);
        check_batched_updates(crate::distance::Cosine, true);
        check_batched_updates(crate::distance::AlternativeDot, true);
        check_batched_updates(crate::distance::DirectNormalizedCosine, true);
        check_batched_updates(crate::distance::InnerProduct, false);
        check_batched_updates(crate::distance::Dot, true);
        check_batched_updates(crate::distance::AlternativeCosine, true);
        check_batched_updates(crate::distance::AlternativeInnerProduct, false);
        check_batched_updates(crate::distance::Manhattan, false);
    }

    fn check_batched_updates<D: Distance<f32>>(distance: D, angular: bool) {
        #[derive(Clone)]
        struct Individual<D>(D);

        impl<D: Distance<f32>> Distance<f32> for Individual<D> {
            fn distance(&self, query: &[f32], candidate: &[f32]) -> f32 {
                self.0.distance(query, candidate)
            }

            fn name(&self) -> &'static str {
                self.0.name()
            }
        }

        for dimension in [31, 100, 784] {
            let mut data_rng = FastRng::new(13);
            let mut data: Vec<f32> = (0..128 * dimension).map(|_| (data_rng.next_float() - 0.5) / dimension as f32).collect();
            data[..dimension].fill(0.0);
            for degree in [15, 30] {
                let params = NNDescentParams {
                    n_neighbors: degree, n_trees: 2, leaf_size: 20, max_candidates: degree,
                    n_iters: 5, delta: 0.001, angular, max_depth: 100, verbose: false,
                    progressive: ProgressiveBuild::Never,
                    code_trees: true,
                    ..Default::default()
                };
                for threads in [1, 4] {
                    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                        let (expected, expected_stats) = nn_descent(
                            &data, 128, dimension, &Individual(distance.clone()), &params, &mut FastRng::new(42),
                        );
                        let (actual, actual_stats) = nn_descent(
                            &data, 128, dimension, &distance, &params, &mut FastRng::new(42),
                        );
                        assert_eq!(actual.indices, expected.indices);
                        assert_eq!(actual.distances, expected.distances);
                        assert_eq!(actual.flags, expected.flags);
                        assert_eq!(actual_stats.updates, expected_stats.updates);
                        let iterations = actual_stats.updates.len();
                        assert_eq!(actual_stats.update_seconds.len(), iterations);
                        assert_eq!(actual_stats.update_generation_seconds.len(), iterations);
                        assert_eq!(actual_stats.update_application_seconds.len(), iterations);
                        for iteration in 0..iterations {
                            let generation = actual_stats.update_generation_seconds[iteration];
                            let application = actual_stats.update_application_seconds[iteration];
                            assert!(generation.is_finite() && generation >= 0.0);
                            assert!(application.is_finite() && application >= 0.0);
                            assert!(generation + application <= actual_stats.update_seconds[iteration]);
                        }
                    });
                }
            }
        }
    }

    #[test]
    fn test_nn_descent_basic() {
        let n_points = 100;
        let dim = 10;
        let data = create_test_data(n_points, dim);
        let distance = SquaredEuclidean;
        let mut rng = FastRng::new(42);

        let params = NNDescentParams {
            n_neighbors: 10,
            n_trees: 2,
            leaf_size: 20,
            max_candidates: 20,
            n_iters: 5,
            delta: 0.001,
            angular: false,
            max_depth: 100,
            verbose: false,
            progressive: ProgressiveBuild::Never,
            code_trees: true,
            ..Default::default()
        };

        let (graph, _stats) = nn_descent(&data, n_points, dim, &distance, &params, &mut rng);

        // Check that each point has neighbors
        for point in 0..n_points {
            let (indices, distances, _) = graph.get_row(point);

            // Should have some valid neighbors
            let valid_count = indices.iter().filter(|&&x| x >= 0).count();
            assert!(valid_count > 0, "Point {} has no valid neighbors", point);

            // Distances should be finite for valid neighbors
            for (&idx, &dist) in indices.iter().zip(distances.iter()) {
                if idx >= 0 {
                    assert!(dist.is_finite(), "Infinite distance for point {}", point);
                }
            }
        }
    }

    #[test]
    fn test_nn_descent_self_not_neighbor() {
        let n_points = 50;
        let dim = 5;
        let data = create_test_data(n_points, dim);
        let distance = SquaredEuclidean;
        let mut rng = FastRng::new(42);

        let params = NNDescentParams::new(5);

        let (graph, _) = nn_descent(&data, n_points, dim, &distance, &params, &mut rng);

        // No point should have itself as a neighbor
        for point in 0..n_points {
            let (indices, _, _) = graph.get_row(point);
            assert!(
                !indices.contains(&(point as i32)),
                "Point {} has itself as neighbor",
                point
            );
        }
    }
}
