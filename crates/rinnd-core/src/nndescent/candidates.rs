//! Candidate set management for NN-Descent.
//!
//! This implements the new/old candidate separation that is key to
//! NN-Descent's efficiency - we skip comparing (old, old) pairs.

use crate::heap::NeighborHeap;
use crate::rng::FastRng;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CandidateBuildStats {
    /// Counting new-candidate occurrences for the candidate cap (zero without one).
    pub occurrence_seconds: f64,
    pub initialization_seconds: f64,
    pub forward_seconds: f64,
    pub reverse_seconds: f64,
    pub mark_seconds: f64,
    pub release_seconds: f64,
    /// Vertices with at least one new candidate.
    pub active_vertices: usize,
}

#[cfg(not(feature = "compact-candidates"))]
type ReverseCandidate = (usize, i32, f32, bool);

#[cfg(feature = "compact-candidates")]
#[derive(Clone, Copy)]
#[repr(C)]
struct ReverseCandidate {
    destination: i32,
    flagged_candidate: i32,
    priority: f32,
}

#[inline]
fn reverse_candidate(destination: i32, candidate: i32, priority: f32, is_new: bool) -> ReverseCandidate {
    #[cfg(feature = "compact-candidates")]
    {
        debug_assert!(destination >= 0 && candidate >= 0);
        ReverseCandidate {
            destination,
            flagged_candidate: if is_new { !candidate } else { candidate },
            priority,
        }
    }
    #[cfg(not(feature = "compact-candidates"))]
    (destination as usize, candidate, priority, is_new)
}

#[inline]
fn unpack_reverse_candidate(record: ReverseCandidate) -> (usize, i32, f32, bool) {
    #[cfg(feature = "compact-candidates")]
    {
        let is_new = record.flagged_candidate < 0;
        let candidate = if is_new { !record.flagged_candidate } else { record.flagged_candidate };
        (record.destination as usize, candidate, record.priority, is_new)
    }
    #[cfg(not(feature = "compact-candidates"))]
    record
}

/// Limit on how many new-candidate lists a point enters in one iteration.
///
/// A point just inserted into many heaps (hubs, dense clusters) is a new
/// candidate of many vertices, and each of those local joins pairs it with
/// much the same points, so many distances repeat pairs joined elsewhere in
/// the iteration. With `occurrences[b]` the number of new lists b could enter,
/// each occurrence of b in a's list is kept with probability
/// `min(1, cap / occurrences[b])`, decided by a hash of (a, b, seed) so every
/// pass agrees without storing the decision. Dropped occurrences lose their
/// new flag like unsampled ones. Port of lmcinnes/pynndescent#309.
pub(crate) struct CandidateCap {
    occurrences: Vec<AtomicU32>,
    cap: f64,
    seed: u64,
}

impl CandidateCap {
    pub(crate) fn new(graph: &NeighborHeap, cap: f64, seed: u64) -> Self {
        Self { occurrences: count_new_occurrences(graph), cap, seed }
    }

    /// Whether point `b` may enter vertex `a`'s new candidates.
    #[inline(always)]
    pub(crate) fn keep(&self, a: usize, b: usize) -> bool {
        let occurrences = self.occurrences[b].load(Ordering::Relaxed) as f64;
        if occurrences <= self.cap {
            return true;
        }
        let mut x = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ self.seed;
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
        let u = (x >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        u * occurrences < self.cap
    }
}

/// `occurrences[b]`: how many new-candidate lists b could enter this
/// iteration, i.e. new entries listing b (b enters their row's list) plus new
/// entries in b's own row (b enters each of their lists).
pub(crate) fn count_new_occurrences(graph: &NeighborHeap) -> Vec<AtomicU32> {
    let n_vertices = graph.n_points;
    let k = graph.k;
    let mut occurrences = Vec::with_capacity(n_vertices);
    occurrences.resize_with(n_vertices, || AtomicU32::new(0));
    if k == 0 || n_vertices == 0 {
        return occurrences;
    }
    const ROWS_PER_TASK: usize = 1024;
    graph
        .indices
        .par_chunks(ROWS_PER_TASK * k)
        .zip(graph.flags.par_chunks(ROWS_PER_TASK * k))
        .enumerate()
        .for_each(|(chunk, (indices, flags))| {
            for (row, (row_indices, row_flags)) in indices.chunks_exact(k).zip(flags.chunks_exact(k)).enumerate() {
                let mut own = 0u32;
                for (&neighbor, &flag) in row_indices.iter().zip(row_flags) {
                    if neighbor >= 0 && flag != 0 {
                        own += 1;
                        occurrences[neighbor as usize].fetch_add(1, Ordering::Relaxed);
                    }
                }
                if own > 0 {
                    occurrences[chunk * ROWS_PER_TASK + row].fetch_add(own, Ordering::Relaxed);
                }
            }
        });
    occurrences
}

/// A point in many rows has many chances to be sampled as a forward
/// candidate. Reverse offers come from its own bounded heap. Give these
/// offers a smaller (better) key and complement the forward draw so a poor
/// draw in one direction is a good one in the other. No incidence counts.
#[inline]
fn reverse_priority(forward: f32, single_pass: bool) -> f32 {
    if single_pass { (1.0 - forward) * 0.5 } else { forward }
}

/// Candidate sets using flat arrays for cache efficiency.
///
/// This separation is crucial for NN-Descent performance:
/// - (new, new) pairs: always compare
/// - (new, old) pairs: always compare  
/// - (old, old) pairs: skip (already compared in previous iteration)
#[derive(Clone, Debug)]
pub struct CandidateSets {
    /// New candidate indices, flat array shape (n_vertices × max_candidates)
    /// -1 indicates empty slot
    pub new_indices: Vec<i32>,
    /// Old candidates, flat like new_indices. Empty on the internal all-new leaf round.
    pub old_indices: Vec<i32>,
    /// Number of vertices
    pub n_vertices: usize,
    /// Maximum candidates per vertex
    pub max_candidates: usize,
}

#[derive(Default)]
pub(crate) struct CandidateWorkspace {
    pub(super) sampling: super::degree::Sampling,
    #[cfg(feature = "bench-internals")]
    pub(super) incoming: super::exposure::Incoming,
    #[cfg(feature = "bench-internals")]
    pub(super) sampler: super::priority::Sampler,
    new_indices: Vec<i32>,
    old_indices: Vec<i32>,
    new_priority: Vec<f32>,
    old_priority: Vec<f32>,
    /// Rows the last active-set build may have written; `None` means all rows.
    #[cfg(feature = "active-candidates")]
    dirty_rows: Option<Vec<bool>>,
}

impl CandidateWorkspace {
    fn reset<T: Clone>(stored: &mut Vec<T>, size: usize, value: T) -> Vec<T> {
        let mut values = std::mem::take(stored);
        values.truncate(size);
        values.fill(value.clone());
        values.resize(size, value);
        values
    }

    fn take_arrays(&mut self, size: usize) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
        #[cfg(feature = "active-candidates")]
        {
            self.dirty_rows = None;
        }
        (
            Self::reset(&mut self.new_indices, size, -1),
            Self::reset(&mut self.new_priority, size, f32::INFINITY),
            Self::reset(&mut self.old_indices, size, -1),
            Self::reset(&mut self.old_priority, size, f32::INFINITY),
        )
    }

    /// The active builder finishes the new heaps before starting the old
    /// heaps, so both passes can use one priority array.
    #[cfg(feature = "active-candidates")]
    fn take_arrays_active(&mut self, size: usize, width: usize) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
        let reusable = |dirty: &Vec<bool>| {
            width > 0
                && dirty.len() * width == size
                && self.new_indices.len() == size
                && self.new_priority.len() == size
                && self.old_indices.len() == size
        };
        let Some(dirty) = self.dirty_rows.take().filter(reusable) else {
            self.old_priority = Vec::new();
            return (
                Self::reset(&mut self.new_indices, size, -1),
                Self::reset(&mut self.new_priority, size, f32::INFINITY),
                Self::reset(&mut self.old_indices, size, -1),
            );
        };
        let mut new_indices = std::mem::take(&mut self.new_indices);
        let mut new_priority = std::mem::take(&mut self.new_priority);
        let mut old_indices = std::mem::take(&mut self.old_indices);
        new_indices
            .par_chunks_mut(width)
            .zip(new_priority.par_chunks_mut(width))
            .zip(old_indices.par_chunks_mut(width))
            .zip(dirty.par_iter())
            .filter(|(_, dirty)| **dirty)
            .for_each(|(((new_index, new_rank), old_index), _)| {
                new_index.fill(-1);
                new_rank.fill(f32::INFINITY);
                old_index.fill(-1);
            });
        (new_indices, new_priority, old_indices)
    }

    #[cfg(any(feature = "candidate-workspace", test))]
    pub(crate) fn recycle(&mut self, candidates: CandidateSets) {
        self.new_indices = candidates.new_indices;
        self.old_indices = candidates.old_indices;
    }
}

impl CandidateSets {
    #[cfg(feature = "bench-internals")]
    #[doc(hidden)]
    pub fn replay_heap_updates(priorities: &mut [f32], indices: &mut [i32], updates: &[(f32, i32)], vector: bool) {
        if vector {
            for &(priority, index) in updates {
                checked_heap_push_flat_with::<true>(priorities, indices, priority, index);
            }
        } else {
            for &(priority, index) in updates {
                checked_heap_push_flat_with::<false>(priorities, indices, priority, index);
            }
        }
    }

    /// Get new candidates for a vertex as a slice.
    #[inline]
    pub fn get_new(&self, vertex: usize) -> &[i32] {
        let start = vertex * self.max_candidates;
        &self.new_indices[start..start + self.max_candidates]
    }

    /// Get old candidates for a vertex as a slice.
    #[inline]
    pub fn get_old(&self, vertex: usize) -> &[i32] {
        if self.old_indices.is_empty() {
            return &[];
        }
        let start = vertex * self.max_candidates;
        &self.old_indices[start..start + self.max_candidates]
    }

    /// Build candidate sets from the current neighbor graph (parallel version).
    ///
    /// This uses a block-based parallel approach matching PyNNDescent:
    /// - Vertices are divided into blocks
    /// - Each thread handles one block but iterates all vertices
    /// - A thread only writes to heaps in its block
    /// - This avoids write conflicts without locks
    pub fn build_from_graph(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
    ) -> Self {
        Self::build_from_graph_impl::<false, false>(graph, max_candidates, rng, &mut CandidateWorkspace::default(), 0.0, false, false).0
    }

    /// Like [`build_from_graph`](Self::build_from_graph), with each point kept
    /// in about `cap_multiplier * max_candidates` new-candidate lists at most
    /// (see [`CandidateCap`]); `cap_multiplier <= 0` is uncapped. The
    /// `blocked-candidates` builder ignores the cap.
    pub fn build_from_graph_capped(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        cap_multiplier: f32,
    ) -> Self {
        Self::build_from_graph_impl::<false, false>(graph, max_candidates, rng, &mut CandidateWorkspace::default(), cap_multiplier, false, false).0
    }

    pub(crate) fn build_from_graph_profiled(
        workspace: &mut CandidateWorkspace,
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        cap_multiplier: f32,
        single_pass: bool,
    ) -> (Self, CandidateBuildStats) {
        Self::build_from_graph_impl::<true, false>(graph, max_candidates, rng, workspace, cap_multiplier, single_pass, false)
    }

    #[cfg(any(feature = "candidate-workspace", test))]
    pub(crate) fn build_from_graph_reusing(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        workspace: &mut CandidateWorkspace,
        cap_multiplier: f32,
        single_pass: bool,
        after_leaves: bool,
    ) -> (Self, CandidateBuildStats) {
        Self::build_from_graph_impl::<true, true>(graph, max_candidates, rng, workspace, cap_multiplier, single_pass, after_leaves)
    }

    fn build_from_graph_impl<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        workspace: &mut CandidateWorkspace,
        cap_multiplier: f32,
        single_pass: bool,
        after_leaves: bool,
    ) -> (Self, CandidateBuildStats) {
        #[cfg(not(feature = "active-candidates"))]
        let _ = after_leaves;
        let n_vertices = graph.n_points;
        let n_threads = rayon::current_num_threads().max(1);

        #[cfg(feature = "blocked-candidates")]
        if blocked::enabled() {
            let (mut lists, stats) = blocked::build::<PROFILE, REUSE>(
                graph, max_candidates, rng, workspace, single_pass,
            );
            workspace.sampling.packed.finish_lists(graph, &mut lists);
            return (lists, stats);
        }

        // The cap draws its seed only when enabled, so uncapped builds keep
        // their RNG stream.
        let started = Instant::now();
        let cap = (cap_multiplier > 0.0 && max_candidates > 0).then(|| {
            CandidateCap::new(graph, cap_multiplier as f64 * max_candidates as f64, rng.next_u64())
        });
        let occurrence_seconds = if cap.is_some() { started.elapsed().as_secs_f64() } else { 0.0 };
        let cap = cap.as_ref();

        // Use the parallel version if we have enough vertices
        let parallel = n_vertices >= 256 && n_threads > 1;
        let (mut candidates, mut stats) = if parallel {
            #[cfg(feature = "active-candidates")]
            {
                Self::build_from_graph_parallel_active::<PROFILE, REUSE>(graph, max_candidates, rng, n_threads, workspace, cap, single_pass, after_leaves)
            }
            #[cfg(not(feature = "active-candidates"))]
            {
                Self::build_from_graph_parallel::<PROFILE, REUSE>(graph, max_candidates, rng, n_threads, workspace, cap, single_pass)
            }
        } else {
            Self::build_from_graph_sequential::<PROFILE, REUSE>(graph, max_candidates, rng, workspace, cap, single_pass)
        };
        if !parallel || !cfg!(feature = "active-candidates") {
            workspace.sampling.packed.finish_lists(graph, &mut candidates);
        }
        stats.occurrence_seconds = occurrence_seconds;
        (candidates, stats)
    }

    /// Sequential version of candidate building.
    fn build_from_graph_sequential<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        workspace: &mut CandidateWorkspace,
        cap: Option<&CandidateCap>,
        single_pass: bool,
    ) -> (Self, CandidateBuildStats) {
        let mut stats = CandidateBuildStats::default();
        let started = PROFILE.then(Instant::now);
        let n_vertices = graph.n_points;
        let k = graph.k;

        // Flat arrays for cache efficiency
        let size = n_vertices * max_candidates;
        let (mut new_indices, mut new_priority, mut old_indices, mut old_priority) = if REUSE {
            workspace.take_arrays(size)
        } else {
            (vec![-1; size], vec![f32::INFINITY; size], vec![-1; size], vec![f32::INFINITY; size])
        };

        stats.initialization_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);

        // Process all edges: forward (i -> neighbor) and reverse (neighbor -> i)
        for i in 0..n_vertices {
            let row_start = i * k;

            for j in 0..k {
                let neighbor = graph.indices[row_start + j];
                if neighbor < 0 {
                    continue;
                }
                let neighbor_idx = neighbor as usize;
                let is_new = graph.flags[row_start + j] != 0;
                let draw = rng.next_float();
                let priority = workspace.sampling.key(neighbor_idx, draw);
                let keep_forward = !is_new || cap.map_or(true, |cap| cap.keep(i, neighbor_idx));
                let keep_reverse = !is_new || cap.map_or(true, |cap| cap.keep(neighbor_idx, i));

                // Add forward edge (i -> neighbor) - neighbor is candidate for i
                let offset_i = i * max_candidates;
                if is_new {
                    if keep_forward {
                        checked_heap_push_flat(
                            &mut new_priority[offset_i..offset_i + max_candidates],
                            &mut new_indices[offset_i..offset_i + max_candidates],
                            priority,
                            neighbor,
                        );
                    }
                } else {
                    checked_heap_push_flat(
                        &mut old_priority[offset_i..offset_i + max_candidates],
                        &mut old_indices[offset_i..offset_i + max_candidates],
                        priority,
                        neighbor,
                    );
                }

                // Add reverse edge (neighbor -> i) - i is candidate for neighbor
                // The sequential sampler historically uses an independent draw.
                let reverse_draw = if single_pass {
                    reverse_priority(draw, true)
                } else {
                    rng.next_float()
                };
                let reverse_priority = workspace.sampling.key(i, reverse_draw);
                let offset_n = neighbor_idx * max_candidates;
                if is_new {
                    if keep_reverse {
                        checked_heap_push_flat(
                            &mut new_priority[offset_n..offset_n + max_candidates],
                            &mut new_indices[offset_n..offset_n + max_candidates],
                            reverse_priority,
                            i as i32,
                        );
                    }
                } else {
                    checked_heap_push_flat(
                        &mut old_priority[offset_n..offset_n + max_candidates],
                        &mut old_indices[offset_n..offset_n + max_candidates],
                        reverse_priority,
                        i as i32,
                    );
                }
            }
        }

        stats.forward_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        // Mark neighbors that appear in new_candidates as old (flag=0) in the graph
        Self::mark_old_flags(graph, &new_indices, max_candidates, cap, single_pass);
        stats.mark_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        if REUSE {
            workspace.new_priority = new_priority;
            workspace.old_priority = old_priority;
        } else {
            drop(new_priority);
            drop(old_priority);
        }
        stats.release_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());

        (Self {
            new_indices,
            old_indices,
            n_vertices,
            max_candidates,
        }, stats)
    }

    /// Parallel version of candidate building using two-phase approach.
    ///
    /// Phase 1: Each thread processes its own block's rows, pushing forward edges.
    ///          Also collects reverse edges bucketed by destination block.
    /// Phase 2: Each thread applies reverse edges destined for its block.
    ///
    /// This is O(n*k) total scan work instead of O(n_threads * n*k).
    #[cfg_attr(all(feature = "active-candidates", not(test)), allow(dead_code))]
    fn build_from_graph_parallel<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        n_threads: usize,
        workspace: &mut CandidateWorkspace,
        cap: Option<&CandidateCap>,
        single_pass: bool,
    ) -> (Self, CandidateBuildStats) {
        let mut stats = CandidateBuildStats::default();
        let started = PROFILE.then(Instant::now);
        let n_vertices = graph.n_points;
        let k = graph.k;
        let block_size = (n_vertices + n_threads - 1) / n_threads;

        // Flat arrays for all blocks
        let size = n_vertices * max_candidates;
        let (mut new_indices, mut new_priority, mut old_indices, mut old_priority) = if REUSE {
            workspace.take_arrays(size)
        } else {
            (vec![-1; size], vec![f32::INFINITY; size], vec![-1; size], vec![f32::INFINITY; size])
        };

        // Create per-thread RNG seeds
        let thread_seeds: Vec<u64> = (0..n_threads).map(|_| rng.next_u64()).collect();

        // Read-only references
        let graph_indices = &graph.indices;
        let graph_flags = &graph.flags;

        stats.initialization_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);

        // Phase 1: Each thread processes its own rows (forward edges) and collects
        // reverse edges bucketed by destination block.
        // reverse_buckets[src_thread][dest_block] = Vec of (dest_vertex, candidate, priority, is_new)
        let reverse_buckets: Vec<Vec<Vec<ReverseCandidate>>> = (0..n_threads)
            .into_par_iter()
            .map(|thread_idx| {
                let block_start = thread_idx * block_size;
                let block_end = ((thread_idx + 1) * block_size).min(n_vertices);

                if block_start >= n_vertices {
                    return vec![Vec::new(); n_threads];
                }

                let mut local_rng = FastRng::new(thread_seeds[thread_idx]);

                // Per-destination-block reverse edge buckets
                let mut buckets: Vec<Vec<ReverseCandidate>> = vec![Vec::new(); n_threads];

                // SAFETY: Each thread writes to disjoint portions [block_start*mc .. block_end*mc)
                let new_idx_ptr = new_indices.as_ptr() as *mut i32;
                let new_pri_ptr = new_priority.as_ptr() as *mut f32;
                let old_idx_ptr = old_indices.as_ptr() as *mut i32;
                let old_pri_ptr = old_priority.as_ptr() as *mut f32;

                for i in block_start..block_end {
                    let row_start = i * k;

                    for j in 0..k {
                        let flat_idx = row_start + j;
                        let neighbor = graph_indices[flat_idx];

                        if neighbor < 0 {
                            continue;
                        }
                        let neighbor_idx = neighbor as usize;
                        let is_new = graph_flags[flat_idx] != 0;
                        let draw = local_rng.next_float();
                        let priority = workspace.sampling.key(neighbor_idx, draw);
                        let keep_forward = !is_new || cap.map_or(true, |cap| cap.keep(i, neighbor_idx));
                        let keep_reverse = !is_new || cap.map_or(true, |cap| cap.keep(neighbor_idx, i));

                        // Forward edge: push (neighbor) as candidate for vertex i
                        let offset = i * max_candidates;
                        if !keep_forward {
                            // dropped by the candidate cap
                        } else if is_new {
                            unsafe {
                                let pri = std::slice::from_raw_parts_mut(
                                    new_pri_ptr.add(offset),
                                    max_candidates,
                                );
                                let idx = std::slice::from_raw_parts_mut(
                                    new_idx_ptr.add(offset),
                                    max_candidates,
                                );
                                checked_heap_push_flat(pri, idx, priority, neighbor);
                            }
                        } else {
                            unsafe {
                                let pri = std::slice::from_raw_parts_mut(
                                    old_pri_ptr.add(offset),
                                    max_candidates,
                                );
                                let idx = std::slice::from_raw_parts_mut(
                                    old_idx_ptr.add(offset),
                                    max_candidates,
                                );
                                checked_heap_push_flat(pri, idx, priority, neighbor);
                            }
                        }

                        // Reverse edge: push (i) as candidate for vertex neighbor
                        // Bucket by which block the neighbor belongs to
                        let dest_block = neighbor_idx / block_size;
                        if dest_block < n_threads && keep_reverse {
                            let priority = workspace.sampling.key(i, reverse_priority(draw, single_pass));
                            if dest_block == thread_idx {
                                // Neighbor is in our own block - handle directly
                                let n_offset = neighbor_idx * max_candidates;
                                if is_new {
                                    unsafe {
                                        let pri = std::slice::from_raw_parts_mut(
                                            new_pri_ptr.add(n_offset),
                                            max_candidates,
                                        );
                                        let idx = std::slice::from_raw_parts_mut(
                                            new_idx_ptr.add(n_offset),
                                            max_candidates,
                                        );
                                        checked_heap_push_flat(pri, idx, priority, i as i32);
                                    }
                                } else {
                                    unsafe {
                                        let pri = std::slice::from_raw_parts_mut(
                                            old_pri_ptr.add(n_offset),
                                            max_candidates,
                                        );
                                        let idx = std::slice::from_raw_parts_mut(
                                            old_idx_ptr.add(n_offset),
                                            max_candidates,
                                        );
                                        checked_heap_push_flat(pri, idx, priority, i as i32);
                                    }
                                }
                            } else {
                                buckets[dest_block].push(reverse_candidate(
                                    neighbor,
                                    i as i32,
                                    priority,
                                    is_new,
                                ));
                            }
                        }
                    }
                }

                buckets
            })
            .collect();

        stats.forward_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);

        // Phase 2: Each thread applies reverse edges destined for its block
        (0..n_threads).into_par_iter().for_each(|thread_idx| {
            let block_start = thread_idx * block_size;
            if block_start >= n_vertices {
                return;
            }

            // SAFETY: Each thread writes to disjoint portions [block_start*mc .. block_end*mc)
            let new_idx_ptr = new_indices.as_ptr() as *mut i32;
            let new_pri_ptr = new_priority.as_ptr() as *mut f32;
            let old_idx_ptr = old_indices.as_ptr() as *mut i32;
            let old_pri_ptr = old_priority.as_ptr() as *mut f32;

            // Read reverse edges from all source threads destined for this block
            for src_thread in 0..n_threads {
                if src_thread == thread_idx {
                    continue; // Already handled in Phase 1
                }
                for &record in &reverse_buckets[src_thread][thread_idx] {
                    let (dest_vertex, candidate, priority, is_new) = unpack_reverse_candidate(record);
                    let offset = dest_vertex * max_candidates;
                    if is_new {
                        unsafe {
                            let pri = std::slice::from_raw_parts_mut(
                                new_pri_ptr.add(offset),
                                max_candidates,
                            );
                            let idx = std::slice::from_raw_parts_mut(
                                new_idx_ptr.add(offset),
                                max_candidates,
                            );
                            checked_heap_push_flat(pri, idx, priority, candidate);
                        }
                    } else {
                        unsafe {
                            let pri = std::slice::from_raw_parts_mut(
                                old_pri_ptr.add(offset),
                                max_candidates,
                            );
                            let idx = std::slice::from_raw_parts_mut(
                                old_idx_ptr.add(offset),
                                max_candidates,
                            );
                            checked_heap_push_flat(pri, idx, priority, candidate);
                        }
                    }
                }
            }
        });

        stats.reverse_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        // Mark neighbors that appear in new_candidates as old (flag=0) in the graph
        Self::mark_old_flags(graph, &new_indices, max_candidates, cap, single_pass);
        stats.mark_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        drop(reverse_buckets);
        if REUSE {
            workspace.new_priority = new_priority;
            workspace.old_priority = old_priority;
        } else {
            drop(new_priority);
            drop(old_priority);
        }
        stats.release_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());

        (Self {
            new_indices,
            old_indices,
            n_vertices,
            max_candidates,
        }, stats)
    }

    /// Parallel candidate build that fills old lists only for active vertices.
    ///
    /// The join never reads old candidates of a vertex without new candidates, so
    /// new lists are built first and each thread's RNG stream is replayed for old
    /// lists. Every active row sees the same push sequence as the default build,
    /// so outputs are identical; inactive rows' old lists are left empty.
    #[cfg(feature = "active-candidates")]
    fn build_from_graph_parallel_active<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        n_threads: usize,
        workspace: &mut CandidateWorkspace,
        cap: Option<&CandidateCap>,
        single_pass: bool,
        after_leaves: bool,
    ) -> (Self, CandidateBuildStats) {
        let mut stats = CandidateBuildStats::default();
        let started = PROFILE.then(Instant::now);
        let n_vertices = graph.n_points;
        let block_size = (n_vertices + n_threads - 1) / n_threads;

        let size = n_vertices * max_candidates;
        let (mut new_indices, mut priorities, mut old_indices) = if after_leaves {
            // Every valid leaf insertion is new. Avoid allocating the two
            // old arrays or replaying the per-thread RNG for an empty pass.
            debug_assert!(graph.flags.iter().zip(&graph.indices).all(|(&f, &i)| i < 0 || f != 0));
            (vec![-1; size], vec![f32::INFINITY; size], Vec::new())
        } else if REUSE {
            workspace.take_arrays_active(size, max_candidates)
        } else {
            (vec![-1; size], vec![f32::INFINITY; size], vec![-1; size])
        };
        let thread_seeds: Vec<u64> = (0..n_threads).map(|_| rng.next_u64()).collect();
        stats.initialization_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let pass = CandidatePass {
            graph, seeds: &thread_seeds, width: max_candidates, block_size, cap, single_pass,
            #[cfg(feature = "bench-internals")]
            incoming: &workspace.incoming,
            sampling: &workspace.sampling,
            new_rows: None,
            #[cfg(feature = "bench-internals")]
            weights: workspace.sampler.weights(true),
        };
        pass.run::<PROFILE>(&mut new_indices, &mut priorities, None, &mut stats);

        // The new lists are complete. Inactive rows are still empty and
        // cannot receive old candidates, so only reset active priorities.
        let started = PROFILE.then(Instant::now);
        let active: Vec<bool> = new_indices
            .par_chunks(max_candidates.max(1))
            .zip(priorities.par_chunks_mut(max_candidates.max(1)))
            .map(|(row, ranks)| {
                let active = row.iter().any(|&candidate| candidate >= 0);
                if active && !after_leaves {
                    ranks.fill(f32::INFINITY);
                }
                active
            })
            .collect();
        stats.active_vertices = active.iter().filter(|&&value| value).count();
        stats.forward_seconds += started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        #[cfg(feature = "bench-internals")]
        workspace.sampler.observe_new(&new_indices, max_candidates, after_leaves);
        if !after_leaves && stats.active_vertices != 0 {
            let pass = CandidatePass {
                new_rows: Some(&new_indices),
                #[cfg(feature = "bench-internals")]
                weights: workspace.sampler.weights(false),
                #[cfg(feature = "bench-internals")]
                incoming: &workspace.incoming,
                sampling: &workspace.sampling,
                graph, seeds: &thread_seeds, width: max_candidates, block_size, cap, single_pass,
            };
            pass.run::<PROFILE>(&mut old_indices, &mut priorities, Some(&active), &mut stats);
        }

        let started = PROFILE.then(Instant::now);
        Self::mark_old_flags(graph, &new_indices, max_candidates, cap, single_pass);
        stats.mark_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        if REUSE {
            workspace.new_priority = priorities;
            // Every push lands in an active row, so only those rows need resetting next time.
            workspace.dirty_rows = Some(active);
        } else {
            drop(priorities);
        }
        stats.release_seconds = started.map_or(0.0, |time| time.elapsed().as_secs_f64());

        (Self {
            new_indices,
            old_indices,
            n_vertices,
            max_candidates,
        }, stats)
    }

    /// Retire sampled and capped new entries, or all entries in single-pass mode.
    fn mark_old_flags(
        graph: &mut NeighborHeap, new_indices: &[i32], max_candidates: usize,
        cap: Option<&CandidateCap>, single_pass: bool,
    ) {
        if single_pass {
            // Both lists are complete. Only insertions during the upcoming
            // join will be new next round. Keep every edge in the graph.
            graph.flags.fill(0);
            return;
        }
        let k = graph.k;
        if k == 0 {
            return;
        }
        let mark_row = |(i, flags): (usize, &mut [u8])| {
            let sampled = &new_indices[i * max_candidates..(i + 1) * max_candidates];
            let neighbors = &graph.indices[i * k..(i + 1) * k];
            for (&neighbor, flag) in neighbors.iter().zip(flags) {
                if *flag != 0 && neighbor >= 0
                    && (cap.is_some_and(|c| !c.keep(i, neighbor as usize))
                        || contains_candidate::<{ cfg!(feature = "candidate-membership") }>(sampled, neighbor))
                {
                    *flag = 0;
                }
            }
        };
        if graph.n_points < 256 || rayon::current_num_threads() <= 1 {
            graph.flags.chunks_mut(k).enumerate().for_each(mark_row);
        } else {
            graph.flags.par_chunks_mut(k).enumerate().with_min_len(256).for_each(mark_row);
        }
    }

    /// Local-join pairs these candidates generate: per vertex, nn(nn-1)/2 new-new
    /// plus nn*no new-old pairs.
    pub fn join_pairs(&self) -> usize {
        let width = self.max_candidates.max(1);
        self.new_indices
            .par_chunks(width)
            .enumerate()
            .map(|(vertex, new)| {
                let old = self.get_old(vertex);
                let n_new = new.iter().filter(|&&x| x >= 0).count();
                if n_new == 0 {
                    return 0;
                }
                let n_old = old.iter().filter(|&&x| x >= 0).count();
                n_new * (n_new - 1) / 2 + n_new * n_old
            })
            .sum()
    }

    /// Distinct unordered pairs among [`join_pairs`](Self::join_pairs): the
    /// rest repeat a pair joined at another vertex in the same iteration.
    /// Diagnostic only (sorts every pair).
    #[cfg(feature = "bench-internals")]
    #[doc(hidden)]
    pub fn distinct_join_pairs(&self) -> usize {
        let width = self.max_candidates.max(1);
        let mut pairs: Vec<u64> = self
            .new_indices
            .par_chunks(width)
            .enumerate()
            .flat_map_iter(|(vertex, new)| {
                let old = self.get_old(vertex);
                let mut row = Vec::new();
                for (j, &p) in new.iter().enumerate().filter(|(_, &p)| p >= 0) {
                    for &q in new[j + 1..].iter().chain(old).filter(|&&q| q >= 0 && q != p) {
                        let (a, b) = if p < q { (p, q) } else { (q, p) };
                        row.push(((a as u64) << 32) | b as u64);
                    }
                }
                row
            })
            .collect();
        pairs.par_sort_unstable();
        pairs.dedup();
        pairs.len()
    }

    /// Get total number of new candidates across all vertices.
    pub fn total_new(&self) -> usize {
        self.new_indices.iter().filter(|&&x| x >= 0).count()
    }

    /// Get total number of old candidates across all vertices.
    pub fn total_old(&self) -> usize {
        self.old_indices.iter().filter(|&&x| x >= 0).count()
    }
}

/// A reverse bucket is specific to a producer, a destination range and a
/// new/old pass. Only offsets within those first two ranges need encoding.
/// The priority is always stored as an unmodified f32.
#[cfg(feature = "active-candidates")]
trait ReverseOffsets: Copy + Send + Sync {
    fn bucket_rows(producer_rows: usize) -> usize;
    fn pack(source: usize, destination: usize) -> Self;
    fn unpack(self) -> (usize, usize);
}

#[cfg(feature = "active-candidates")]
const BUCKET_BITS: u32 = 12;
#[cfg(feature = "active-candidates")]
const BUCKET_ROWS: usize = 1 << BUCKET_BITS;
#[cfg(feature = "active-candidates")]
const MAX_PRODUCER_ROWS: usize = 1 << (32 - BUCKET_BITS);

#[cfg(feature = "active-candidates")]
impl ReverseOffsets for u32 {
    fn bucket_rows(_: usize) -> usize { BUCKET_ROWS }

    #[inline(always)]
    fn pack(source: usize, destination: usize) -> Self {
        debug_assert!(source < MAX_PRODUCER_ROWS && destination < BUCKET_ROWS);
        ((source as u32) << BUCKET_BITS) | destination as u32
    }

    #[inline(always)]
    fn unpack(self) -> (usize, usize) {
        ((self >> BUCKET_BITS) as usize, self as usize & (BUCKET_ROWS - 1))
    }
}

// Keep one bucket per owner on small graphs, and full offsets if a
// producer's range is too large to pack.
#[cfg(feature = "active-candidates")]
impl ReverseOffsets for (u32, u32) {
    fn bucket_rows(producer_rows: usize) -> usize { producer_rows }

    #[inline(always)]
    fn pack(source: usize, destination: usize) -> Self {
        (source as u32, destination as u32)
    }

    #[inline(always)]
    fn unpack(self) -> (usize, usize) { (self.0 as usize, self.1 as usize) }
}

#[cfg(feature = "active-candidates")]
struct CandidatePass<'a> {
    #[cfg(feature = "bench-internals")]
    incoming: &'a super::exposure::Incoming,
    sampling: &'a super::degree::Sampling,
    new_rows: Option<&'a [i32]>,
    #[cfg(feature = "bench-internals")]
    weights: super::priority::Weights<'a>,
    graph: &'a NeighborHeap,
    seeds: &'a [u64],
    width: usize,
    block_size: usize,
    cap: Option<&'a CandidateCap>,
    single_pass: bool,
}

#[cfg(feature = "active-candidates")]
impl CandidatePass<'_> {
    fn run<const PROFILE: bool>(
        &self, indices: &mut [i32], priorities: &mut [f32],
        active: Option<&[bool]>, stats: &mut CandidateBuildStats,
    ) {
        if self.width == 0 {
            return;
        }
        if cfg!(feature = "compact-candidates")
            && (BUCKET_ROWS..=MAX_PRODUCER_ROWS).contains(&self.block_size)
        {
            self.fill::<u32, PROFILE>(indices, priorities, active, stats);
        } else {
            self.fill::<(u32, u32), PROFILE>(indices, priorities, active, stats);
        }
    }

    fn fill<R: ReverseOffsets, const PROFILE: bool>(
        &self, indices: &mut [i32], priorities: &mut [f32],
        active: Option<&[bool]>, stats: &mut CandidateBuildStats,
    ) {
        let started = PROFILE.then(Instant::now);
        let graph = self.graph;
        let width = self.width;
        let block = self.block_size;
        let bucket_rows = R::bucket_rows(block);
        let want_new = active.is_none();
        let cap = if want_new { self.cap } else { None };
        let enabled = |row: usize| active.is_none_or(|mask| mask[row]);
        let push = |ids: &mut [i32], ranks: &mut [f32], row: usize, priority, id| {
            let slots = row * width..(row + 1) * width;
            checked_heap_push_flat(&mut ranks[slots.clone()], &mut ids[slots], priority, id);
        };

        // Preserve the original producer partition and RNG draw order. Local
        // reverse pushes must still be interleaved with the forward pushes.
        let remote: Vec<_> = indices.par_chunks_mut(block * width)
            .zip(priorities.par_chunks_mut(block * width))
            .enumerate()
            .map(|(producer, (ids, ranks))| {
                let start = producer * block;
                let mut rng = FastRng::new(self.seeds[producer]);
                let mut buckets = vec![Vec::new(); graph.n_points.div_ceil(bucket_rows)];
                let end = (start + block).min(graph.n_points);
                #[cfg(feature = "bench-internals")]
                let mut local = self.weights.producer(producer, want_new, graph.n_points);
                for i in start..end {
                    let source_active = enabled(i);
                    let row = i * graph.k..(i + 1) * graph.k;
                    #[cfg(feature = "bench-internals")]
                    let norm = if local.is_some() {
                        let seen = if want_new { i - start } else { end - start };
                        self.weights.normalizer(seen, graph.k, graph.n_points)
                    } else {
                        1.0
                    };
                    for (_slot, (&neighbor, &flag)) in graph.indices[row.clone()].iter().zip(&graph.flags[row]).enumerate() {
                        if neighbor < 0 {
                            continue;
                        }
                        let priority = rng.next_float();
                        let dest = neighbor as usize;
                        // Count every valid edge during the new scan,
                        // including old edges skipped by this pass.
                        #[cfg(feature = "bench-internals")]
                        let online = local.as_mut().map(|counts| self.weights.online_pair(
                            counts, want_new, norm, i, dest, priority, reverse_priority(priority, self.single_pass),
                        ));
                        if (flag != 0) != want_new {
                            continue;
                        }
                        #[cfg(feature = "bench-internals")]
                        let (priority, reverse) = online.unwrap_or_else(|| self.weights.pair(
                            i, dest, || graph.distances[i * graph.k + _slot],
                            priority, reverse_priority(priority, self.single_pass),
                        ));
                        #[cfg(not(feature = "bench-internals"))]
                        let reverse = reverse_priority(priority, self.single_pass);
                        // Complement before scaling. Forward and reverse offers
                        // compete as different candidates in different heaps.
                        let priority = self.sampling.key(dest, priority);
                        if source_active && cap.is_none_or(|c| c.keep(i, dest)) {
                            push(ids, ranks, i - start, priority, neighbor);
                        }
                        if !enabled(dest) || cap.is_some_and(|c| !c.keep(dest, i)) {
                            continue;
                        }
                        let priority = self.sampling.key(i, reverse);
                        if dest.wrapping_sub(start) < block {
                            #[cfg(feature = "bench-internals")]
                            self.incoming.record(dest, i);
                            push(ids, ranks, dest - start, priority, i as i32);
                        } else {
                            let offsets = R::pack(i - start, dest % bucket_rows);
                            buckets[dest / bucket_rows].push((offsets, priority));
                        }
                    }
                }
                buckets
            })
            .collect();
        stats.forward_seconds += started.map_or(0.0, |time| time.elapsed().as_secs_f64());

        // All local writes have finished. Repartition the destinations for
        // cache locality, preserving producer order within every row.
        let started = PROFILE.then(Instant::now);
        indices.par_chunks_mut(bucket_rows * width)
            .zip(priorities.par_chunks_mut(bucket_rows * width))
            .enumerate()
            .for_each(|(bucket, (ids, ranks))| {
                for (producer, source) in remote.iter().enumerate() {
                    let start = producer * block;
                    for &(record, priority) in &source[bucket] {
                        let (offset, row) = record.unpack();
                        #[cfg(feature = "bench-internals")]
                        self.incoming.record(bucket * bucket_rows + row, start + offset);
                        push(ids, ranks, row, priority, (start + offset) as i32);
                    }
                }
                self.sampling.packed.finish_bucket(graph, bucket * bucket_rows, ids, width, self.new_rows);
            });
        drop(remote);
        stats.reverse_seconds += started.map_or(0.0, |time| time.elapsed().as_secs_f64());
    }
}

/// Cache-blocked candidate construction (feature `blocked-candidates`).
///
/// The classic build pushes every reverse edge into the heap row of its
/// destination, a random row of n x max_candidates arrays. Here:
///
/// 1. Scatter: rows are streamed in order and each reverse edge becomes an
///    8-byte record (destination, source | new-flag) in a bucket for its
///    destination block. Blocks are sized so a block's candidate heaps fit in
///    L2 (`RINND_CAND_BLOCK_BYTES`, default 512 KiB).
/// 2. Per block: forward pushes, then the block's reverse records, then the
///    graph flags of the block's rows are marked, all while the block's heaps
///    are cache-resident. Priority scratch is per block, not n x max_candidates.
///
/// Priorities are a hash of (seed, source, destination) with one seed drawn
/// from the RNG per build, so records carry no priority and the result does
/// not depend on the thread count: records reach each block in source-row
/// order however rows are split across threads.
///
/// `RINND_BLOCKED_CANDIDATES=0` selects the original algorithm at runtime.
#[cfg(feature = "blocked-candidates")]
pub(crate) mod blocked {
    use super::{checked_heap_push_flat, CandidateBuildStats, CandidateSets, CandidateWorkspace};
    use crate::heap::NeighborHeap;
    use crate::rng::FastRng;
    use rayon::prelude::*;
    use std::time::Instant;

    const NEW_BIT: u32 = 0x8000_0000;

    pub(crate) fn enabled() -> bool {
        !matches!(std::env::var("RINND_BLOCKED_CANDIDATES").as_deref(), Ok("0"))
    }

    /// Rows per destination block: a power of two whose candidate heaps
    /// (new + old indices and priorities) fit the byte budget.
    pub(crate) fn block_rows(max_candidates: usize) -> usize {
        let budget = std::env::var("RINND_CAND_BLOCK_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512 * 1024);
        let per_row = 16 * max_candidates.max(1);
        let rows = (budget / per_row).max(1);
        (1usize << (usize::BITS - 1 - rows.leading_zeros())).clamp(64, 1 << 16)
    }

    #[inline(always)]
    fn priority(seed: u64, source: u32, destination: u32) -> f32 {
        let mut z = seed ^ (((source as u64) << 32) | destination as u64);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    pub(crate) fn build<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        workspace: &mut CandidateWorkspace,
        single_pass: bool,
    ) -> (CandidateSets, CandidateBuildStats) {
        let rows_per_block = block_rows(max_candidates);
        build_with_block_rows::<PROFILE, REUSE>(graph, max_candidates, rng, workspace, rows_per_block, single_pass)
    }

    pub(crate) fn build_with_block_rows<const PROFILE: bool, const REUSE: bool>(
        graph: &mut NeighborHeap,
        max_candidates: usize,
        rng: &mut FastRng,
        workspace: &mut CandidateWorkspace,
        rows_per_block: usize,
        single_pass: bool,
    ) -> (CandidateSets, CandidateBuildStats) {
        let mut stats = CandidateBuildStats::default();
        let started = PROFILE.then(Instant::now);
        let n = graph.n_points;
        let k = graph.k;
        let mc = max_candidates;
        let seed = rng.next_u64();
        let n_blocks = n.div_ceil(rows_per_block).max(1);
        let n_threads = rayon::current_num_threads().max(1);
        let rows_per_thread = n.div_ceil(n_threads).max(1);

        // Output arrays: reuse allocations without a full fill (each block
        // initializes its own rows).
        let size = n * mc;
        let take = |v: &mut Vec<i32>| {
            let mut v = if REUSE { std::mem::take(v) } else { Vec::new() };
            v.resize(size, -1);
            v.truncate(size);
            v
        };
        let mut new_indices = take(&mut workspace.new_indices);
        let mut old_indices = take(&mut workspace.old_indices);
        #[cfg(feature = "active-candidates")]
        {
            workspace.dirty_rows = None;
        }
        stats.initialization_seconds = started.map_or(0.0, |t| t.elapsed().as_secs_f64());

        // Phase 1: scatter reverse edges into destination-block buckets.
        let started = PROFILE.then(Instant::now);
        let indices = &graph.indices;
        let flags = &graph.flags;
        let expected = (n * k) / (n_blocks * n_threads) + 16;
        let buckets: Vec<Vec<Vec<u64>>> = (0..n_threads)
            .into_par_iter()
            .map(|t| {
                let mut out: Vec<Vec<u64>> = (0..n_blocks).map(|_| Vec::with_capacity(expected + expected / 4)).collect();
                let start = (t * rows_per_thread).min(n);
                let end = ((t + 1) * rows_per_thread).min(n);
                for i in start..end {
                    let row = &indices[i * k..(i + 1) * k];
                    let row_flags = &flags[i * k..(i + 1) * k];
                    for (&neighbor, &flag) in row.iter().zip(row_flags) {
                        if neighbor < 0 {
                            continue;
                        }
                        let source = i as u32 | if flag != 0 { NEW_BIT } else { 0 };
                        out[neighbor as usize / rows_per_block].push(((neighbor as u64) << 32) | source as u64);
                    }
                }
                out
            })
            .collect();
        stats.forward_seconds = started.map_or(0.0, |t| t.elapsed().as_secs_f64());

        // Phase 2: per destination block, build heaps and mark flags in cache.
        let started = PROFILE.then(Instant::now);
        let indices = &graph.indices;
        let flags = &mut graph.flags;
        new_indices
            .par_chunks_mut(rows_per_block * mc)
            .zip(old_indices.par_chunks_mut(rows_per_block * mc))
            .zip(flags.par_chunks_mut(rows_per_block * k))
            .enumerate()
            .for_each_init(
                || (vec![f32::INFINITY; rows_per_block * mc], vec![f32::INFINITY; rows_per_block * mc]),
                |(new_priority, old_priority), (block, ((new_rows, old_rows), block_flags))| {
                    let first_row = block * rows_per_block;
                    let rows = new_rows.len() / mc;
                    new_rows.fill(-1);
                    old_rows.fill(-1);
                    new_priority[..rows * mc].fill(f32::INFINITY);
                    old_priority[..rows * mc].fill(f32::INFINITY);
                    let mut push = |row: usize, candidate: i32, prio: f32, is_new: bool| {
                        let prio = workspace.sampling.key(candidate as usize, prio);
                        let range = row * mc..(row + 1) * mc;
                        if is_new {
                            checked_heap_push_flat(&mut new_priority[range.clone()], &mut new_rows[range], prio, candidate);
                        } else {
                            checked_heap_push_flat(&mut old_priority[range.clone()], &mut old_rows[range], prio, candidate);
                        }
                    };
                    // Forward edges of this block's rows.
                    for r in 0..rows {
                        let i = first_row + r;
                        for j in 0..k {
                            let neighbor = indices[i * k + j];
                            if neighbor < 0 {
                                continue;
                            }
                            let p = priority(seed, i as u32, neighbor as u32);
                            push(r, neighbor, p, block_flags[r * k + j] != 0);
                        }
                    }
                    // Reverse edges, in source-row order.
                    for producer in &buckets {
                        for &record in &producer[block] {
                            let destination = (record >> 32) as u32;
                            let source = record as u32;
                            let candidate = source & !NEW_BIT;
                            let p = super::reverse_priority(priority(seed, candidate, destination), single_pass);
                            push(destination as usize - first_row, candidate as i32, p, source & NEW_BIT != 0);
                        }
                    }
                    if single_pass {
                        block_flags.fill(0);
                        return;
                    }
                    // Mark sampled new neighbours as old.
                    for r in 0..rows {
                        let i = first_row + r;
                        let new_row = &new_rows[r * mc..(r + 1) * mc];
                        for j in 0..k {
                            let flag = &mut block_flags[r * k + j];
                            if *flag != 0 {
                                let neighbor = indices[i * k + j];
                                if neighbor >= 0 && new_row.contains(&neighbor) {
                                    *flag = 0;
                                }
                            }
                        }
                    }
                },
            );
        stats.reverse_seconds = started.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let started = PROFILE.then(Instant::now);
        drop(buckets);
        stats.release_seconds = started.map_or(0.0, |t| t.elapsed().as_secs_f64());

        (CandidateSets { new_indices, old_indices, n_vertices: n, max_candidates: mc }, stats)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::collections::HashSet;

        fn random_graph(n: usize, k: usize, seed: u64) -> NeighborHeap {
            let mut rng = FastRng::new(seed);
            let mut graph = NeighborHeap::new(n, k);
            for i in 0..n {
                for _ in 0..k + 3 {
                    let j = rng.next_index(n);
                    if j != i {
                        graph.checked_flagged_push(i, j as i32, rng.next_float(), rng.next_bool());
                    }
                }
            }
            graph
        }

        /// Each row holds exactly min(mc, distinct) candidates drawn from the
        /// forward and reverse edges of the right flag, without duplicates, and
        /// graph flags are cleared exactly for new neighbours that were sampled.
        #[test]
        fn blocked_candidates_are_valid_samples() {
            for &(n, k, mc, block) in &[(3000, 12, 12, 64), (2500, 20, 15, 2048), (700, 8, 8, 128), (900, 6, 6, 4096)] {
                let mut graph = random_graph(n, k, n as u64);
                let before = graph.clone();
                let mut expected_new = vec![HashSet::new(); n];
                let mut expected_old = vec![HashSet::new(); n];
                for i in 0..n {
                    for j in 0..k {
                        let nb = before.indices[i * k + j];
                        if nb < 0 { continue; }
                        let a = if before.flags[i * k + j] != 0 { &mut expected_new } else { &mut expected_old };
                        a[i].insert(nb);
                        a[nb as usize].insert(i as i32);
                    }
                }
                let (c, _) = build_with_block_rows::<false, false>(&mut graph, mc, &mut FastRng::new(1), &mut CandidateWorkspace::default(), block, false);
                for i in 0..n {
                    for (row, expected) in [(c.get_new(i), &expected_new[i]), (c.get_old(i), &expected_old[i])] {
                        let got: Vec<i32> = row.iter().copied().filter(|&x| x >= 0).collect();
                        let set: HashSet<i32> = got.iter().copied().collect();
                        assert_eq!(set.len(), got.len(), "duplicate in row {i}");
                        assert!(set.is_subset(expected), "row {i} has a non-candidate");
                        assert_eq!(got.len(), expected.len().min(mc), "row {i} size");
                    }
                    for j in 0..k {
                        let nb = before.indices[i * k + j];
                        if nb < 0 { continue; }
                        let was_new = before.flags[i * k + j] != 0;
                        let sampled = c.get_new(i).contains(&nb);
                        assert_eq!(graph.flags[i * k + j] != 0, was_new && !sampled, "flag {i},{j}");
                    }
                }
            }
        }

        /// Output does not depend on the thread count.
        #[test]
        fn blocked_candidates_are_thread_independent() {
            let base = random_graph(4000, 10, 3);
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let mut g = base.clone();
                    let (c, _) = build_with_block_rows::<false, false>(&mut g, 10, &mut FastRng::new(5), &mut CandidateWorkspace::default(), 256, false);
                    (c.new_indices, c.old_indices, g.flags)
                })
            };
            let one = run(1);
            assert_eq!(one, run(3));
            assert_eq!(one, run(8));
        }
    }
}

/// Push to a bounded priority max-heap with duplicate checking (flat slice version).
/// Uses the shift-down technique matching PyNNDescent's `checked_heap_push`.
#[inline(always)]
fn checked_heap_push_flat(priorities: &mut [f32], indices: &mut [i32], priority: f32, index: i32) {
    checked_heap_push_flat_with::<{ cfg!(feature = "candidate-membership") }>(priorities, indices, priority, index);
}

#[inline(always)]
pub(super) fn contains_candidate<const VECTOR: bool>(indices: &[i32], index: i32) -> bool {
    if VECTOR && indices.len() >= 16 {
        indices.iter().fold(0u32, |found, &candidate| found | u32::from(candidate == index)) != 0
    } else {
        indices.contains(&index)
    }
}

#[inline(always)]
fn checked_heap_push_flat_with<const VECTOR: bool>(priorities: &mut [f32], indices: &mut [i32], priority: f32, index: i32) {
    let n = priorities.len();
    if n == 0 || priority >= priorities[0] || contains_candidate::<VECTOR>(indices, index) {
        return;
    }

    // Move the larger child up into the hole. With ties the left child
    // wins, as in the original swap loop. Write the incoming pair once.
    let mut pos = 0;
    while 2 * pos + 1 < n {
        let mut child = 2 * pos + 1;
        if child + 1 < n && priorities[child + 1] > priorities[child] {
            child += 1;
        }
        if priorities[child] <= priority {
            break;
        }
        priorities[pos] = priorities[child];
        indices[pos] = indices[child];
        pos = child;
    }
    priorities[pos] = priority;
    indices[pos] = index;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_workspace_reuse_preserves_outputs_and_rng() {
        let mut workspace = CandidateWorkspace::default();
        for threads in [1, 4, 8, 1] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for (points, width) in [(513, 30), (513, 30), (71, 15), (513, 60), (0, 1), (257, 1)] {
                    let mut initial = NeighborHeap::new(points, 30);
                    for point in 0..points {
                        for slot in 0..30 {
                            if (point + slot) % 11 != 0 {
                                initial.checked_flagged_push(point, ((point * 17 + slot * 7) % points) as i32,
                                    (slot + 1) as f32, (point + slot) % 3 == 0);
                            }
                        }
                    }
                    let mut fresh_graph = initial.clone();
                    let mut reused_graph = initial;
                    let mut fresh_rng = FastRng::new(42);
                    let mut reused_rng = FastRng::new(42);
                    for iteration in 0..4 {
                        if iteration % 2 == 1 {
                            fresh_graph.flags.fill(1);
                            reused_graph.flags.fill(1);
                        }
                        let fresh = CandidateSets::build_from_graph(&mut fresh_graph, width, &mut fresh_rng);
                        let (reused, _) = CandidateSets::build_from_graph_reusing(
                            &mut reused_graph, width, &mut reused_rng, &mut workspace, 0.0, false, false,
                        );
                        assert_eq!(fresh.new_indices, reused.new_indices);
                        assert_eq!(fresh.old_indices, reused.old_indices);
                        assert_eq!(fresh_graph.flags, reused_graph.flags);
                        assert_eq!(fresh_graph.indices, reused_graph.indices);
                        assert_eq!(fresh_graph.distances, reused_graph.distances);
                        assert_eq!(fresh_rng.next_u64(), reused_rng.next_u64());
                        let index_pointer = reused.new_indices.as_ptr();
                        workspace.recycle(reused);
                        assert_eq!(workspace.new_indices.as_ptr(), index_pointer);
                    }
                }
            });
        }
    }

    #[test]
    fn shifting_preserves_candidate_ties_and_holes() {
        let mut rng = FastRng::new(149);
        for width in [1, 2, 3, 15, 16, 30, 31, 38, 40, 60] {
            let mut ranks = vec![f32::INFINITY; width];
            let mut ids = vec![-1; width];
            let mut reference = vec![(f32::INFINITY, -1); width];
            for _ in 0..512 {
                let rank = rng.next_index(11) as f32;
                let id = rng.next_index(3 * width) as i32;
                checked_heap_push_flat(&mut ranks, &mut ids, rank, id);
                if rank < reference[0].0 && reference.iter().all(|&(_, x)| x != id) {
                    reference[0] = (rank, id);
                    let mut pos = 0;
                    loop {
                        let mut largest = pos;
                        for child in [2 * pos + 1, 2 * pos + 2] {
                            if child < width && reference[child].0 > reference[largest].0 {
                                largest = child;
                            }
                        }
                        if largest == pos { break; }
                        reference.swap(pos, largest);
                        pos = largest;
                    }
                }
                assert!(ranks.iter().copied().zip(ids.iter().copied()).eq(reference.iter().copied()));
            }
        }
    }

    #[test]
    fn vector_membership_preserves_candidate_heaps() {
        let mut rng = FastRng::new(381);
        for width in [1, 3, 7, 8, 15, 16, 30, 31, 32, 60, 65] {
            let mut scalar_priorities = vec![f32::INFINITY; width + 1];
            let mut vector_priorities = scalar_priorities.clone();
            let mut scalar_indices = vec![-1; width + 1];
            let mut vector_indices = scalar_indices.clone();
            for step in 0..4000 {
                let index = match step % 19 {
                    0 => i32::MAX,
                    1 => -1,
                    _ => (rng.next_u64() % (width as u64 * 3)) as i32,
                };
                let priority = match step % 29 {
                    0 => f32::INFINITY,
                    1 => 0.0,
                    _ => rng.next_float(),
                };
                checked_heap_push_flat_with::<false>(&mut scalar_priorities[1..], &mut scalar_indices[1..], priority, index);
                checked_heap_push_flat_with::<true>(&mut vector_priorities[1..], &mut vector_indices[1..], priority, index);
                assert_eq!(scalar_indices, vector_indices);
                assert_eq!(scalar_priorities, vector_priorities);
            }
        }
    }

    #[test]
    fn candidate_profiling_preserves_outputs_flags_and_rng() {
        for threads in [1, 4, 8] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for points in [0, 71, 513] {
                    for width in [1, 15, 30, 60] {
                        let mut initial = NeighborHeap::new(points, 30);
                        for point in 0..points {
                            for slot in 0..30 {
                                if (point + slot) % 11 != 0 {
                                    initial.checked_flagged_push(point, ((point * 17 + slot * 7) % points) as i32,
                                        (slot + 1) as f32, (point + slot) % 3 == 0);
                                }
                            }
                        }
                        let mut plain_graph = initial.clone();
                        let mut timed_graph = initial;
                        let mut plain_rng = FastRng::new(42);
                        let mut timed_rng = FastRng::new(42);
                        let plain = CandidateSets::build_from_graph(&mut plain_graph, width, &mut plain_rng);
                        let started = Instant::now();
                        let (timed, stats) = CandidateSets::build_from_graph_profiled(&mut CandidateWorkspace::default(), &mut timed_graph, width, &mut timed_rng, 0.0, false);
                        let elapsed = started.elapsed().as_secs_f64();
                        assert_eq!(plain.new_indices, timed.new_indices);
                        assert_eq!(plain.old_indices, timed.old_indices);
                        assert_eq!(plain_graph.flags, timed_graph.flags);
                        assert_eq!(plain_graph.indices, timed_graph.indices);
                        assert_eq!(plain_graph.distances, timed_graph.distances);
                        assert_eq!(plain_rng.next_u64(), timed_rng.next_u64());
                        let phases = [stats.initialization_seconds, stats.forward_seconds,
                            stats.reverse_seconds, stats.mark_seconds, stats.release_seconds];
                        assert!(phases.iter().all(|value| value.is_finite() && *value >= 0.0));
                        assert!(phases.iter().sum::<f64>() <= elapsed);
                    }
                }
            });
        }
    }

    #[cfg(feature = "active-candidates")]
    #[test]
    fn reverse_offsets_preserve_boundaries_and_priority_bits() {
        assert_eq!(std::mem::size_of::<(u32, f32)>(), 8);
        for src in [0, MAX_PRODUCER_ROWS - 1] {
            for dst in [0, BUCKET_ROWS - 1] {
                let packed = u32::pack(src, dst);
                assert_eq!(packed.unpack(), (src, dst));
            }
        }
        let large = (MAX_PRODUCER_ROWS + 1, BUCKET_ROWS + 1);
        assert_eq!(<(u32, u32)>::pack(large.0, large.1).unpack(), large);

        // Misalign producer boundaries with destination buckets. Compare
        // every priority and ID after both local and remote insertions.
        let mut graph = hub_graph(3 * BUCKET_ROWS + 11, 17, BUCKET_ROWS);
        for (i, flag) in graph.flags.iter_mut().enumerate() {
            *flag = u8::from(i % 3 == 0);
        }
        let cap = CandidateCap::new(&graph, 7.5, 39);
        let mask: Vec<_> = (0..graph.n_points).map(|i| i % 5 == 0).collect();
        for active in [None, Some(mask.as_slice())] {
            let pass = CandidatePass {
                #[cfg(feature = "bench-internals")]
                incoming: &super::super::exposure::Incoming::default(),
                sampling: &super::super::degree::Sampling::default(),
                new_rows: None,
                #[cfg(feature = "bench-internals")]
                weights: super::super::priority::Weights::default(),
                graph: &graph, seeds: &[17, 44, 93], width: 9, block_size: graph.n_points.div_ceil(3),
                cap: Some(&cap), single_pass: true,
            };
            let mut full = vec![-1; graph.n_points * pass.width];
            let mut ranks = vec![f32::INFINITY; full.len()];
            let mut compact = full.clone();
            let mut packed_ranks = ranks.clone();
            pass.fill::<(u32, u32), false>(&mut full, &mut ranks, active, &mut CandidateBuildStats::default());
            pass.fill::<u32, false>(&mut compact, &mut packed_ranks, active, &mut CandidateBuildStats::default());
            assert_eq!(full, compact);
            assert!(ranks.iter().zip(&packed_ranks).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[cfg(feature = "active-candidates")]
    #[test]
    fn active_candidates_match_default_for_active_rows() {
        for threads in [2, 4, 8] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for (points, width, new_period) in [(513, 30, 3), (513, 15, 17), (1031, 30, 97), (300, 60, 1), (257, 1, 5)] {
                    let mut initial = NeighborHeap::new(points, 30);
                    for point in 0..points {
                        for slot in 0..30 {
                            if (point + slot) % 11 != 0 {
                                initial.checked_flagged_push(point, ((point * 17 + slot * 7) % points) as i32,
                                    (slot + 1) as f32, (point * 7 + slot) % new_period == 0);
                            }
                        }
                    }
                    for (capped, single_pass, weighted) in [
                        (false, false, false), (true, false, false), (false, true, false), (true, true, false),
                        (false, false, true), (false, true, true), (true, true, true),
                    ] {
                        let cap = capped.then(|| CandidateCap::new(&initial, 0.5 * width as f64, 99));
                        let mut default_graph = initial.clone();
                        let mut active_graph = initial.clone();
                        let mut default_rng = FastRng::new(42);
                        let mut active_rng = FastRng::new(42);
                        let mut workspace = CandidateWorkspace::default();
                        if weighted {
                            workspace.sampling.begin(&initial, 2);
                        }
                        let (mut expected, _) = CandidateSets::build_from_graph_parallel::<false, false>(
                            &mut default_graph, width, &mut default_rng, threads, &mut workspace, cap.as_ref(), single_pass,
                        );
                        let (actual, stats) = CandidateSets::build_from_graph_parallel_active::<true, false>(
                            &mut active_graph, width, &mut active_rng, threads, &mut workspace, cap.as_ref(), single_pass, false,
                        );
                        // The reference materializes every old list before filtering.
                        workspace.sampling.packed.finish_lists(&initial, &mut expected);
                        assert_eq!(expected.new_indices, actual.new_indices);
                        assert_eq!(default_graph.flags, active_graph.flags);
                        assert_eq!(default_rng.next_u64(), active_rng.next_u64());
                        let mut active = 0;
                        for vertex in 0..points {
                            if expected.get_new(vertex).iter().any(|&candidate| candidate >= 0) {
                                active += 1;
                                assert_eq!(expected.get_old(vertex), actual.get_old(vertex));
                            } else {
                                assert!(actual.get_old(vertex).iter().all(|&candidate| candidate < 0));
                            }
                        }
                        assert_eq!(stats.active_vertices, active);
                    }
                }
            });
        }
    }

    #[test]
    fn reverse_candidate_round_trip() {
        for destination in [0, 19, i32::MAX] {
            for candidate in [0, 31, i32::MAX] {
                for is_new in [false, true] {
                    let record = reverse_candidate(destination, candidate, 0.625, is_new);
                    assert_eq!(unpack_reverse_candidate(record), (destination as usize, candidate, 0.625, is_new));
                }
            }
        }
        #[cfg(feature = "compact-candidates")]
        assert_eq!(std::mem::size_of::<ReverseCandidate>(), 12);
    }

    #[test]
    fn test_checked_heap_push_flat_basic() {
        let mut priorities = vec![f32::INFINITY; 3];
        let mut indices = vec![-1; 3];

        checked_heap_push_flat(&mut priorities, &mut indices, 0.5, 1);
        checked_heap_push_flat(&mut priorities, &mut indices, 0.3, 2);
        checked_heap_push_flat(&mut priorities, &mut indices, 0.7, 3);

        // All three should be in
        assert!(indices.contains(&1));
        assert!(indices.contains(&2));
        assert!(indices.contains(&3));
    }

    #[test]
    fn test_checked_heap_push_flat_duplicate() {
        let mut priorities = vec![f32::INFINITY; 3];
        let mut indices = vec![-1; 3];

        checked_heap_push_flat(&mut priorities, &mut indices, 0.5, 1);
        checked_heap_push_flat(&mut priorities, &mut indices, 0.3, 1); // Duplicate - should be rejected
        checked_heap_push_flat(&mut priorities, &mut indices, 0.7, 1); // Duplicate - should be rejected

        // Only one entry should have index 1
        assert_eq!(indices.iter().filter(|&&x| x == 1).count(), 1);
    }

    #[test]
    fn test_checked_heap_push_flat_overflow() {
        let mut priorities = vec![f32::INFINITY; 3];
        let mut indices = vec![-1; 3];

        checked_heap_push_flat(&mut priorities, &mut indices, 0.9, 1);
        checked_heap_push_flat(&mut priorities, &mut indices, 0.8, 2);
        checked_heap_push_flat(&mut priorities, &mut indices, 0.7, 3);
        // Heap full with priorities [0.9, 0.8, 0.7]

        checked_heap_push_flat(&mut priorities, &mut indices, 0.5, 4); // Should replace 0.9

        // 4 should be in heap, 1 should not
        assert!(indices.contains(&4));
        assert!(!indices.contains(&1));
    }

    #[test]
    fn test_build_candidates() {
        let mut graph = NeighborHeap::new(5, 3);

        graph.unchecked_flagged_push(0, 1, 0.1, true);
        graph.unchecked_flagged_push(0, 2, 0.2, false);
        graph.unchecked_flagged_push(0, 3, 0.3, false);
        graph.unchecked_flagged_push(1, 0, 0.1, true);
        graph.unchecked_flagged_push(1, 2, 0.15, true);

        let mut rng = FastRng::new(42);
        let candidates = CandidateSets::build_from_graph(&mut graph, 10, &mut rng);

        // Check point 0's candidates include 1 as new
        let new_0 = candidates.get_new(0);
        assert!(new_0.contains(&1));

        // Check point 1's candidates include 0 and 2 as new
        let new_1 = candidates.get_new(1);
        assert!(new_1.contains(&0));
        assert!(new_1.contains(&2));
    }

    /// A graph where every row lists `hub` as a new neighbour, plus random new ones.
    fn hub_graph(points: usize, k: usize, hub: usize) -> NeighborHeap {
        let mut rng = FastRng::new(7);
        let mut graph = NeighborHeap::new(points, k);
        for point in 0..points {
            if point != hub {
                graph.checked_flagged_push(point, hub as i32, 0.5, true);
            }
            while graph.indices[point * k..(point + 1) * k].contains(&-1) {
                let neighbor = rng.next_index(points);
                if neighbor != point {
                    graph.checked_flagged_push(point, neighbor as i32, 1.0 + rng.next_float(), true);
                }
            }
        }
        graph
    }

    #[cfg(feature = "active-candidates")]
    #[test]
    fn leaf_round_omits_only_empty_work() {
        for threads in [2, 5] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for single_pass in [false, true] {
                    let mut graph = hub_graph(501, 15, 14);
                    graph.indices[0] = -1;
                    graph.flags[0] = 0;
                    let mut reference = graph.clone();
                    let mut reused = CandidateWorkspace::default();
                    let mut rng = FastRng::new(77);
                    let mut expected_rng = rng.clone();
                    for round in 0..3 {
                        let cap = CandidateCap::new(&graph, 15.0, 11);
                        let (expected, _) = CandidateSets::build_from_graph_parallel_active::<true, false>(
                            &mut reference, 12, &mut expected_rng, threads, &mut CandidateWorkspace::default(),
                            Some(&cap), single_pass, false,
                        );
                        let (lists, _) = CandidateSets::build_from_graph_parallel_active::<true, true>(
                            &mut graph, 12, &mut rng, threads, &mut reused, Some(&cap), single_pass, round == 0,
                        );
                        assert_eq!(lists.new_indices, expected.new_indices);
                        assert_eq!(lists.join_pairs(), expected.join_pairs());
                        assert_eq!(graph.flags, reference.flags);
                        assert_eq!(rng.clone().next_u64(), expected_rng.clone().next_u64());
                        if round == 0 {
                            assert!(lists.old_indices.is_empty() && reused.old_priority.is_empty());
                            assert_eq!(expected.total_old(), 0);
                        } else {
                            assert_eq!(lists.old_indices, expected.old_indices);
                        }
                        reused.recycle(lists);
                        graph.flags[5] = 1;
                        reference.flags[5] = 1;
                    }
                }
            });
        }
    }

    #[test]
    fn single_pass_retires_unsampled_edges_without_deleting_neighbors() {
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut graph = hub_graph(513, 12, 17);
                let initial = graph.clone();
                let mut rng = FastRng::new(42);
                let mut scratch = CandidateWorkspace::default();
                // More edges per heap than the sample can hold.
                let mut sample = |graph: &mut NeighborHeap| {
                    let (lists, _) = CandidateSets::build_from_graph_reusing(
                        graph, 5, &mut rng, &mut scratch, 0.0, true, false,
                    );
                    let count = lists.total_new();
                    scratch.recycle(lists);
                    count
                };
                assert_eq!(sample(&mut graph), 513 * 5);
                assert_eq!(graph.indices, initial.indices);
                assert_eq!(graph.distances, initial.distances);
                assert!(graph.flags.iter().all(|&flag| flag == 0));
                assert_eq!(sample(&mut graph), 0);

                // Only fresh insertions can restart a join. Both orientations
                // of a new edge must still be offered to the sampler.
                let neighbor = (1..513).find(|&q| !graph.contains(0, q)).unwrap();
                assert!(graph.checked_flagged_push(0, neighbor, 0.0, true));
                assert_eq!(sample(&mut graph), 2);
                assert_eq!(sample(&mut graph), 0);
            });
        }
    }

    #[test]
    fn new_occurrences_match_reference() {
        let mut graph = hub_graph(700, 6, 17);
        for (slot, flag) in graph.flags.iter_mut().enumerate() {
            *flag = u8::from(slot % 3 != 0);
        }
        graph.indices[6 * 3 + 2] = -1;
        let mut expected = vec![0u32; graph.n_points];
        for point in 0..graph.n_points {
            for slot in 0..graph.k {
                let neighbor = graph.indices[point * graph.k + slot];
                if neighbor >= 0 && graph.flags[point * graph.k + slot] != 0 {
                    expected[point] += 1;
                    expected[neighbor as usize] += 1;
                }
            }
        }
        let actual: Vec<u32> = count_new_occurrences(&graph).into_iter().map(AtomicU32::into_inner).collect();
        assert_eq!(actual, expected);
    }

    // The opt-in blocked builder does not apply the cap.
    #[cfg(not(feature = "blocked-candidates"))]
    #[test]
    fn candidate_cap_limits_new_list_membership() {
        let (points, k, width, hub, multiplier) = (400, 6, 30, 17, 0.5);
        let cap = multiplier as f64 * width as f64;
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let initial = hub_graph(points, k, hub);
                let mut uncapped_graph = initial.clone();
                let uncapped = CandidateSets::build_from_graph(&mut uncapped_graph, width, &mut FastRng::new(3));
                let appearances = |c: &CandidateSets| c.new_indices.iter().filter(|&&x| x == hub as i32).count();
                assert!(appearances(&uncapped) as f64 > 0.9 * (points - 1) as f64);

                let mut graph = initial.clone();
                let capped = CandidateSets::build_from_graph_capped(&mut graph, width, &mut FastRng::new(3), multiplier);
                let kept = appearances(&capped) as f64;
                assert!((0.5 * cap..=2.0 * cap).contains(&kept), "hub kept in {kept} lists, cap {cap}");
                // Rows that lost the hub to the cap no longer flag it new.
                for point in (0..points).filter(|&point| point != hub) {
                    if !capped.get_new(point).contains(&(hub as i32)) {
                        let slot = initial.indices[point * k..(point + 1) * k].iter().position(|&x| x == hub as i32).unwrap();
                        assert_eq!(graph.flags[point * k + slot], 0);
                    }
                }
                // Old candidates are not capped.
                assert_eq!(capped.old_indices, uncapped.old_indices);
            });
        }
    }

    #[test]
    fn test_reverse_neighbors() {
        let mut graph = NeighborHeap::new(3, 2);

        graph.unchecked_flagged_push(0, 1, 0.1, true);
        graph.unchecked_flagged_push(1, 2, 0.2, true);

        let mut rng = FastRng::new(42);
        let candidates = CandidateSets::build_from_graph(&mut graph, 10, &mut rng);

        // Point 1 should have 0 as a reverse neighbor
        let new_1 = candidates.get_new(1);
        assert!(new_1.contains(&0));

        // Point 2 should have 1 as a reverse neighbor
        let new_2 = candidates.get_new(2);
        assert!(new_2.contains(&1));
    }

    #[test]
    fn test_max_candidates_limit() {
        let mut graph = NeighborHeap::new(10, 5);

        for i in 1..10 {
            graph.unchecked_flagged_push(0, i as i32, i as f32 * 0.1, true);
        }

        let mut rng = FastRng::new(42);
        let candidates = CandidateSets::build_from_graph(&mut graph, 3, &mut rng);

        // Point 0 should have at most 3 new candidates
        let new_0 = candidates.get_new(0);
        let count = new_0.iter().filter(|&&x| x >= 0).count();
        assert!(count <= 3);
    }
}
