//! Benchmark-only first pass on signs relative to the training mean.
//! The two beams share visited storage, but never scores or pruning bounds.

use super::*;
use rayon::prelude::*;

pub struct BinaryCodes {
    mean: Vec<f32>,
    words: Vec<u64>,
}

fn pack(row: &[f32], mean: &[f32], out: &mut [u64]) {
    assert_eq!(row.len(), mean.len());
    for ((x, m), bits) in row.chunks(64).zip(mean.chunks(64)).zip(out) {
        *bits = x.iter().zip(m).enumerate().fold(0, |word, (j, (x, m))| {
            word | (u64::from(x >= m) << j)
        });
    }
}

impl BinaryCodes {
    /// The rows must be normalized and in the index's physical order.
    pub fn encode(rows: &[f32], dim: usize) -> Self {
        assert!(dim > 0 && !rows.is_empty() && rows.len() % dim == 0);
        let n = rows.len() / dim;
        let mut mean = vec![0f64; dim];
        for row in rows.chunks_exact(dim) {
            for (s, &x) in mean.iter_mut().zip(row) {
                *s += f64::from(x);
            }
        }
        let mean: Vec<_> = mean.into_iter().map(|x| (x / n as f64) as f32).collect();
        let stride = dim.div_ceil(64);
        let mut words = vec![0; n * stride];
        words.par_chunks_exact_mut(stride).zip(rows.par_chunks_exact(dim))
            .for_each(|(out, row)| pack(row, &mean, out));
        Self { mean, words }
    }

    pub fn bytes(&self) -> usize {
        self.words.len() * 8 + self.mean.len() * 4
    }
}

/// Per-thread scratch for a fixed shortlist width and expansion budgets.
pub struct BinaryStage<'a> {
    codes: &'a BinaryCodes,
    query: Vec<u64>,
    shortlist: BoundedHeap,
    binary_steps: usize,
    sq4_steps: usize,
}

impl<'a> BinaryStage<'a> {
    pub fn new(codes: &'a BinaryCodes, width: usize, binary_steps: usize, sq4_steps: usize) -> Self {
        assert!(width > 0);
        Self {
            codes,
            query: vec![0; codes.mean.len().div_ceil(64)],
            shortlist: BoundedHeap::new(width),
            binary_steps,
            sq4_steps,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search(
        &mut self,
        tree_query: &[f32],
        query: &AffineQuery,
        sq4: &AffineCodes,
        graph: &SearchGraph,
        trees: &[FlatTree],
        leaf_budget: usize,
        width: usize,
        epsilon: f32,
        min_distance: f32,
        rng: &mut FastRng,
        workspace: &mut SearchWorkspace,
    ) {
        let stride = self.query.len();
        let words = &self.codes.words;
        assert_eq!(words.len(), graph.n_vertices * stride);
        assert_eq!(tree_query.len(), sq4.dim);
        pack(tree_query, &self.codes.mean, &mut self.query);
        let distance = |id: i32| {
            let start = id as usize * stride;
            words[start..start + stride].iter().zip(&self.query)
                .map(|(x, y)| (x ^ y).count_ones()).sum::<u32>() as f32
        };
        workspace.reset(graph.n_vertices, width);
        self.shortlist.clear();
        std::mem::swap(&mut self.shortlist, &mut workspace.result_heap);
        initialize_quantized(tree_query, trees, None, &[], 0.0, leaf_budget, &distance, rng, workspace);
        if workspace.seed_set.is_empty() {
            fill_random(graph.n_vertices, width, &distance, rng, workspace);
        }
        traverse(Some(words), stride, graph, epsilon, 0.0, &distance, workspace, self.binary_steps);
        std::mem::swap(&mut self.shortlist, &mut workspace.result_heap);

        // Reset even the binary rejects. A point discarded on Hamming distance
        // can still be a good SQ4 match reachable from another beam member.
        workspace.reset(graph.n_vertices, width);
        let mut pending = std::mem::take(&mut workspace.pending);
        pending.clear();
        for idx in self.shortlist.indices() {
            workspace.visited.mark(idx);
            sq4.prefetch(idx, CODE_PREFETCH_LINES);
            pending.push(idx);
        }
        seed_affine(query, sq4, &pending, workspace);
        workspace.pending = pending;
        workspace.mips_bound = Default::default();
        traverse_affine(query, sq4, graph, epsilon, min_distance, workspace, self.sq4_steps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_word_has_zero_padding_and_reuses_training_mean() {
        let mut rows = vec![0.0; 130];
        rows[64] = 1.0;
        rows[65] = 1.0;
        let codes = BinaryCodes::encode(&rows, 65);
        assert_eq!(codes.words, [!1, 1, !0, 0]);
        let mut query = [!0; 2];
        pack(&rows[..65], &codes.mean, &mut query);
        assert_eq!(query, codes.words[..2]);
    }
}
