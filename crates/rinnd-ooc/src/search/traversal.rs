//! Bounded traversal over mapped or paged CSR and quantized codes.

use super::*;

pub(super) const BLOCK: usize = 64;
const LIMIT: &str = "visited set exhausted memory_budget_bytes";

pub(super) struct VisitPlan {
    pub dense: bool,
    pub max_visits: usize,
}

impl VisitPlan {
    pub fn new(n: usize, available: usize, force_dense: Option<bool>) -> Self {
        // Each frontier entry is a padded (f32, usize) pair. Allow 64 bytes per
        // visit for the heap and resize headroom, plus 64 for sparse hashing.
        // Spending at most half on epochs preserves the sparse visit capacity.
        const FRONTIER: usize = 64;
        const SPARSE: usize = 64;
        let table = n * size_of::<u16>();
        let dense = n < i32::MAX as usize && force_dense.unwrap_or(table <= available / 2);
        let max_visits = if dense {
            available.saturating_sub(table) / FRONTIER
        } else {
            available / (FRONTIER + SPARSE)
        };
        Self {
            dense,
            max_visits: max_visits.min(n),
        }
    }
}

impl Searcher<'_> {
    // Only the benchmark instantiates variants without gathering, hints or
    // four-way scoring. Select dense vs sparse once, outside the hot loop.
    pub(super) fn walk<const GATHER: bool, const HINT: bool, const FOUR: bool>(
        &mut self,
        q: &[f32],
    ) -> io::Result<()> {
        #[cfg(feature = "bench-cache")]
        let mut refill = self.refill.take();
        let result = if self.uses_dense_visited() {
            self.epochs.clear();
            self.dense_count = 0;
            self.traverse::<true, GATHER, HINT, FOUR>(
                q,
                #[cfg(feature = "bench-cache")]
                refill.as_deref_mut(),
            )
        } else {
            self.sparse.clear();
            self.traverse::<false, GATHER, HINT, FOUR>(
                q,
                #[cfg(feature = "bench-cache")]
                refill.as_deref_mut(),
            )
        };
        #[cfg(feature = "bench-cache")]
        if let Some(mut queue) = refill {
            let drained = queue.drain();
            self.refill = Some(queue);
            return result.and(drained);
        }
        result
    }

    fn traverse<const DENSE: bool, const GATHER: bool, const HINT: bool, const FOUR: bool>(
        &mut self,
        q: &[f32],
        #[cfg(feature = "bench-cache")] mut refill: Option<&mut paged::Refill<'_>>,
    ) -> io::Result<()> {
        self.frontier.clear();
        self.best.clear();
        self.index.codes.prepare(q, &mut self.query)?;
        let mut bound = f32::INFINITY;
        let leaf = self.index.tree.leaf(q);
        if let Some(seeds) = &self.index.tree.seeds {
            self.gather::<DENSE, GATHER, HINT, FOUR>(
                seeds[leaf].iter().map(|&v| v as usize),
                true,
                &mut bound,
            )?;
        } else {
            self.gather::<DENSE, GATHER, HINT, FOUR>(leaf, true, &mut bound)?;
        }
        while let Some(Reverse((OrderedFloat(score), vertex))) = self.frontier.pop() {
            if self.best.len() == self.cw && score >= bound {
                break;
            }
            let range = self.index.graph.range(vertex)?;
            match &self.index.graph.edges {
                Edges::Compact(ids) => self.gather::<DENSE, GATHER, HINT, FOUR>(
                    ids[range].iter().map(|&id| id as usize),
                    false,
                    &mut bound,
                )?,
                Edges::Wide(ids) => self.gather::<DENSE, GATHER, HINT, FOUR>(
                    ids[range].iter().map(|&id| id as usize),
                    false,
                    &mut bound,
                )?,
                Edges::Paged(pages) => {
                    // Do not borrow the whole workspace or hold the cache lock while scoring.
                    let mut parts = pages.parts(range)?;
                    let mut scratch = self.edge_buffer.take().unwrap();
                    let result = parts.try_for_each(|(page, part)| {
                        #[cfg(feature = "bench-cache")]
                        let queue = refill.as_deref_mut();
                        #[cfg(feature = "bench-cache")]
                        if let Some(queue) = queue {
                            queue.fetch(page, part.clone(), &mut scratch, self, bound)?;
                        } else {
                            pages.fetch(page, part.clone(), &mut scratch, Some((self, bound)))?;
                        }
                        #[cfg(not(feature = "bench-cache"))]
                        pages.fetch(page, part.clone(), &mut scratch, Some((self, bound)))?;
                        let ids: &[u64] = bytemuck::cast_slice(&scratch[part]);
                        self.gather::<DENSE, GATHER, HINT, FOUR>(
                            ids.iter().map(|&id| id as usize),
                            false,
                            &mut bound,
                        )
                    });
                    self.edge_buffer = Some(scratch);
                    result?;
                }
            }
        }
        self.candidates.clear();
        self.candidates
            .extend(self.best.drain().map(|(d, i)| (d.into_inner(), i)));
        self.candidates
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Ok(())
    }

    #[inline]
    fn mark<const DENSE: bool>(&mut self, id: usize) -> io::Result<bool> {
        require(id < self.index.info.rows, "invalid neighbor ID")?;
        if DENSE {
            if self.epochs.check_and_mark(id as i32) {
                return Ok(false);
            }
            require(self.dense_count < self.max_visits, LIMIT)?;
            self.dense_count += 1;
            Ok(true)
        } else {
            if self.sparse.len() == self.max_visits && !self.sparse.contains(&id) {
                return Err(invalid(LIMIT));
            }
            Ok(self.sparse.insert(id))
        }
    }

    #[inline]
    fn gather<const DENSE: bool, const GATHER: bool, const HINT: bool, const FOUR: bool>(
        &mut self,
        ids: impl Iterator<Item = usize>,
        seed: bool,
        bound: &mut f32,
    ) -> io::Result<()> {
        let mut len = 0;
        for id in ids {
            if !self.mark::<DENSE>(id)? {
                continue;
            }
            if !GATHER {
                let score = self.index.codes.distance(&self.query, id);
                self.offer(id, score, seed, bound)?;
                continue;
            }
            if HINT {
                self.index.codes.prefetch(id);
            }
            self.pending[len] = id;
            len += 1;
            if len == BLOCK {
                self.score::<FOUR>(len, seed, bound)?;
                len = 0;
            }
        }
        self.score::<FOUR>(len, seed, bound)
    }

    // Preserve heap update order, including ties, and finish each adjacency
    // list before the next frontier pop. Never read past the scalar tail.
    #[inline]
    fn score<const FOUR: bool>(
        &mut self,
        len: usize,
        seed: bool,
        bound: &mut f32,
    ) -> io::Result<()> {
        #[cfg(feature = "bench-cache")]
        if let Some(batch) = &mut self.code_reader {
            let scores = batch.score(&self.pending[..len], &self.index.codes, &self.query)?;
            for (i, score) in scores.into_iter().take(len).enumerate() {
                self.offer(self.pending[i], score, seed, bound)?;
            }
            return Ok(());
        }
        let mut i = 0;
        if FOUR {
            while let Some(&group) = self.pending[i..len].first_chunk::<4>() {
                let distances = self.index.codes.distance_four(&self.query, group);
                for (id, score) in group.into_iter().zip(distances) {
                    self.offer(id, score, seed, bound)?;
                }
                i += 4;
            }
        }
        for j in i..len {
            let id = self.pending[j];
            let score = self.index.codes.distance(&self.query, id);
            self.offer(id, score, seed, bound)?;
        }
        Ok(())
    }
}
