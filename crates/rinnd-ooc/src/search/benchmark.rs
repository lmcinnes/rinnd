//! CCNews traversal and layout experiments using the production searcher.

use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct TraversalMode {
    pub dense: bool,
    pub prefetch: bool,
    pub four: bool,
}

pub struct TraversalBench<'a> {
    worker: Searcher<'a>,
    mode: Option<TraversalMode>,
}

impl<'a> TraversalBench<'a> {
    /// None reproduces the pre-promotion immediate, sparse scoring loop.
    pub fn new(
        index: &'a GlobalIndex,
        options: SearchOptions,
        mode: Option<TraversalMode>,
    ) -> io::Result<Self> {
        let worker = index.build_searcher(options, Some(mode.is_some_and(|m| m.dense)))?;
        Ok(Self { worker, mode })
    }

    pub fn candidates(&self) -> &[(f32, usize)] {
        &self.worker.candidates
    }

    pub fn query_profiled(&mut self, q: &[f32]) -> io::Result<ProfiledQuery> {
        let start = Instant::now();
        let q = self.worker.prepare_input(q)?;
        match self.mode.map(|m| (m.prefetch, m.four)) {
            None => self.worker.walk::<false, false, false>(&q)?,
            Some((false, false)) => self.worker.walk::<true, false, false>(&q)?,
            Some((false, true)) => self.worker.walk::<true, false, true>(&q)?,
            Some((true, false)) => self.worker.walk::<true, true, false>(&q)?,
            Some((true, true)) => self.worker.walk::<true, true, true>(&q)?,
        }
        let split = Instant::now();
        let neighbors = self.worker.rerank(&q)?;
        Ok(ProfiledQuery {
            neighbors,
            traversal: split - start,
            rerank: split.elapsed(),
        })
    }
}

// CCNews layout experiment only. Keep the native u64 CSR and explicit seeds,
// but use the importer's existing mmap to translate shortlist IDs in rerank.
// These private fixtures are never published as native indexes.
impl GlobalIndex {
    #[doc(hidden)]
    pub fn benchmark_layout(root: &Path, options: OpenOptions) -> io::Result<Self> {
        let mut index = Self::open(root, options)?;
        require(
            index.info.routing_rows > 0 && index.info.rows < i32::MAX as usize,
            "expected CCNews layout",
        )?;
        if index.info.files.contains("original.i32") {
            index.original = OriginalIds::Tree(index.info.map(
                &root.join("index"),
                "original.i32",
                index.info.rows,
                options.verify,
            )?);
        }
        Ok(index)
    }
}

impl Searcher<'_> {
    /// Counts and logical candidate order for an untimed pass.
    #[doc(hidden)]
    pub fn benchmark_walk(&self) -> (usize, impl Iterator<Item = (f32, usize)> + '_) {
        let visited = if self.uses_dense_visited() {
            self.dense_count
        } else {
            self.sparse.len()
        };
        let logical = &self.index.original;
        (
            visited,
            self.candidates
                .iter()
                .map(move |&(d, p)| (d, logical.get(p))),
        )
    }
}
