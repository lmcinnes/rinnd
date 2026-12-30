//! Benchmark-only transport under the ordinary traversal and exact scoring.
use super::*;

pub trait BenchmarkReader: Send + Sync {
    /// Fill consecutive fixed-width records in the given physical ID order.
    fn read(&mut self, ids: &[usize], out: &mut [u8]) -> io::Result<()>;
}

pub(super) struct Batch {
    reader: Box<dyn BenchmarkReader>,
    buffer: Vec<u8>,
    stride: usize,
}

impl Batch {
    pub(super) fn score(
        &mut self,
        ids: &[usize],
        codes: &CodeAccess,
        query: &Query,
    ) -> io::Result<[f32; BLOCK]> {
        let mut scores = [0.; BLOCK];
        if !ids.is_empty() {
            let bytes = &mut self.buffer[..ids.len() * self.stride];
            self.reader.read(ids, bytes)?;
            codes.benchmark_scores(query, bytes, &mut scores[..ids.len()]);
        }
        Ok(scores)
    }
}

impl Searcher<'_> {
    /// Only for the native cosine CCNews index. None keeps the resident codes.
    #[doc(hidden)]
    pub fn benchmark_readers(
        &mut self,
        codes: Option<Box<dyn BenchmarkReader>>,
        rows: Box<dyn BenchmarkReader>,
    ) -> io::Result<()> {
        let info = self.index.info();
        require(
            info.unit_cosine && info.metric == Metric::Cosine && self.reranker.is_some(),
            "expected a standalone unit cosine index",
        )?;
        self.code_reader = codes.map(|reader| Batch {
            reader,
            buffer: vec![0; BLOCK * info.code_stride],
            stride: info.code_stride,
        });
        self.reranker = Some(Reranker::Benchmark {
            reader: rows,
            dim: info.dim,
            buffer: vec![0.; self.rw * info.dim],
        });
        Ok(())
    }
}
