//! macOS adapter for DiskANN's aligned sectors. Its stock reader copies the
//! whole file into a Vec. Keep that mode for validation and a RAM reference.
use diskann::ANNResult;
use diskann_disk::search::provider::aligned_file_reader::{
    A1, AlignedRead, StorageProviderAlignedFileReader,
    traits::{AlignedFileReader, AlignedReaderFactory},
};
use diskann_providers::storage::FileStorageProvider;
use rayon::prelude::*;
use std::{fs::File, os::unix::fs::FileExt, sync::Arc};

pub enum Source {
    Budget(crate::budget::Cache),
    Stock(String),
    Mapped(memmap2::Mmap),
    Positioned(File, Option<rayon::ThreadPool>),
}

pub struct Factory(Arc<Source>);

impl Factory {
    pub fn limited(cache: crate::budget::Cache) -> Self {
        Self(Arc::new(Source::Budget(cache)))
    }
    pub fn open(path: String, mode: &str) -> anyhow::Result<Self> {
        let source = match mode {
            "stock" => Source::Stock(path),
            // SAFETY: each run has an immutable, completed index. Temporary
            // files are removed only after the child process exits.
            "mmap" => Source::Mapped(unsafe { memmap2::Mmap::map(&File::open(path)?)? }),
            "pread" => Source::Positioned(File::open(path)?, None),
            "depth4" => Source::Positioned(
                File::open(path)?,
                Some(rayon::ThreadPoolBuilder::new().num_threads(4).build()?),
            ),
            _ => anyhow::bail!("unknown DiskANN reader"),
        };
        Ok(Self(Arc::new(source)))
    }
}

pub struct Reader(Arc<Source>, Option<StorageProviderAlignedFileReader>);

impl AlignedReaderFactory for Factory {
    type AlignedReaderType = Reader;
    fn build(&self) -> ANNResult<Reader> {
        let stock = if let Source::Stock(path) = self.0.as_ref() {
            Some(StorageProviderAlignedFileReader::new(
                &FileStorageProvider,
                path,
            )?)
        } else {
            None
        };
        Ok(Reader(self.0.clone(), stock))
    }
}

impl AlignedFileReader for Reader {
    type Alignment = A1;
    fn read(&mut self, reads: &mut [AlignedRead<u8, A1>]) -> ANNResult<()> {
        match self.0.as_ref() {
            Source::Budget(cache) => cache.sectors(reads)?,
            Source::Stock(_) => return self.1.as_mut().unwrap().read(reads),
            Source::Mapped(map) => {
                for r in reads {
                    let offset = r.offset() as usize;
                    let buf = r.aligned_buf_mut();
                    buf.copy_from_slice(&map[offset..offset + buf.len()]);
                }
            }
            Source::Positioned(file, pool) => {
                let one = |r: &mut AlignedRead<u8, A1>| {
                    let offset = r.offset();
                    file.read_exact_at(r.aligned_buf_mut(), offset)
                };
                if let Some(pool) = pool
                    && reads.len() > 1
                {
                    pool.install(|| reads.par_iter_mut().try_for_each(one))?;
                } else {
                    reads.iter_mut().try_for_each(one)?;
                }
            }
        }
        Ok(())
    }
}
