//! Stream ordered blocks into an immutable, replayable local row source.
//! A retry replays the input against the existing bytes before appending.
//! Only a synced payload with a committed manifest can be opened.
use crate::{invalid, require, storage, PartitionSource};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const FORMAT: &str = "rinnd-rows-v1-le";
const SOURCE: &str = "source.json";
const ROWS: &str = "rows.f32";
const MANIFEST: &str = "manifest.json";
const NEXT: &str = ".rows.next";
const LOCK: &str = ".rows.lock";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Spec {
    format: String,
    origin: BTreeMap<String, String>,
    dim: usize,
    expected_rows: Option<usize>,
}

impl Spec {
    fn validate(&self) -> io::Result<()> {
        require(
            cfg!(all(target_endian = "little", target_pointer_width = "64"))
                && self.format == FORMAT
                && !self.origin.is_empty()
                && (1..=65536).contains(&self.dim),
            "invalid row source specification",
        )?;
        if let Some(n) = self.expected_rows {
            self.bytes(n)?;
        }
        Ok(())
    }

    fn bytes(&self, n: usize) -> io::Result<u64> {
        require(
            n > 0 && n <= isize::MAX as usize / (4 * self.dim),
            "invalid row count or size",
        )?;
        Ok((n * self.dim * 4) as u64)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Manifest {
    source: Spec,
    rows: usize,
    data_sha256: String,
}

fn publish<T: Serialize>(dir: &Path, name: &str, state: &T) -> io::Result<()> {
    let raw = serde_json::to_vec(state)?;
    let bytes = serde_json::to_vec(&(state, crc32fast::hash(&raw)))?;
    require(bytes.len() <= 1 << 20, "row source metadata too large")?;
    storage::write_file(dir, NEXT, &bytes)?;
    fs::rename(dir.join(NEXT), dir.join(name))?;
    storage::sync_dir(dir)
}

fn load<T: serde::de::DeserializeOwned + Serialize>(dir: &Path, name: &str) -> io::Result<T> {
    let path = dir.join(name);
    storage::regular(&path)?;
    let (state, crc): (T, u32) = serde_json::from_slice(&storage::metadata(&path)?)?;
    require(
        crc == crc32fast::hash(&serde_json::to_vec(&state)?),
        "row source metadata checksum mismatch",
    )?;
    Ok(state)
}

pub(crate) fn digest_hex(hash: Sha256) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(result, "{byte:02x}").unwrap();
    }
    result
}

/// A frozen snapshot of ordered, unnormalized little-endian FP32 rows.
/// Its bytes must be kept immutable while any build uses it.
#[derive(Clone, Debug)]
pub struct StagedRows {
    root: PathBuf,
    state: Manifest,
}

impl StagedRows {
    /// Reopen without the original storage backend. Check the full payload
    /// on open. Builds also check the digest during their validation pass.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let root = path.as_ref().canonicalize()?;
        let state: Manifest = load(&root, MANIFEST)?;
        let snapshot = Self { root, state };
        let mut file = snapshot.file()?;
        let mut buf = vec![0; 1 << 20];
        let mut hash = Sha256::new();
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        require(
            digest_hex(hash) == snapshot.data_sha256(),
            "staged row digest mismatch",
        )?;
        Ok(snapshot)
    }

    pub fn rows(&self) -> usize {
        self.state.rows
    }
    pub fn dim(&self) -> usize {
        self.state.source.dim
    }
    pub fn data_sha256(&self) -> &str {
        &self.state.data_sha256
    }
    pub fn origin(&self) -> &BTreeMap<String, String> {
        &self.state.source.origin
    }
    pub fn path(&self) -> PathBuf {
        self.root.join(ROWS)
    }
    pub fn source(&self) -> PartitionSource<'_> {
        PartitionSource::Staged(self)
    }

    pub(crate) fn file(&self) -> io::Result<File> {
        let spec = &self.state.source;
        spec.validate()?;
        require(
            load::<Manifest>(&self.root, MANIFEST)? == self.state
                && load::<Spec>(&self.root, SOURCE)? == *spec
                && spec.expected_rows.is_none_or(|n| n == self.rows()),
            "staged row identity changed",
        )?;
        storage::regular(&self.path())?;
        let f = File::open(self.path())?;
        require(
            f.metadata()?.len() == spec.bytes(self.rows())?,
            "incorrect staged row length",
        )?;
        Ok(f)
    }
}

/// Ingest FP32 blocks in original row order. Use a private output directory.
/// Retry from the first input row, even with a different block size.
pub struct RowStager {
    root: PathBuf,
    spec: Spec,
    file: BufWriter<File>,
    // Release after dropping the buffered file, including on interrupted writes.
    _lock: File,
    previous: Option<Manifest>,
    prefix: u64,
    scratch: Vec<u8>,
    hash: Sha256,
    rows: usize,
    failed: bool,
}

impl RowStager {
    pub fn new(
        output: impl AsRef<Path>,
        dim: usize,
        expected_rows: Option<usize>,
        origin: BTreeMap<String, String>,
    ) -> io::Result<Self> {
        let spec = Spec {
            format: FORMAT.into(),
            dim,
            expected_rows,
            origin,
        };
        spec.validate()?;
        let lock = storage::lock_output(output.as_ref(), LOCK)?;
        let root = output.as_ref().canonicalize()?;
        let path = root.join(ROWS);
        storage::regular(&path)?;
        let published = root.join(MANIFEST).try_exists()?;
        if root.join(SOURCE).try_exists()? {
            require(
                load::<Spec>(&root, SOURCE)? == spec,
                "row source identity changed",
            )?;
        } else {
            require(
                !published && !path.try_exists()?,
                "missing row source identity",
            )?;
            publish(&root, SOURCE, &spec)?;
        }
        let previous = published
            .then(|| load::<Manifest>(&root, MANIFEST))
            .transpose()?;
        let file = OpenOptions::new()
            .read(true)
            .write(!published)
            .create(!published)
            .open(path)?;
        let prefix = file.metadata()?.len();
        if let Some(saved) = &previous {
            require(
                saved.source == spec && spec.bytes(saved.rows)? == prefix,
                "invalid staged row manifest or length",
            )?;
        }
        Ok(Self {
            root,
            spec,
            _lock: lock,
            file: BufWriter::with_capacity(256 << 10, file),
            previous,
            prefix,
            scratch: vec![0; 256 << 10],
            hash: Sha256::new(),
            rows: 0,
            failed: false,
        })
    }

    /// Reject partial, nonfinite or reordered data before publishing. A
    /// failed writer must be dropped before retrying from the beginning.
    pub fn append(&mut self, values: &[f32]) -> io::Result<()> {
        require(!self.failed, "staging already failed")?;
        self.failed = true;
        require(
            values.len().is_multiple_of(self.spec.dim) && !values.is_empty(),
            "expected whole FP32 rows",
        )?;
        let rows = self
            .rows
            .checked_add(values.len() / self.spec.dim)
            .ok_or_else(|| invalid("row count overflow"))?;
        self.spec.bytes(rows)?;
        require(
            self.spec.expected_rows.is_none_or(|n| rows <= n),
            "too many source rows",
        )?;
        require(
            values.iter().all(|v| v.is_finite()),
            "nonfinite source vector",
        )?;
        let mut bytes: &[u8] = bytemuck::cast_slice(values);
        self.hash.update(bytes);
        // Read and compare even a partially written final row. No truncation
        // or overwriting is needed, and the source need not support seeks.
        while self.prefix > 0 && !bytes.is_empty() {
            let n = bytes
                .len()
                .min(self.scratch.len())
                .min(self.prefix as usize);
            self.file.get_mut().read_exact(&mut self.scratch[..n])?;
            require(
                self.scratch[..n] == bytes[..n],
                "source rows changed or staged data damaged",
            )?;
            self.prefix -= n as u64;
            bytes = &bytes[n..];
        }
        if !bytes.is_empty() {
            require(self.previous.is_none(), "source grew after publication")?;
            self.file.write_all(bytes)?;
        }
        self.rows = rows;
        self.failed = false;
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<StagedRows> {
        require(
            !self.failed
                && self.prefix == 0
                && self.spec.expected_rows.is_none_or(|n| n == self.rows),
            "incomplete row source",
        )?;
        let bytes = self.spec.bytes(self.rows)?;
        self.file.flush()?;
        require(
            self.file.get_ref().metadata()?.len() == bytes,
            "incorrect staged row length",
        )?;
        let state = Manifest {
            source: self.spec,
            rows: self.rows,
            data_sha256: digest_hex(self.hash),
        };
        if let Some(previous) = self.previous {
            require(previous == state, "staged row digest mismatch")?;
        } else {
            self.file.get_ref().sync_all()?;
            publish(&self.root, MANIFEST, &state)?;
        }
        Ok(StagedRows {
            root: self.root,
            state,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::Rows;
    use crate::Metric;

    fn writer(path: &Path) -> io::Result<RowStager> {
        RowStager::new(
            path,
            2,
            Some(4),
            BTreeMap::from([("version".into(), "a".into())]),
        )
    }

    #[test]
    fn resume_partial_row_then_gather_and_check_digest() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let values = [1., 2., 3., 4., 5., 6., 7., 8.];
        {
            let mut partial = writer(root)?;
            assert!(writer(root).is_err());
            partial.append(&values[..4])?;
        }
        assert!(StagedRows::open(root).is_err());
        OpenOptions::new()
            .append(true)
            .open(root.join(ROWS))?
            .write_all(&bytemuck::cast_slice::<f32, u8>(&values[4..])[..3])?;
        assert!(writer(root)?.append(&values[4..]).is_err());
        let mut retry = writer(root)?;
        retry.append(&values[..2])?;
        retry.append(&values[2..])?;
        let staged = retry.finish()?;
        let reopened = StagedRows::open(root)?;
        let rows = Rows::open(reopened.source(), Metric::SquaredEuclidean)?;
        assert_eq!(rows.validate(3)?, staged.data_sha256());
        let mut out = [0.; 8];
        rows.gather(&[2, 0, 3, 2], &mut out)?;
        assert_eq!(out, [5., 6., 1., 2., 7., 8., 5., 6.]);
        assert_eq!(rows.load_sorted(&[0, 2, 3])?, [1., 2., 5., 6., 7., 8.]);
        let mut replay = writer(root)?;
        replay.append(&values)?;
        assert_eq!(replay.finish()?.data_sha256(), staged.data_sha256());
        assert!(writer(root)?.append(&values[2..]).is_err());
        Ok(())
    }

    #[test]
    fn bad_sources_never_commit() -> io::Result<()> {
        for bad in [&[1.][..], &[1., f32::INFINITY], &[0.; 10]] {
            let temp = tempfile::tempdir()?;
            let mut pending = writer(temp.path())?;
            assert!(pending.append(bad).is_err());
            assert!(pending.finish().is_err());
            assert!(StagedRows::open(temp.path()).is_err());
        }
        let temp = tempfile::tempdir()?;
        let mut pending = writer(temp.path())?;
        pending.append(&[0.; 6])?;
        assert!(pending.finish().is_err());
        assert!(StagedRows::open(temp.path()).is_err());
        Ok(())
    }
}
