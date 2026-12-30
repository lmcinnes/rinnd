//! The manifest describes one immutable generation. Component names are fixed
//! by the format, never supplied by an untrusted path in the manifest.

use crate::{check_shape, invalid, require, Metric, Quantization};
use bytemuck::Pod;
use memmap2::{Mmap, MmapMut};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::ops::Deref;
use std::path::Path;

pub(crate) const ROW_ALIGNMENT: usize = 65536;
pub(crate) const NATIVE: &str = "rinnd-ooc-v2-le";
// An older reader must reject a reordered index instead of returning physical IDs.
pub(crate) const CHAIN: &str = "rinnd-ooc-v3-le";
pub(crate) const FORMAT: &str = "rinnd-ooc-v1-le";

/// Search files to warm before open returns. Paged neighbors use the
/// index's own cache. Mapped files use the OS page cache.
/// Global indexes also include routing and ID translation. Routed indexes
/// target the graph and scalar table groups only. FP32 rows are excluded.
/// Retained pages do not count against the query workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Prewarm {
    /// Keep the ordinary lazy opening behavior.
    #[default]
    None,
    /// CSR offsets and neighbors.
    Graph,
    /// Quantized codes and optional norms.
    Codes,
    /// Both graph and codes.
    All,
    /// Long-lived reader. Warm both groups only if the complete search
    /// footprint fits this page-cache allowance. Skip resident ranges.
    Service { cache_bytes: u64 },
}

impl Prewarm {
    // Children, seeds and affine parameters are always scanned for integrity.
    // Explicitly select the remaining search files, never the FP32 payload.
    fn includes(self, name: &str) -> bool {
        match name {
            "indptr.u64" | "neighbors.u32" | "neighbors.u64" => {
                matches!(self, Self::Graph | Self::All | Self::Service { .. })
            }
            "codes.u8" | "norms.f32" => {
                matches!(self, Self::Codes | Self::All | Self::Service { .. })
            }
            "planes.f32" | "bias.f32" | "original.i32" | "original.u64" => self != Self::None,
            _ => false,
        }
    }
}

/// Outcome of the synchronous work done by this particular open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewarmStatus {
    Lazy,
    OverBudget,
    AlreadyWarm,
    Prewarmed,
    /// Verification reads all components instead of a separate warm-up.
    Verified,
    /// The OS could not report residency. Unprobed ranges were left lazy.
    ProbeUnavailable,
}

#[derive(Clone, Copy, Debug)]
pub struct PrewarmReport {
    pub status: PrewarmStatus,
    /// Combined prewarm footprint, rounded up independently per file.
    pub required_cache_bytes: u64,
    /// Explicit prewarm reads only. Excludes validation, verification and OS readahead.
    pub read_bytes: u64,
}

pub(crate) fn page_size() -> io::Result<usize> {
    #[cfg(unix)]
    // SAFETY: sysconf takes no pointer arguments.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    #[cfg(windows)]
    let page: usize = 4096;
    require(
        page.is_power_of_two() && (4096..=ROW_ALIGNMENT).contains(&page),
        "unsupported page size",
    )?;
    Ok(page)
}

const PROBE_PAGES: usize = 1024;

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn resident(chunk: &[u8], page: usize) -> Option<bool> {
    let mut flags = [0u8; PROBE_PAGES];
    let count = chunk.len().div_ceil(page);
    // SAFETY: chunks begin on page boundaries of a live, immutable mapping.
    // mincore writes one byte per page and does not modify the mapping.
    let flags = &mut flags[..count];
    let rc = unsafe {
        libc::mincore(
            chunk.as_ptr().cast_mut().cast(),
            chunk.len(),
            flags.as_mut_ptr().cast(),
        )
    };
    (rc == 0).then(|| flags.iter().all(|x| x & 1 != 0))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn resident(_: &[u8], _: usize) -> Option<bool> {
    None
}

/// One bounded read buffer shared by the mappings during open. Use the same
/// checked descriptor as the mapping. Verification already reads entire files.
pub(crate) struct SearchFiles<'a> {
    dir: &'a Path,
    info: &'a IndexInfo,
    verify: bool,
    pub(crate) warmer: Warmer,
}

impl<'a> SearchFiles<'a> {
    pub(crate) fn new(
        dir: &'a Path,
        info: &'a IndexInfo,
        options: crate::OpenOptions,
        paged_capacity: Option<usize>,
    ) -> io::Result<Self> {
        let page = page_size()? as u64;
        let mut bytes = info.search_bytes(page)?;
        if let Some(capacity) = paged_capacity {
            let edges = (info.edges as u64 * 8).next_multiple_of(page);
            bytes = bytes
                .checked_sub(edges)
                .ok_or_else(|| invalid("missing wide graph"))?
                + capacity as u64;
        }
        Ok(Self {
            dir,
            info,
            verify: options.verify,
            warmer: Warmer::new(options, bytes)?,
        })
    }

    pub(crate) fn map<T: Pod>(&mut self, name: &str, count: usize) -> io::Result<Mapped<T>> {
        let (map, file) = self
            .info
            .files
            .map_file(self.dir, name, count, self.verify)?;
        if self.warmer.mode.includes(name) {
            self.warmer.warm(&file, &map.map)?;
        }
        Ok(map)
    }
}

/// Synchronous, bounded prewarming shared by global and routed readers.
pub(crate) struct Warmer {
    mode: Prewarm,
    page: usize,
    buffer_size: usize,
    buffer: Vec<u8>,
    pub(crate) report: PrewarmReport,
}

impl Warmer {
    pub(crate) fn new(options: crate::OpenOptions, required_cache_bytes: u64) -> io::Result<Self> {
        let page = page_size()?;
        let (mode, status) = match options.prewarm {
            _ if options.verify => (Prewarm::None, PrewarmStatus::Verified),
            Prewarm::None => (Prewarm::None, PrewarmStatus::Lazy),
            Prewarm::Service { cache_bytes } if cache_bytes < required_cache_bytes => {
                (Prewarm::None, PrewarmStatus::OverBudget)
            }
            mode => (mode, PrewarmStatus::AlreadyWarm),
        };
        Ok(Self {
            mode,
            page,
            buffer_size: options.memory_budget_bytes.min(1 << 20),
            buffer: Vec::new(),
            report: PrewarmReport {
                status,
                required_cache_bytes,
                read_bytes: 0,
            },
        })
    }

    pub(crate) fn active(&self) -> bool {
        self.mode != Prewarm::None
    }

    pub(crate) fn warm_graph_cache(
        &mut self,
        prefill: impl FnOnce() -> io::Result<u64>,
    ) -> io::Result<()> {
        if self.mode.includes("neighbors.u64") {
            let bytes = prefill()?;
            if bytes > 0 {
                self.report.read_bytes += bytes;
                self.report.status = PrewarmStatus::Prewarmed;
            }
        }
        Ok(())
    }

    pub(crate) fn warm_path(&mut self, path: &Path, len: u64) -> io::Result<()> {
        if !self.active() {
            return Ok(());
        }
        regular(path)?;
        let file = File::open(path)?;
        require(file.metadata()?.len() == len, "invalid prewarm file length")?;
        self.warm(&file, &read_only(&file)?)
    }

    fn warm(&mut self, file: &File, map: &[u8]) -> io::Result<()> {
        let service = matches!(self.mode, Prewarm::Service { .. });
        let window = self.page * PROBE_PAGES;
        for (i, chunk) in map.chunks(window).enumerate() {
            if service {
                match resident(chunk, self.page) {
                    Some(true) => continue,
                    Some(false) => (),
                    None => {
                        self.report.status = PrewarmStatus::ProbeUnavailable;
                        self.mode = Prewarm::None;
                        break;
                    }
                }
            }
            self.buffer.resize(self.buffer_size, 0);
            let mut offset = 0;
            while offset < chunk.len() {
                let n = (chunk.len() - offset).min(self.buffer.len());
                read_at(file, &mut self.buffer[..n], (i * window + offset) as u64)?;
                offset += n;
            }
            self.report.read_bytes += chunk.len() as u64;
            self.report.status = PrewarmStatus::Prewarmed;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Component {
    bytes: u64,
    crc32: u32,
}

/// Shape, search representation and provenance of one immutable index.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexInfo {
    pub(crate) format: String,
    pub rows: usize,
    pub dim: usize,
    pub neighbors: usize,
    pub edges: usize,
    pub tree_nodes: usize,
    /// Number of explicit seeds in native indexes. V1 uses implicit leaf ranges.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub routing_rows: usize,
    pub quantization: Quantization,
    pub code_stride: usize,
    pub metric: Metric,
    pub unit_cosine: bool,
    pub source_graph: String,
    pub source_metric: Metric,
    pub data_digest: Option<String>,
    pub(crate) min_distance: f32,
    pub(crate) files: Components,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Components(BTreeMap<String, Component>);

fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl Components {
    pub(crate) fn sizes(&self) -> impl Iterator<Item = (&str, u64)> {
        self.0.iter().map(|(name, c)| (name.as_str(), c.bytes))
    }

    fn component(&self, dir: &Path, name: &str, bytes: usize) -> io::Result<(File, u32)> {
        let spec = self
            .0
            .get(name)
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        let file = File::open(dir.join(name))?;
        if spec.bytes != bytes as u64 || file.metadata()?.len() != spec.bytes {
            return Err(invalid(format!("wrong length for {name}")));
        }
        Ok((file, spec.crc32))
    }

    pub(crate) fn map<T: Pod>(
        &self,
        dir: &Path,
        name: &str,
        count: usize,
        verify: bool,
    ) -> io::Result<Mapped<T>> {
        self.map_file(dir, name, count, verify).map(|(map, _)| map)
    }

    fn map_file<T: Pod>(
        &self,
        dir: &Path,
        name: &str,
        count: usize,
        verify: bool,
    ) -> io::Result<(Mapped<T>, File)> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("file size overflow"))?;
        let (file, crc) = self.component(dir, name, bytes)?;
        let map = Mapped::checked(read_only(&file)?, 0, count)?;
        if verify && crc32fast::hash(&map.map) != crc {
            return Err(invalid(format!("checksum mismatch for {name}")));
        }
        Ok((map, file))
    }

    pub(crate) fn remove(&mut self, name: &str) {
        self.0.remove(name);
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    pub(crate) fn verify(&self, dir: &Path) -> io::Result<()> {
        for (name, component) in &self.0 {
            require(
                Path::new(name)
                    .file_name()
                    .is_some_and(|n| n == name.as_str()),
                "invalid index component",
            )?;
            verify(&dir.join(name), component.bytes, component.crc32, false)?;
        }
        Ok(())
    }
}

impl IndexInfo {
    /// Physical order. Imported PyNNDescent indexes use implicit tree order.
    pub fn row_order(&self) -> &'static str {
        match self.format.as_str() {
            CHAIN => "neighbor_chain",
            NATIVE => "original",
            _ => "tree",
        }
    }

    /// Search file bytes mapped by the default reader. Subtract the size of
    /// neighbors.u64 for paged search. Add `row_bytes()` with `mmap_rows`.
    pub fn mapped_bytes(&self) -> u64 {
        self.search_bytes(1).unwrap_or(u64::MAX)
    }

    fn search_bytes(&self, alignment: u64) -> io::Result<u64> {
        self.files
            .0
            .iter()
            .filter(|(name, _)| *name != "rows.f32")
            .try_fold(0u64, |total, (_, c)| {
                total.checked_add(c.bytes.checked_next_multiple_of(alignment)?)
            })
            .ok_or_else(|| invalid("search file size overflow"))
    }

    pub fn row_bytes(&self) -> u64 {
        self.files.0.get("rows.f32").map_or(0, |file| file.bytes)
    }

    pub(crate) fn publish(&self, dir: &Path) -> io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        for (name, data) in [
            ("manifest.json", &bytes[..]),
            ("manifest.crc32", &crc32fast::hash(&bytes).to_le_bytes()),
        ] {
            let mut f = File::create_new(dir.join(name))?;
            f.write_all(data)?;
            f.sync_all()?;
        }
        sync_dir(dir)
    }

    pub(crate) fn load(dir: &Path) -> io::Result<Self> {
        Self::load_expected(dir, None)
    }

    pub(crate) fn load_expected(dir: &Path, expected: Option<u32>) -> io::Result<Self> {
        let bytes = metadata(&dir.join("manifest.json"))?;
        let crc = crc32fast::hash(&bytes);
        require(
            expected.is_none_or(|value| value == crc),
            "wrong shard manifest checksum",
        )?;
        require(
            metadata(&dir.join("manifest.crc32"))? == crc.to_le_bytes(),
            "manifest checksum mismatch",
        )?;
        let info: Self = serde_json::from_slice(&bytes)?;
        require(
            (info.format == CHAIN) == info.files.contains("original.u64"),
            "inconsistent native row order",
        )?;
        let seeds = if matches!(info.format.as_str(), NATIVE | CHAIN) {
            crate::check_native_shape(info.rows, info.dim, info.neighbors)?;
            require(
                (1..=info.rows.min(i32::MAX as usize - 1)).contains(&info.routing_rows),
                "invalid routing sample",
            )?;
            info.routing_rows
        } else {
            require(
                info.format == FORMAT && info.routing_rows == 0,
                "unsupported rinnd-ooc format",
            )?;
            check_shape(info.rows, info.dim, info.neighbors)?;
            info.rows
        };
        require(
            info.tree_nodes > 0
                && info.tree_nodes <= 2 * seeds
                && info.edges > 0
                && info.edges <= 2 * info.rows * info.neighbors
                && info.code_stride == info.quantization.stride(info.dim)
                && info.quantization.parts().is_none_or(|m| m <= info.dim)
                && info.min_distance.is_finite()
                && info.min_distance >= 0.
                && (!info.unit_cosine || info.metric == Metric::Cosine),
            "invalid index metadata",
        )?;
        Ok(info)
    }

    pub(crate) fn map<T: Pod>(
        &self,
        dir: &Path,
        name: &str,
        count: usize,
        verify: bool,
    ) -> io::Result<Mapped<T>> {
        self.files.map(dir, name, count, verify)
    }

    pub(crate) fn rows_file(&self, dir: &Path, verify: bool) -> io::Result<File> {
        let bytes = (self.rows * self.dim * 4).next_multiple_of(ROW_ALIGNMENT);
        self.checked_file(dir, "rows.f32", bytes, verify)
    }

    pub(crate) fn checked_file(
        &self,
        dir: &Path,
        name: &str,
        bytes: usize,
        verify: bool,
    ) -> io::Result<File> {
        let (mut f, crc) = self.files.component(dir, name, bytes)?;
        if verify {
            let mut hash = crc32fast::Hasher::new();
            let mut buf = [0; 65536];
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
            }
            if hash.finalize() != crc {
                return Err(invalid(format!("checksum mismatch for {name}")));
            }
        }
        Ok(f)
    }
}

pub(crate) fn regular(path: &Path) -> io::Result<()> {
    match path.symlink_metadata() {
        Ok(meta) => require(meta.is_file(), "expected a regular partition file"),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(crate) fn write_file(dir: &Path, name: &str, data: &[u8]) -> io::Result<u32> {
    let path = dir.join(name);
    regular(&path)?;
    let mut f = File::create(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(crc32fast::hash(data))
}

pub(crate) fn verify_prefix(path: &Path, mut f: &File, bytes: u64, crc: u32) -> io::Result<()> {
    let mut hash = crc32fast::Hasher::new();
    let mut buf = [0u8; 65536];
    let mut left = bytes;
    while left != 0 {
        let n = buf.len().min(left as usize);
        f.read_exact(&mut buf[..n])?;
        hash.update(&buf[..n]);
        left -= n as u64;
    }
    if hash.finalize() != crc {
        return Err(invalid(format!("checksum mismatch for {}", path.display())));
    }
    Ok(())
}

pub(crate) fn lock_output(dir: &Path, lock_name: &str) -> io::Result<File> {
    fs::create_dir_all(dir)?;
    require(!dir.is_symlink(), "expected a private graph directory")?;
    let lock_path = dir.join(lock_name);
    regular(&lock_path)?;
    if !lock_path.try_exists()? {
        require(
            fs::read_dir(dir)?.next().is_none(),
            "expected an empty graph directory",
        )?;
    }
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)?;
    lock.try_lock()
        .map_err(|_| invalid("graph directory is busy"))?;
    Ok(lock)
}

pub(crate) fn verify(path: &Path, bytes: u64, crc: u32, recover: bool) -> io::Result<()> {
    regular(path)?;
    if recover && bytes == 0 && !path.try_exists()? {
        File::create_new(path)?;
    }
    let f = OpenOptions::new().read(true).write(recover).open(path)?;
    let length = f.metadata()?.len();
    if length < bytes || (length != bytes && !recover) {
        return Err(invalid(format!(
            "incorrect file length for {}",
            path.display()
        )));
    }
    verify_prefix(path, &f, bytes, crc)?;
    if length > bytes {
        f.set_len(bytes)?;
    }
    Ok(())
}

pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

pub(crate) fn metadata(path: &Path) -> io::Result<Vec<u8>> {
    require(
        fs::metadata(path)?.len() <= 1 << 20,
        "metadata file too large",
    )?;
    fs::read(path)
}

pub(crate) struct Mapped<T> {
    map: Mmap,
    start: usize,
    marker: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    fn checked(map: Mmap, start: usize, count: usize) -> io::Result<Self> {
        require(
            bytemuck::try_cast_slice::<u8, T>(&map[start..]).is_ok_and(|s| s.len() == count),
            "incorrect component alignment or length",
        )?;
        Ok(Self {
            map,
            start,
            marker: PhantomData,
        })
    }

    pub(crate) fn raw(file: File, count: usize) -> io::Result<Self> {
        Self::checked(read_only(&file)?, 0, count)
    }

    pub(crate) fn npy(path: &Path, shape: &[u64]) -> io::Result<Self>
    where
        T: npyz::AutoSerialize,
    {
        let map = read_only(&File::open(path)?)?;
        let mut data = &map[..];
        // npyz allocates the declared header length before reading. PyNN
        // emits only small primitive headers, even for very large arrays.
        if matches!(data.get(6), Some(2 | 3)) {
            let field = data
                .get(8..12)
                .ok_or_else(|| invalid("truncated NPY header"))?;
            require(
                u32::from_le_bytes(field.try_into().unwrap()) <= 65536,
                "oversized NPY header",
            )?;
        }
        let header = npyz::NpyHeader::from_reader(&mut data)?;
        if header.shape() != shape
            || header.order() != npyz::Order::C
            || header.dtype() != T::default_dtype()
        {
            return Err(invalid(format!(
                "unexpected shape, dtype or order in {}",
                path.display()
            )));
        }
        let start = map.len() - data.len();
        Self::checked(map, start, shape.iter().product::<u64>() as usize)
    }
}

fn read_only(file: &File) -> io::Result<Mmap> {
    require(file.metadata()?.is_file(), "expected a regular file")?;
    // SAFETY: inputs are completed, immutable snapshots. No API in this crate
    // rewrites a generation. The caller must keep external writers away.
    unsafe { Mmap::map(file) }
}

impl<T: Pod> Deref for Mapped<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        bytemuck::cast_slice(&self.map[self.start..])
    }
}

/// Private, file-backed import scratch. It is reclaimed when the map closes.
pub(crate) fn scratch(dir: &Path, bytes: usize) -> io::Result<MmapMut> {
    let file = tempfile::tempfile_in(dir)?;
    // Merely extending a sparse file could turn an out-of-space error
    // during a mapped write into SIGBUS in the calling process.
    reserve(&file, bytes as i64)?;
    file.set_len(bytes as u64)?;
    // SAFETY: the anonymous temporary file is exclusively owned here.
    unsafe { MmapMut::map_mut(&file) }
}

fn reserve(mut file: &File, bytes: i64) -> io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    use std::os::fd::AsRawFd;
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the private file is open for writing, with a positive length.
        let code = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, bytes) };
        if code == 0 {
            return Ok(());
        }
        if code != libc::EOPNOTSUPP && code != libc::ENOSYS {
            return Err(io::Error::from_raw_os_error(code));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut request = libc::fstore_t {
            fst_flags: libc::F_ALLOCATEALL,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: bytes,
            fst_bytesalloc: 0,
        };
        // SAFETY: F_PREALLOCATE takes a mutable fstore_t for the call.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut request) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if !matches!(err.raw_os_error(), Some(libc::ENOTSUP | libc::EINVAL)) {
            return Err(err);
        }
    }
    // Filesystems without a reservation operation still get a checked write.
    io::copy(&mut io::repeat(0).take(bytes as u64), &mut file)?;
    file.sync_data()
}

pub(crate) struct Writer {
    file: BufWriter<File>,
    name: &'static str,
    crc: crc32fast::Hasher,
}

impl Writer {
    pub fn new(dir: &Path, name: &'static str) -> io::Result<Self> {
        let file = BufWriter::with_capacity(256 * 1024, File::create_new(dir.join(name))?);
        Ok(Self {
            file,
            name,
            crc: crc32fast::Hasher::new(),
        })
    }

    pub fn append<T: Pod>(&mut self, values: &[T]) -> io::Result<()> {
        let data = bytemuck::cast_slice(values);
        self.file.write_all(data)?;
        self.crc.update(data);
        Ok(())
    }

    pub fn finish(self, files: &mut Components) -> io::Result<()> {
        let name = self.name;
        let (bytes, crc32) = self.finish_checked()?;
        files.0.insert(name.into(), Component { bytes, crc32 });
        Ok(())
    }

    pub fn finish_checked(mut self) -> io::Result<(u64, u32)> {
        self.file.flush()?;
        let file = self.file.get_ref();
        file.sync_all()?;
        Ok((file.metadata()?.len(), self.crc.finalize()))
    }
}

pub(crate) fn write<T: Pod>(
    dir: &Path,
    files: &mut Components,
    name: &'static str,
    data: &[T],
) -> io::Result<()> {
    let mut out = Writer::new(dir, name)?;
    out.append(data)?;
    out.finish(files)
}

#[cfg(unix)]
pub(crate) fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
pub(crate) fn read_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prewarm_selects_only_unverified_search_payloads() {
        for mode in [
            Prewarm::None,
            Prewarm::Graph,
            Prewarm::Codes,
            Prewarm::All,
            Prewarm::Service {
                cache_bytes: u64::MAX,
            },
        ] {
            for name in ["rows.f32", "seeds.u64", "children.i32", "affine.f32"] {
                assert!(!mode.includes(name));
            }
            for name in ["planes.f32", "bias.f32", "original.i32", "original.u64"] {
                assert_eq!(mode.includes(name), mode != Prewarm::None);
            }
            for name in ["indptr.u64", "neighbors.u32", "neighbors.u64"] {
                assert_eq!(
                    mode.includes(name),
                    matches!(
                        mode,
                        Prewarm::Graph | Prewarm::All | Prewarm::Service { .. }
                    )
                );
            }
            for name in ["codes.u8", "norms.f32"] {
                assert_eq!(
                    mode.includes(name),
                    matches!(
                        mode,
                        Prewarm::Codes | Prewarm::All | Prewarm::Service { .. }
                    )
                );
            }
        }
    }
}
