//! Phase worker for benchmarks/ooc_shard_layouts.py. Operate only on private,
//! immutable CCNews fixtures. The driver checks file residency and output CRCs.
use bytemuck::{cast_slice, cast_slice_mut};
use memmap2::{Mmap, MmapOptions};
use rinnd_core::NNDescentBuilder;
use rinnd_ooc::{partition, partition_ids_only, PartitionOptions, PartitionSource};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

const N: usize = 495_328;
const DIM: usize = 768;
const STRIDE: usize = DIM * 4;
const CAP: usize = 130_000;

#[cfg(target_os = "macos")]
fn usage() -> [u64; 3] {
    let mut r = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
    let mut peak = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: the two OS calls initialize the specified structures on success.
    unsafe {
        assert_eq!(
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, r.as_mut_ptr().cast()),
            0
        );
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, peak.as_mut_ptr()), 0);
        let r = r.assume_init();
        [
            peak.assume_init().ru_maxrss as u64,
            r.ri_diskio_bytesread,
            r.ri_diskio_byteswritten,
        ]
    }
}

#[cfg(not(target_os = "macos"))]
fn usage() -> [u64; 3] {
    panic!("This benchmark uses macOS file-cache and process instrumentation")
}

#[derive(Deserialize)]
struct Manifest {
    state: State,
}
#[derive(Deserialize)]
struct State {
    format: String,
    rows_written: usize,
    data_sha256: String,
    shards: Vec<Shard>,
}
#[derive(Deserialize)]
struct Shard {
    written: usize,
    ids_crc32: u32,
    vecs_crc32: u32,
}

fn read<T: bytemuck::Pod>(path: &Path, count: usize) -> io::Result<Vec<T>> {
    let mut file = File::open(path)?;
    assert_eq!(file.metadata()?.len(), (count * size_of::<T>()) as u64);
    let mut values = vec![T::zeroed(); count];
    file.read_exact(cast_slice_mut(&mut values))?;
    Ok(values)
}

// All modes return exactly one owned row-major shard in sorted global ID order.
// Neither a mapping nor a list of references alone meets the builder contract.
enum Loader {
    Replicated,
    Mapped(Mmap),
    Windowed(File),
    Buffered(File, Vec<u8>),
}

impl Loader {
    fn open(mode: &str, source: &Path) -> io::Result<Self> {
        if mode == "replicated" {
            return Ok(Self::Replicated);
        }
        let file = File::open(source)?;
        assert_eq!(file.metadata()?.len() as usize, N * STRIDE);
        Ok(match mode {
            // SAFETY: the benchmark driver pins this snapshot for the worker's lifetime.
            "mmap" => Self::Mapped(unsafe { Mmap::map(&file)? }),
            "window" => Self::Windowed(file),
            "buffer" => Self::Buffered(file, vec![0; 256 << 10]),
            _ => panic!("unknown reader"),
        })
    }

    fn load(&mut self, path: &Path, ids: &[i64]) -> io::Result<Vec<f32>> {
        if matches!(self, Self::Replicated) {
            return read(path, ids.len() * DIM);
        }
        let mut rows = vec![0f32; ids.len() * DIM];
        let window = match self {
            Self::Mapped(_) => N,
            Self::Windowed(_) => (16 << 20) / STRIDE,
            Self::Buffered(_, buf) => buf.len() / STRIDE,
            Self::Replicated => unreachable!(),
        };
        // Start a window at the next selected row. Skip gaps between windows
        // and trim the tail to the last requested ID in this batch.
        let (output, _) = rows.as_chunks_mut::<DIM>();
        let mut i = 0;
        while i < ids.len() {
            let lo = ids[i] as usize;
            let end = i + ids[i..].partition_point(|&id| (id as usize) < lo + window);
            let first = lo * STRIDE;
            let stop = (ids[end - 1] as usize + 1) * STRIDE;
            let mapping;
            let tile = match self {
                Self::Mapped(map) => &map[first..stop],
                Self::Windowed(file) => {
                    // SAFETY: snapshot remains immutable and all IDs were range checked.
                    mapping = unsafe {
                        MmapOptions::new()
                            .offset(first as u64)
                            .len(stop - first)
                            .map(&*file)?
                    };
                    &mapping[..]
                }
                Self::Buffered(file, buf) => {
                    use std::io::{Seek, SeekFrom};
                    file.seek(SeekFrom::Start(first as u64))?;
                    file.read_exact(&mut buf[..stop - first])?;
                    &buf[..stop - first]
                }
                Self::Replicated => unreachable!(),
            };
            for (id, dst) in ids[i..end].iter().zip(&mut output[i..end]) {
                let offset = (*id as usize - lo) * STRIDE;
                cast_slice_mut(dst).copy_from_slice(&tile[offset..offset + STRIDE]);
            }
            i = end;
        }
        Ok(rows)
    }
}

fn verify_source(path: &Path, expected: &str) -> io::Result<()> {
    let mut file = File::open(path)?;
    let mut buf = vec![0; 2 << 20];
    let mut digest = Sha256::new();
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    let mut actual = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(actual, "{byte:02x}").unwrap();
    }
    assert_eq!(actual, expected, "source changed since B1");
    Ok(())
}

fn load_all(mode: &str, source: &Path, root: &Path, cold_per_shard: bool) -> io::Result<Value> {
    let start = Instant::now();
    let manifest: Manifest = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let state = manifest.state;
    assert_eq!(state.rows_written, N);
    assert_eq!(state.shards.len(), 16);
    assert_eq!(
        state.format,
        if mode == "replicated" {
            "rinnd-partition-v1-le"
        } else {
            "rinnd-partition-ids-v1-le"
        }
    );
    let (reader, source_check_seconds) = if mode == "verified" {
        let t = Instant::now();
        verify_source(source, &state.data_sha256)?;
        ("mmap", t.elapsed().as_secs_f64())
    } else {
        (mode, 0.0)
    };
    let mut loader = if cold_per_shard {
        None
    } else {
        Some(Loader::open(reader, source)?)
    };
    let mut order: Vec<_> = state.shards.iter().enumerate().collect();
    order.sort_by_key(|(_, s)| std::cmp::Reverse(s.written));
    let mut elapsed = start.elapsed();
    let mut shards = Vec::new();
    for (j, shard) in order {
        let t = Instant::now();
        let base = root.join(format!("shards/c{j:05}"));
        let count = shard.written;
        assert!(count <= CAP);
        let ids: Vec<i64> = read(&base.with_extension("ids.bin"), count)?;
        assert_eq!(crc32fast::hash(cast_slice(&ids)), shard.ids_crc32);
        assert!(ids.windows(2).all(|p| p[0] < p[1]));
        assert!(ids.iter().all(|&id| (0..N as i64).contains(&id)));
        let vecs = base.with_extension("vecs.bin");
        let values = match &mut loader {
            Some(loader) => loader.load(&vecs, &ids)?,
            None => Loader::open(reader, &base.with_extension("source"))?.load(&vecs, &ids)?,
        };
        let load = t.elapsed();
        // The same external correctness check for every loader, outside its timer.
        let crc = crc32fast::hash(cast_slice(&values));
        if mode == "replicated" {
            assert_eq!(crc, shard.vecs_crc32);
        }
        let t = Instant::now();
        let builder = NNDescentBuilder::from_vec(values, count, DIM);
        drop(std::hint::black_box((ids, builder)));
        let duration = load + t.elapsed();
        elapsed += duration;
        shards.push(
            json!({"id":j, "rows":count, "seconds":duration.as_secs_f64(),
            "ids_crc32":shard.ids_crc32, "vectors_crc32":crc}),
        );
    }
    let t = Instant::now();
    drop(loader);
    elapsed += t.elapsed();
    Ok(
        json!({"shards":shards, "data_sha256":state.data_sha256, "seconds":elapsed.as_secs_f64(),
        "source_check_seconds":source_check_seconds}),
    )
}

#[cfg(target_os = "macos")]
fn build(mode: &str, source: &Path, root: &Path, dest: &Path) -> io::Result<Value> {
    use rinnd_ooc::{build_shard_graphs_with_progress, ShardBuildEvent, ShardBuildOptions};
    let input = (mode == "ids").then_some(PartitionSource::Raw {
        path: source,
        dim: DIM,
    });
    let files = if mode == "ids" {
        vec![source.to_owned()]
    } else {
        (0..16)
            .map(|j| root.join(format!("shards/c{j:05}.vecs.bin")))
            .collect()
    };
    // SAFETY: sysconf has no pointer arguments. Page counts are checked
    // by the Python driver against the platform page size.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut previous = Vec::new();
    let mut samples = Vec::new();
    let mut probe = std::time::Duration::ZERO;
    let baseline = usage();
    let start = Instant::now();
    let result = build_shard_graphs_with_progress(
        root,
        dest,
        input,
        ShardBuildOptions {
            threads: 8,
            max_shard_rows: Some(CAP),
            ..Default::default()
        },
        |event| {
            let t = Instant::now();
            let stats = usage();
            let id = match event {
                ShardBuildEvent::Ready => None,
                ShardBuildEvent::Committed(s) => Some(s.id),
            };
            let mut pages = Vec::<libc::c_char>::new();
            for path in &files {
                let file = File::open(path)?;
                if file.metadata()?.len() == 0 {
                    continue;
                }
                // SAFETY: all files are immutable snapshots. mincore only
                // inspects residency, with one output byte per mapped page.
                let view = unsafe { Mmap::map(&file)? };
                let offset = pages.len();
                pages.resize(offset + view.len().div_ceil(page), 0);
                let ok = unsafe {
                    libc::mincore(
                        view.as_ptr().cast(),
                        view.len(),
                        pages[offset..].as_mut_ptr(),
                    )
                };
                if ok != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            let resident = pages.iter().filter(|&&x| x & 1 != 0).count();
            let lost = pages
                .iter()
                .zip(&previous)
                .filter(|(now, old)| **old & 1 != 0 && **now & 1 == 0)
                .count();
            samples.push(
                json!({"id":id,"pages":pages.len(),"resident_pages":resident,
            "lost_pages":lost,"peak_rss":stats[0],"disk_read":stats[1]-baseline[1],
            "disk_written":stats[2]-baseline[2],"seconds":(t-start-probe).as_secs_f64()}),
            );
            eprintln!(
                "{mode} {id:?} {:.2}s {}/{} resident",
                (t - start - probe).as_secs_f64(),
                resident,
                pages.len()
            );
            previous = pages;
            probe += t.elapsed();
            Ok(())
        },
    )?;
    let seconds = (start.elapsed() - probe).as_secs_f64();
    let mut report = serde_json::to_value(result)?;
    report["seconds"] = json!(seconds);
    report["probe_seconds"] = json!(probe.as_secs_f64());
    report["checkpoints"] = json!(samples);
    Ok(report)
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let (phase, mode) = (args[1].as_str(), args[2].as_str());
    let (source, root) = (Path::new(&args[3]), Path::new(&args[4]));
    let before = usage();
    let mut report = match phase {
        "partition" => {
            let input = PartitionSource::Raw {
                path: source,
                dim: DIM,
            };
            let opt = PartitionOptions {
                cap_rows: Some(CAP),
                sample_size: 100_000,
                threads: 8,
                memory_budget_bytes: 64 << 20,
                seed: args[5].parse().unwrap(),
                ..Default::default()
            };
            let t = Instant::now();
            let result = match mode {
                "replicated" => partition(input, root, opt)?,
                "ids" => partition_ids_only(input, root, opt)?,
                _ => panic!("unknown writer"),
            };
            let seconds = t.elapsed().as_secs_f64();
            let mut out = serde_json::to_value(result)?;
            out["seconds"] = json!(seconds);
            out
        }
        #[cfg(target_os = "macos")]
        "graphs" => build(mode, source, root, Path::new(&args[6]))?,
        "load" => load_all(
            mode,
            source,
            root,
            args.get(6).is_some_and(|s| s == "--cold-per-shard"),
        )?,
        _ => panic!("unknown phase"),
    };
    let after = usage();
    report["peak_rss"] = json!(after[0]);
    report["disk_read"] = json!(after[1] - before[1]);
    report["disk_written"] = json!(after[2] - before[2]);
    report["phase"] = json!(phase);
    report["mode"] = json!(mode);
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reader_windows_preserve_rows_across_gaps_and_unaligned_edges() -> io::Result<()> {
        let mut file = tempfile::tempfile()?;
        let rows: Vec<_> = (0..6000 * DIM).map(|i| i as f32).collect();
        file.write_all(cast_slice(&rows))?;
        let ids = [1i64, 2, 85, 86, 5461, 5462, 5999];
        let expected: Vec<_> = ids
            .iter()
            .flat_map(|&id| {
                let start = id as usize * DIM;
                rows[start..start + DIM].iter().copied()
            })
            .collect();
        for mut reader in [
            Loader::Windowed(file.try_clone()?),
            Loader::Buffered(file, vec![0; 256 << 10]),
        ] {
            assert_eq!(reader.load(Path::new(""), &ids)?, expected);
            assert!(reader.load(Path::new(""), &[])?.is_empty());
        }
        Ok(())
    }
}
