use rinnd_core::distance::affine::{
    AffineCodes, AffineKind, AffineQuery, DEFAULT_SQ4_CLIP_QUANTILE,
};
use rinnd_core::distance::{DirectNormalizedCosine, Metric};
use rinnd_core::search::SearchWorkspace;
use rinnd_core::NNDescentBuilder;
use serde_json::json;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;
use std::{fs, io};

#[cfg(feature = "bench-traversal")]
#[path = "layout.rs"]
mod layout;

#[path = "profile.rs"]
mod profile;

const N: usize = 495328;
const DIM: usize = 768;
const K: usize = 10;
const CAL: usize = 300;
const END: usize = 1000;
const REPS: usize = 6;
type Answer = [(i32, f32); K];

fn read<T: bytemuck::Pod>(path: impl AsRef<Path>, count: usize) -> io::Result<Vec<T>> {
    let mut file = File::open(path)?;
    assert_eq!(file.metadata()?.len(), (count * size_of::<T>()) as u64);
    let mut data = vec![T::zeroed(); count];
    file.read_exact(bytemuck::cast_slice_mut(&mut data))?;
    Ok(data)
}

fn usage() -> libc::rusage_info_v2 {
    let mut r = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
    // SAFETY: libproc writes the requested version of this struct on success.
    unsafe {
        assert_eq!(
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, r.as_mut_ptr().cast()),
            0
        );
        r.assume_init()
    }
}

fn high_water() -> i64 {
    let mut r = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage fills the buffer for the current process.
    unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, r.as_mut_ptr()), 0);
        r.assume_init().ru_maxrss
    }
}

fn live_heap() -> usize {
    let mut stats = std::mem::MaybeUninit::<libc::malloc_statistics_t>::uninit();
    // SAFETY: null selects aggregate process malloc statistics.
    unsafe {
        libc::malloc_zone_statistics(std::ptr::null_mut(), stats.as_mut_ptr());
        stats.assume_init().size_in_use
    }
}

#[derive(Clone)]
struct Trial {
    engine: String,
    bits: u32,
    rw: usize,
    eps: f32,
    sweep: usize,
    truth: Vec<[i32; K]>,
}

impl Trial {
    fn pass(
        &self,
        cache: &str,
        depth: usize,
        rep: usize,
        mut query: impl FnMut(usize) -> io::Result<Answer>,
        mut evict: impl FnMut(),
    ) -> io::Result<()> {
        let mut times = Vec::with_capacity(END - CAL);
        let mut results = Vec::with_capacity(END - CAL);
        let before = usage();
        let wall = Instant::now();
        for i in CAL..END {
            evict();
            let t = Instant::now();
            let result = query(i)?;
            times.push(t.elapsed().as_secs_f64() * 1e6);
            results.push(result);
        }
        let seconds = wall.elapsed().as_secs_f64();
        let after = usage();
        let mut ordered = crc32fast::Hasher::new();
        let mut sets = crc32fast::Hasher::new();
        let mut exact = crc32fast::Hasher::new();
        let mut hits = 0;
        for (answer, truth) in results.iter().zip(&self.truth[CAL..]) {
            assert!(answer.windows(2).all(|a| a[0].1 <= a[1].1));
            let mut ids = answer.map(|v| v.0);
            ordered.update(bytemuck::cast_slice(&ids));
            exact.update(bytemuck::cast_slice(&answer.map(|v| v.1)));
            ids.sort_unstable();
            assert!(ids[0] >= 0 && ids[K - 1] < N as i32 && ids.windows(2).all(|a| a[0] < a[1]));
            sets.update(bytemuck::cast_slice(&ids));
            hits += ids.iter().filter(|id| truth.contains(id)).count();
        }
        let n = times.len();
        let mean = times.iter().sum::<f64>() / n as f64;
        let first = times[0];
        let first50 = times[..50].iter().sum::<f64>() / 50.;
        let last50 = times[n - 50..].iter().sum::<f64>() / 50.;
        times.sort_unstable_by(f64::total_cmp);
        let p = |pct: usize| times[(pct * n).div_ceil(100) - 1];
        let disk = after.ri_diskio_bytesread - before.ri_diskio_bytesread;
        let qps = if cache == "cpu_sweep" {
            1e6 / mean
        } else {
            n as f64 / seconds
        };
        println!(
            "{}",
            json!({"stage":"pass","engine":self.engine,"bits":self.bits,"sweep":self.sweep,
            "cache":cache,"depth":depth,"rep":rep,"eps":self.eps,"cw":16,"rw":self.rw,"queries":n,
            "hits":hits,"recall":hits as f64/(K*n) as f64,"ids_crc":ordered.finalize(),
            "sets_crc":sets.finalize(),"scores_crc":exact.finalize(),
            "first_us":first,"first50_us":first50,"last50_us":last50,
            "mean_us":mean,"p50_us":p(50),"p95_us":p(95),"p99_us":p(99),"qps":qps,
            "disk_bytes":disk,"pageins":after.ri_pageins-before.ri_pageins,
            "rss":after.ri_resident_size,"footprint":after.ri_phys_footprint,
            "heap":live_heap(),"peak_rss":high_water()})
        );
        Ok(())
    }
}

fn encode(data: &[f32], bits: u32) -> AffineCodes {
    AffineCodes::encode_bits(
        data,
        DIM,
        AffineKind::Dot,
        bits,
        (bits == 4).then_some(DEFAULT_SQ4_CLIP_QUANTILE),
    )
}

fn ram(dir: &Path, trial: &mut Trial) -> io::Result<()> {
    let queries: Vec<f32> = read(dir.join("queries.f32"), END * DIM)?;
    let data = read::<f32>(dir.join("train.f32"), N * DIM)?;
    let builder = |data, n| {
        NNDescentBuilder::from_vec(data, n, DIM)
            .metric(Metric::Cosine)
            .n_neighbors(30)
            .n_trees(11)
            .random_seed(42)
    };
    let index = if trial.engine == "native" {
        builder(data, N).build_with_distance(DirectNormalizedCosine, None)
    } else {
        // Populate a valid, unprepared builder result with the frozen fixture.
        // Only public fields are replaced. No distance correction or private
        // proxy distances are present for DirectNormalizedCosine.
        let mut x = builder(data[..64 * DIM].to_vec(), 64)
            .build_unprepared_with_distance(DirectNormalizedCosine, None);
        x.n_points = N;
        x.data = data;
        x.neighbor_indices = read(dir.join("graph.i32"), N * 30)?;
        x.neighbor_distances = read(dir.join("graph.f32"), N * 30)?;
        x.neighbor_distances.iter_mut().for_each(|d| *d *= 0.5);
        x.vertex_order = (0..N).collect();
        x.validate(false).unwrap();
        x.prepare();
        assert_eq!(x.search_graph.num_edges(), 4717930);
        x
    };
    index.validate(false).unwrap();
    let codes = encode(&index.data, trial.bits);
    let mut prepared = AffineQuery::default();
    let mut workspace = SearchWorkspace::new(N, K);
    let mut search = |i: usize, epsilon| -> io::Result<Answer> {
        let q = &queries[i * DIM..(i + 1) * DIM];
        codes.prepare_query(q, &mut prepared);
        let (ids, d) = index.query_one_affine_with_workspace(
            q,
            &prepared,
            &codes,
            K,
            16,
            trial.rw,
            epsilon,
            &mut workspace,
        );
        Ok(std::array::from_fn(|j| (ids[j], d[j])))
    };
    // Only the independently built RAM graph needs its own calibration.
    let mut hits;
    for step in 0..=24 {
        if trial.engine == "native" {
            trial.eps = step as f32 / 80.;
        }
        hits = 0;
        for i in 0..CAL {
            hits += search(i, trial.eps)?
                .iter()
                .filter(|v| trial.truth[i].contains(&v.0))
                .count();
        }
        println!(
            "{}",
            json!({"stage":"calibration","engine":trial.engine,"bits":trial.bits,"sweep":trial.sweep,
            "eps":trial.eps,"hits":hits,"edges":index.search_graph.num_edges()})
        );
        if hits >= 2865 {
            break;
        }
        assert!(trial.engine == "native" && step < 24, "calibration failed");
    }
    let mut query = |i| search(i, trial.eps);
    for i in CAL..END {
        std::hint::black_box(query(i)?);
    }
    for rep in 0..REPS {
        trial.pass("warm", 0, rep, &mut query, || {})?;
    }
    // Displace data from CPU caches between RAM requests. This diagnostic
    // has no disk component. Exclude the sweep from all query timings.
    let mut scratch = vec![1u8; 128 << 20];
    let mut evict = || {
        for line in scratch.as_chunks_mut::<64>().0 {
            line[0] = line[0].wrapping_add(1);
        }
        std::hint::black_box(&scratch);
    };
    trial.pass("cpu_sweep", 0, 0, &mut query, &mut evict)
}

pub fn run() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    assert_eq!(
        fs::read_to_string(dir.join("shape.txt"))?.trim(),
        "495328 768 1000 30"
    );
    let bits = args[3].parse().unwrap();
    assert!(matches!(bits, 4 | 8));
    let (rw, eps) = if bits == 4 { (12, 0.10) } else { (10, 0.075) };
    let mut trial = Trial {
        engine: args[2].clone(),
        bits,
        rw,
        eps,
        sweep: args[4].parse().unwrap(),
        truth: read(dir.join("truth.i32"), END)?,
    };
    match trial.engine.as_str() {
        #[cfg(feature = "bench-traversal")]
        "traversal" => prototype::compare(dir, trial),
        "ram" | "native" => ram(dir, &mut trial),
        "prototype" | "paired" | "profile" | "cold_rows" => prototype::compare(dir, trial),
        "start_mmap" | "start_buffered" => profile::startup(dir, trial),
        "tracking" => profile::tracking(dir, trial),
        #[cfg(feature = "bench-traversal")]
        "layout" => layout::plan(Path::new(&args[5]), Path::new(&args[6])),
        #[cfg(feature = "bench-traversal")]
        "ablation" => {
            trial.eps = args[8].parse().unwrap();
            profile::ablation(
                dir,
                trial,
                Path::new(&args[5]),
                &args[6],
                args[7].parse().unwrap(),
            )
        }
        "index" | "native_order" | "prewarm" => {
            trial.eps = args[8].parse().unwrap();
            let prewarm = if trial.engine == "prewarm" {
                use rinnd_ooc::Prewarm;
                match args[9].as_str() {
                    "none" => Prewarm::None,
                    "graph" => Prewarm::Graph,
                    "codes" => Prewarm::Codes,
                    "all" => Prewarm::All,
                    _ => panic!("expected prewarm mode"),
                }
            } else {
                rinnd_ooc::Prewarm::None
            };
            profile::prepared(
                dir,
                trial,
                Path::new(&args[5]),
                &args[6],
                args[7].parse().unwrap(),
                prewarm,
            )
        }
        "ooc" | "direct" => mapped(dir, &trial),
        _ => panic!("expected engine"),
    }
}

// Use the unchanged original example for preparation, traversal, page
// coalescing, reads and scoring. Only run one precision per process.
#[allow(dead_code)]
#[path = "../../../rinnd-core/examples/ooc_rerank/disk.rs"]
mod disk;
#[allow(dead_code, clippy::assertions_on_constants)]
mod prototype {
    include!("../../../rinnd-core/examples/ooc_rerank/bench.rs");

    pub(super) fn compare(dir: &Path, mut case: super::Trial) -> io::Result<()> {
        let paired = case.engine == "paired";
        let profiling = case.engine == "profile" || case.engine == "traversal";
        #[cfg(feature = "bench-traversal")]
        let traversal = case.engine == "traversal";
        let cold_rows = case.engine == "cold_rows";
        case.engine = "prototype".into();
        let (index, data) = Index::load(dir)?;
        let codes = super::encode(&data, case.bits);
        let mut search = Search {
            index: &index,
            codes: &codes,
            bits: case.bits,
            workspace: SearchWorkspace::new(index.original.len(), K),
            prepared: AffineQuery::default(),
        };
        let mut prefix = Vec::with_capacity(case.rw);
        if profiling || cold_rows {
            #[cfg(feature = "bench-traversal")]
            let candidates = traversal.then(|| {
                (0..super::END)
                    .map(|i| {
                        let (ids, scores) = search.candidates(i, 16, case.eps);
                        std::array::from_fn(|j| (scores[j], ids[j]))
                    })
                    .collect::<Vec<[_; 16]>>()
            });
            let mut query = |data: &[f32], i, timed: bool| {
                let mut rows = Rows::Cached(data);
                let start = timed.then(Instant::now);
                let (ids, _) = search.candidates(i, 16, case.eps);
                let split = timed.then(Instant::now);
                prefix.clear();
                prefix.extend_from_slice(&ids[..case.rw]);
                let (answer, _) = rerank(&index, &mut rows, index.query(i), &mut prefix)?;
                let stages = start.zip(split).map(|(t, s)| (s - t, s.elapsed()));
                Ok((answer.map(|(d, id)| (id as i32, d)), stages))
            };
            if cold_rows {
                drop(data);
                return super::profile::cold_rows(dir, &case, query);
            }
            let file = RerankFile::create(dir, &data, index.dim, case.rw)?;
            drop(data);
            let map = file.into_warm_map()?;
            let rows = bytemuck::cast_slice(&map);
            #[cfg(feature = "bench-traversal")]
            if let Some(candidates) = candidates {
                return super::profile::traversal(dir, &case, &candidates, |i, timed| {
                    query(rows, i, timed)
                });
            }
            return super::profile::interleave(dir, &case, |i, timed| query(rows, i, timed));
        }
        let mut file = RerankFile::create(dir, &data, index.dim, case.rw)?;
        drop(data);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .map_err(io::Error::other)?;
        let mut measure = |mut rows: Rows<'_>, depth, rep| {
            let mut query = |i| {
                let (ids, _) = search.candidates(i, 16, case.eps);
                prefix.clear();
                prefix.extend_from_slice(&ids[..case.rw]);
                let (answer, _) = rerank(&index, &mut rows, index.query(i), &mut prefix)?;
                Ok(answer.map(|(d, id)| (id as i32, d)))
            };
            for i in 0..64 {
                std::hint::black_box(query(i)?);
            }
            case.pass(
                if depth == 0 { "warm" } else { "cold_rows" },
                depth,
                rep,
                query,
                || {},
            )
        };
        if paired {
            let temp = super::stage(dir, &case)?;
            super::alternate(temp.path(), &case, true, |rep| {
                measure(Rows::Disk(&mut file, Some(&pool)), 4, rep)
            })?;
            let map = file.into_warm_map()?;
            return super::alternate(temp.path(), &case, false, |rep| {
                measure(Rows::Cached(bytemuck::cast_slice(&map)), 0, rep)
            });
        }
        for rep in 0..super::REPS {
            let depths = if (rep + case.sweep).is_multiple_of(2) {
                [1, 4]
            } else {
                [4, 1]
            };
            for depth in depths {
                measure(
                    Rows::Disk(&mut file, (depth == 4).then_some(&pool)),
                    depth,
                    rep,
                )?;
            }
        }
        let map = file.into_warm_map()?;
        for rep in 0..super::REPS {
            measure(Rows::Cached(bytemuck::cast_slice(&map)), 0, rep)?;
        }
        Ok(())
    }
}

// In the timing-only control the two implementations share a process.
// Alternate the order of entire 700-query passes. All memory comparisons
// come from the separate processes, never this control.
fn alternate(
    root: &Path,
    case: &Trial,
    direct_io: bool,
    mut prototype: impl FnMut(usize) -> io::Result<()>,
) -> io::Result<()> {
    use rinnd_ooc::{GlobalIndex, OpenOptions, SearchOptions};
    let mut trial = case.clone();
    trial.engine = if direct_io { "direct" } else { "ooc" }.into();
    let queries = read::<f32>(root.parent().unwrap().join("queries.f32"), END * DIM)?;
    let options = SearchOptions {
        candidate_width: Some(16),
        rerank_width: Some(trial.rw),
        epsilon: trial.eps,
        ..Default::default()
    };
    let depths: &[usize] = if direct_io { &[4] } else { &[4, 1] };
    let indexes = depths
        .iter()
        .map(|&read_depth| {
            GlobalIndex::open(
                root,
                OpenOptions {
                    direct_io,
                    read_depth,
                    ..Default::default()
                },
            )
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut workers = indexes
        .iter()
        .map(|index| index.searcher(options))
        .collect::<io::Result<Vec<_>>>()?;
    for worker in &mut workers {
        for q in queries.as_chunks::<DIM>().0.iter() {
            std::hint::black_box(worker.query(q)?);
        }
    }
    let warm = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    for rep in 0..12 {
        let order: &[usize] = if direct_io {
            if rep % 2 == 0 {
                &[0, 1]
            } else {
                &[1, 0]
            }
        } else {
            &warm[rep % 6]
        };
        for &which in order {
            if which == 0 {
                prototype(rep)?;
            } else {
                let worker = &mut workers[which - 1];
                let mut query = |i: usize| {
                    let answer = worker.query(&queries[i * DIM..(i + 1) * DIM])?;
                    Ok(std::array::from_fn(|j| (answer[j].0 as i32, answer[j].1)))
                };
                for i in 0..64 {
                    std::hint::black_box(query(i)?);
                }
                trial.pass(
                    if direct_io { "cold_rows" } else { "warm" },
                    depths[which - 1],
                    rep,
                    query,
                    || {},
                )?;
            }
        }
    }
    Ok(())
}

// F_NOCACHE on the reader alone can still serve pages left by import.
// Write fresh inodes without caching, without flushing unrelated files.
fn stage(dir: &Path, trial: &Trial) -> io::Result<tempfile::TempDir> {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    let source = dir.join(format!("mapped-sq{}/index", trial.bits));
    let temp = tempfile::tempdir_in(dir)?;
    let output = temp.path().join("index");
    fs::create_dir(&output)?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("manifest.json"))?)?;
    assert_eq!(manifest["rows"], N);
    assert_eq!(manifest["edges"], 4717930);
    assert_eq!(manifest["unit_cosine"], true);
    assert_eq!(manifest["quantization"], format!("sq{}", trial.bits));
    let mut buffer = vec![0u8; 4 << 20];
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name();
        let mut source = File::open(entry.path())?;
        let mut dest = File::create_new(output.join(&name))?;
        // SAFETY: these operations on our private file take one integer flag.
        for (cmd, flag) in [(libc::F_NOCACHE, 1), (libc::F_RDAHEAD, 0)] {
            if unsafe { libc::fcntl(dest.as_raw_fd(), cmd, flag) } < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        let mut crc = crc32fast::Hasher::new();
        loop {
            let n = source.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            crc.update(&buffer[..n]);
            dest.write_all(&buffer[..n])?;
        }
        dest.sync_all()?;
        if let Some(spec) = manifest["files"].get(name.to_str().unwrap()) {
            assert_eq!(spec["crc32"], crc.finalize());
        }
    }
    Ok(temp)
}

// Count file pages without touching them. These include reclaimable data
// that buffered positioned reads do not put in the process's own RSS.
fn residency(root: &Path, trial: &Trial, when: &str) -> io::Result<()> {
    let mut search = 0;
    let mut fp32 = 0;
    let page = disk::page_size();
    for entry in fs::read_dir(root.join("index"))? {
        let entry = entry?;
        let file = File::open(entry.path())?;
        // SAFETY: this generation is immutable and private to this run.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let mut pages = vec![0i8; map.len().div_ceil(page)];
        // SAFETY: valid mapping and a byte of output per page.
        if unsafe { libc::mincore(map.as_ptr().cast(), map.len(), pages.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let bytes = page
            * pages
                .iter()
                .filter(|&&p| i32::from(p) & libc::MINCORE_INCORE != 0)
                .count();
        if entry.file_name() == "rows.f32" {
            fp32 += bytes;
        } else {
            search += bytes;
        }
    }
    println!(
        "{}",
        json!({"stage":"cache","when":when,"engine":trial.engine,"bits":trial.bits,
        "sweep":trial.sweep,"fp32_resident":fp32,"search_resident":search})
    );
    Ok(())
}

fn mapped(dir: &Path, trial: &Trial) -> io::Result<()> {
    use rinnd_ooc::{GlobalIndex, OpenOptions, SearchOptions};
    let direct_io = trial.engine == "direct";
    let queries: Vec<f32> = read(dir.join("queries.f32"), END * DIM)?;
    let temp = stage(dir, trial)?;
    let root = temp.path();
    residency(root, trial, "before_open")?;
    let before = usage();
    let t = Instant::now();
    let index = GlobalIndex::open(
        root,
        OpenOptions {
            direct_io,
            ..Default::default()
        },
    )?;
    let options = SearchOptions {
        candidate_width: Some(16),
        rerank_width: Some(trial.rw),
        epsilon: trial.eps,
        ..Default::default()
    };
    let mut worker = index.searcher(options)?;
    let open_us = t.elapsed().as_secs_f64() * 1e6;
    let after = usage();
    println!(
        "{}",
        json!({"stage":"setup","engine":trial.engine,"bits":trial.bits,"sweep":trial.sweep,
        "open_us":open_us,"rss":after.ri_resident_size,"disk_bytes":after.ri_diskio_bytesread-before.ri_diskio_bytesread,
        "mapped":index.info().mapped_bytes(),"rows":index.info().row_bytes()})
    );
    let mut query = |i: usize| {
        let result = worker.query(&queries[i * DIM..(i + 1) * DIM])?;
        Ok(std::array::from_fn(|j| (result[j].0 as i32, result[j].1)))
    };
    trial.pass("first", 4, 0, &mut query, || {})?;
    residency(root, trial, "after_first")?;
    let warmup = |query: &mut dyn FnMut(usize) -> io::Result<Answer>| -> io::Result<()> {
        for i in 0..64 {
            std::hint::black_box(query(i)?);
        }
        Ok(())
    };
    warmup(&mut query)?;
    for rep in 0..REPS {
        trial.pass(
            if direct_io { "cold_rows" } else { "warm" },
            4,
            rep,
            &mut query,
            || {},
        )?;
    }
    residency(root, trial, "after_repeats")?;
    // The serial diagnostic reopens the same files after the default run.
    drop(worker);
    drop(index);
    let serial = GlobalIndex::open(
        root,
        OpenOptions {
            read_depth: 1,
            direct_io,
            ..Default::default()
        },
    )?;
    let mut one = serial.searcher(options)?;
    let mut query = |i: usize| {
        let result = one.query(&queries[i * DIM..(i + 1) * DIM])?;
        Ok(std::array::from_fn(|j| (result[j].0 as i32, result[j].1)))
    };
    for i in 0..END {
        std::hint::black_box(query(i)?);
    }
    for rep in 0..REPS {
        trial.pass(
            if direct_io { "cold_rows" } else { "warm" },
            1,
            rep,
            &mut query,
            || {},
        )?;
    }
    Ok(())
}
