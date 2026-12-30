//! Fixed-spill partitioning and per-shard graph construction.
mod input;
mod router;
pub(crate) mod shards;
#[cfg(feature = "python")]
pub(crate) mod shuffle;
#[cfg(test)]
mod tests;

use crate::{invalid, require, Metric};
pub(crate) use input::Rows;
use serde::{Deserialize, Serialize};
use std::io;
use std::path::Path;
use std::time::Instant;

pub use input::PartitionSource;
pub use shards::build::*;
pub use shards::merge::*;

#[derive(Clone, Debug)]
pub struct PartitionOptions {
    pub metric: Metric,
    /// Provide a cluster count, a hard per-shard row cap, or both.
    pub n_clusters: Option<usize>,
    pub cap_rows: Option<usize>,
    pub cap_headroom: f64,
    pub spill: usize,
    pub sample_size: usize,
    pub epochs: usize,
    pub seed: u64,
    /// Upper bound for owned working arrays, excluding stacks and OS caches.
    pub memory_budget_bytes: usize,
    pub threads: usize,
}

impl Default for PartitionOptions {
    fn default() -> Self {
        Self {
            metric: Metric::SquaredEuclidean,
            n_clusters: None,
            cap_rows: None,
            cap_headroom: 0.1,
            spill: 3,
            sample_size: 1_000_000,
            epochs: 2,
            seed: 42,
            memory_budget_bytes: 512 << 20,
            threads: 4,
        }
    }
}

/// Parameters that affect the persisted partition, including the effective
/// balancing sample. Thread count and streaming block size do not affect it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Config {
    rows: usize,
    dim: usize,
    metric: Metric,
    n_clusters: usize,
    cap_rows: usize,
    cap_headroom: f64,
    spill: usize,
    sample_size: usize,
    balance_size: usize,
    epochs: usize,
    seed: u64,
}

struct Plan {
    cfg: Config,
    block_rows: usize,
    batch_size: usize,
    workspace_bytes: usize,
}

impl Plan {
    fn new(rows: usize, dim: usize, opt: &PartitionOptions) -> io::Result<Self> {
        let spill = opt.spill;
        require(
            (1..=256).contains(&opt.threads),
            "threads must be in 1..=256",
        )?;
        require(
            (0.0..1.0).contains(&opt.cap_headroom),
            "invalid cap_headroom",
        )?;
        require(
            spill > 0 && spill < rows && opt.epochs > 0,
            "invalid spill or epochs",
        )?;
        let memberships = rows
            .checked_mul(spill)
            .filter(|&n| n <= isize::MAX as usize / 4)
            .ok_or_else(|| invalid("label file too large"))?;
        let k = match (opt.n_clusters, opt.cap_rows) {
            (Some(k), _) => k,
            (None, Some(cap)) if cap > 0 => {
                let mut k = 2;
                while memberships as f64 / k as f64 > 0.85 * cap as f64 {
                    k *= 2;
                }
                k.max(2 * spill).min(rows)
            }
            _ => return Err(invalid("provide n_clusters or a positive cap_rows")),
        };
        let sample_size = opt.sample_size.min(rows);
        require(
            k > spill && k <= sample_size && k <= i32::MAX as usize,
            "require spill < n_clusters <= min(sample_size, rows, i32::MAX)",
        )?;
        let cap = opt
            .cap_rows
            .unwrap_or_else(|| (memberships * 5).div_ceil(4 * k));
        require(
            cap.min(rows) <= isize::MAX as usize / 8,
            "shard ID file too large",
        )?;
        let target = (cap as f64) * (1.0 - opt.cap_headroom);
        require(
            target * k as f64 >= memberships as f64,
            "infeasible shard cap with this spill and headroom",
        )?;
        let batch_size = router::batch_size(sample_size, k, opt.epochs);
        // Budget even disjoint phases together. Three f64 sum tables, f32 centers,
        // shuffled sample IDs, sorted gathers and one mini-batch. Per-cluster
        // allowance covers counters, checksummed metadata and worker scratch.
        let fixed = (1u128 << 20)
            + k as u128 * (32 * dim + 1024 + 32 * opt.threads) as u128
            + sample_size as u128 * 8
            + batch_size as u128 * (4 * dim + 32) as u128;
        // Two vector buffers, ordered IDs, labels and grouping indices.
        // During fresh fitting one buffer serves the validation scan and the
        // other serves balancing or assignment. Once released, the sample
        // IDs and gaps cover cached membership sets (12 bytes per row).
        // Pending labels reuse the balance score table's allowance.
        let per_row = (8 * dim + 8 + 16 * spill) as u128;
        let per_score = (4 * k + 4) as u128; // distances plus margin
        let min_block = 256.min(rows) as u128;
        let min_balance = sample_size.min(k.clamp(1024, 200_000)) as u128;
        let minimum = fixed + per_row * min_block + per_score * min_balance;
        let budget = opt.memory_budget_bytes.min(isize::MAX as usize) as u128;
        if minimum > budget {
            return Err(invalid(format!("partition needs at least {minimum} workspace bytes, increase memory_budget_bytes or reduce sample_size or n_clusters")));
        }
        let balance_size = ((budget - fixed - per_row * min_block) / per_score)
            .min(sample_size.min(200_000) as u128);
        let base = fixed + balance_size * per_score;
        let block_rows = ((budget - base) / per_row).min(rows.min(8192) as u128);
        Ok(Self {
            cfg: Config {
                rows,
                dim,
                metric: opt.metric,
                n_clusters: k,
                cap_rows: cap,
                cap_headroom: opt.cap_headroom,
                spill,
                sample_size,
                balance_size: balance_size as usize,
                epochs: opt.epochs,
                seed: opt.seed,
            },
            batch_size,
            block_rows: block_rows as usize,
            workspace_bytes: (base + block_rows * per_row) as usize,
        })
    }
}

struct Prepared {
    router: router::Router,
    prefix: Vec<u32>,
    training_seconds: f64,
    balancing_seconds: f64,
    assignment_seconds: f64,
}

impl Prepared {
    fn fit(rows: &Rows<'_>, plan: &Plan, early_labels: bool) -> io::Result<Self> {
        let start = Instant::now();
        let (centers, sample) = router::train(rows, plan)?;
        let training_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let router = router::balance(rows, plan, centers, sample)?;
        let balancing_seconds = start.elapsed().as_secs_f64();

        // Fit up to 8 MiB of labels in the space freed by the balance
        // scores. Stream remaining blocks directly after input validation.
        let mut prefix = Vec::new();
        let mut assignment_seconds = 0.;
        if early_labels {
            let start = Instant::now();
            let c = &plan.cfg;
            let slots = (c.balance_size * c.n_clusters).min((8 << 20) / size_of::<u32>());
            let n = c.rows.min(slots / c.spill);
            prefix.resize(n * c.spill, 0);
            let mut buf = vec![0.; plan.block_rows.min(n) * c.dim];
            for (i, ids) in prefix.chunks_mut(plan.block_rows * c.spill).enumerate() {
                router.label_block(rows, i * plan.block_rows, c.spill, &mut buf, ids)?;
            }
            assignment_seconds = start.elapsed().as_secs_f64();
        }
        Ok(Self {
            router,
            prefix,
            training_seconds,
            balancing_seconds,
            assignment_seconds,
        })
    }

    fn from_checkpoint(router: router::Router) -> Self {
        Self {
            router,
            prefix: Vec::new(),
            training_seconds: 0.,
            balancing_seconds: 0.,
            assignment_seconds: 0.,
        }
    }
}

/// Stage times include concurrent work. On fresh multi-worker builds the
/// validation scan overlaps fitting and may also overlap label computation.
#[derive(Clone, Debug, Serialize)]
pub struct PartitionInfo {
    pub rows: usize,
    pub dim: usize,
    pub n_clusters: usize,
    pub spill: usize,
    pub cap_rows: usize,
    pub sample_size: usize,
    pub balance_size: usize,
    pub block_rows: usize,
    pub workspace_bytes: usize,
    pub data_sha256: String,
    pub cluster_sizes: Vec<usize>,
    pub resumed_rows: usize,
    pub validation_seconds: f64,
    pub training_seconds: f64,
    pub balancing_seconds: f64,
    pub assignment_seconds: f64,
    pub writing_seconds: f64,
}

/// Partition an immutable FP32 snapshot. Use an empty private directory or
/// resume the same partition. Returns only after all shards are committed.
pub fn partition(
    source: PartitionSource<'_>,
    output: impl AsRef<Path>,
    options: PartitionOptions,
) -> io::Result<PartitionInfo> {
    partition_impl(source, output.as_ref(), options, shards::Layout::Replicated)
}

/// Store only ID lists. The original immutable snapshot is required to build graphs.
pub fn partition_ids_only(
    source: PartitionSource<'_>,
    output: impl AsRef<Path>,
    options: PartitionOptions,
) -> io::Result<PartitionInfo> {
    partition_impl(source, output.as_ref(), options, shards::Layout::Ids)
}

fn partition_impl(
    source: PartitionSource<'_>,
    dir: &Path,
    options: PartitionOptions,
    layout: shards::Layout,
) -> io::Result<PartitionInfo> {
    let start = Instant::now();
    let rows = Rows::open(source, options.metric)?;
    let plan = Plan::new(rows.len, rows.dim, &options)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(io::Error::other)?;
    pool.install(|| {
        // On a fresh build the sample and digest are independent positional
        // reads. Check the full digest before opening any partition files.
        let validate = || (rows.validate(plan.block_rows), start.elapsed());
        let ((hash, validation), prepared) =
            if options.threads >= 2 && !dir.join(shards::MANIFEST).try_exists()? {
                let (checked, model) = rayon::join(validate, || Prepared::fit(&rows, &plan, true));
                (checked, Some(model))
            } else {
                (validate(), None)
            };
        let hash = hash?;
        let open = Instant::now();
        let mut work = shards::Work::open(dir, &plan.cfg, &hash, layout)?;
        let validation_seconds = (validation + open.elapsed()).as_secs_f64();
        let resumed_rows = work.written();
        let (training_seconds, balancing_seconds, assignment_seconds) = if work.assigned() {
            (0., 0., 0.)
        } else {
            let model = match work.load_router()? {
                Some(router) => Prepared::from_checkpoint(router),
                None => {
                    let model = match prepared {
                        Some(model) => model?,
                        None => Prepared::fit(&rows, &plan, false)?,
                    };
                    work.store_router(&model.router)?;
                    model
                }
            };
            let start = Instant::now();
            work.assign(&rows, &model.router, plan.block_rows, &model.prefix)?;
            (
                model.training_seconds,
                model.balancing_seconds,
                model.assignment_seconds + start.elapsed().as_secs_f64(),
            )
        };
        let start = Instant::now();
        work.materialize(&rows, plan.block_rows)?;
        let cfg = plan.cfg;
        Ok(PartitionInfo {
            rows: cfg.rows,
            dim: cfg.dim,
            n_clusters: cfg.n_clusters,
            spill: cfg.spill,
            cap_rows: cfg.cap_rows,
            sample_size: cfg.sample_size,
            balance_size: cfg.balance_size,
            block_rows: plan.block_rows,
            workspace_bytes: plan.workspace_bytes,
            data_sha256: hash,
            cluster_sizes: work.sizes(),
            resumed_rows,
            validation_seconds,
            training_seconds,
            balancing_seconds,
            assignment_seconds,
            writing_seconds: start.elapsed().as_secs_f64(),
        })
    })
}
