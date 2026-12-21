//! Train the ordinary B1 router once, and accept labels computed on workers.
use super::{
    router::Router,
    shards::{Layout, Work},
    PartitionOptions, Plan, Prepared, Rows,
};
use crate::{require, Metric, PartitionSource, StagedRows};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

pub(crate) struct RoutingPlan {
    source: StagedRows,
    plan: Plan,
    router: Router,
}

impl RoutingPlan {
    pub(crate) fn fit(source: StagedRows, opt: PartitionOptions) -> io::Result<Self> {
        let rows = Rows::open(source.source(), opt.metric)?;
        let plan = Plan::new(rows.len, rows.dim, &opt)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(opt.threads)
            .build()
            .map_err(io::Error::other)?;
        let router = pool.install(|| {
            let (checked, model) = rayon::join(
                || rows.validate(plan.block_rows),
                || Prepared::fit(&rows, &plan, false),
            );
            checked?;
            Ok::<_, io::Error>(model?.router)
        })?;
        Ok(Self {
            source,
            plan,
            router,
        })
    }

    pub(crate) fn model(&self) -> (&[f32], &[f32]) {
        (&self.router.centers, &self.router.offsets)
    }

    pub(crate) fn publish(&self, dir: &Path, labels: &Path) -> io::Result<Vec<usize>> {
        let c = &self.plan.cfg;
        let mut input = File::open(labels)?;
        require(
            input.metadata()?.len() == (c.rows * c.spill * 4) as u64,
            "wrong routed label count",
        )?;
        let mut work = Work::open(dir, c, self.source.data_sha256(), Layout::Ids)?;
        if let Some(old) = work.load_router()? {
            require(
                old.centers == self.router.centers && old.offsets == self.router.offsets,
                "routing model changed",
            )?;
        } else {
            work.store_router(&self.router)?;
        }
        if work.assigned() {
            work.verify_labels(labels)?;
        } else {
            let mut seen = vec![usize::MAX; c.n_clusters];
            work.assign_with(self.plan.block_rows, &[], |start, ids| {
                input.read_exact(bytemuck::cast_slice_mut(ids))?;
                for (i, row) in ids.chunks_exact(c.spill).enumerate() {
                    for &j in row {
                        let j = j as usize;
                        require(
                            j < c.n_clusters && seen[j] != start + i,
                            "invalid routed membership",
                        )?;
                        seen[j] = start + i;
                    }
                }
                Ok(())
            })?;
        }
        let rows = Rows::open(self.source.source(), c.metric)?;
        work.materialize(&rows, self.plan.block_rows)?;
        Ok(work.sizes())
    }
}

pub(crate) fn route(
    mut data: Vec<f32>,
    dim: usize,
    centers: Vec<f32>,
    offsets: Vec<f32>,
    spill: usize,
    metric: Metric,
    threads: usize,
) -> io::Result<(Vec<f32>, Vec<u32>)> {
    let k = offsets.len();
    require(
        (1..=256).contains(&threads)
            && k <= i32::MAX as usize
            && (1..=65536).contains(&dim)
            && centers.len() == k * dim
            && spill > 0
            && spill < k,
        "invalid routing model",
    )?;
    let rows = Rows::open(PartitionSource::Slice { values: &data, dim }, metric)?;
    require(
        rows.len <= isize::MAX as usize / 4 / spill,
        "routing block too large",
    )?;
    let mut labels = vec![0; rows.len * spill];
    // Normalize exactly as B1 and the local ID-only shard loader do.
    super::input::normalize(&mut data, dim, metric == Metric::Cosine)?;
    let router = Router { centers, offsets };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(io::Error::other)?;
    pool.install(|| router.assign(&data, dim, spill, &mut labels));
    Ok((data, labels))
}
