//! Merge a range on a worker, then validate and publish in order on the driver.
use super::*;
use crate::ShardBuildOptions;

// Count, source ID CRC, global neighbor ID CRC and distance CRC.
pub(crate) type Receipt = (usize, u32, u32, u32);

pub(crate) fn merge_range(
    rows: usize,
    start: usize,
    count: usize,
    k: usize,
    threads: usize,
    source: &[i64],
    candidates: (Vec<i64>, Vec<f32>),
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    let (indices, distances) = candidates;
    require(
        (1..=256).contains(&threads)
            && start < rows
            && count > 0
            && count <= rows - start
            && k > 0
            && k < rows
            && source.len() >= count
            && source.len().is_multiple_of(count)
            && source.len().checked_mul(k) == Some(indices.len())
            && indices.len() == distances.len(),
        "invalid merge range",
    )?;
    let spill = source.len() / count;
    let mut positions = vec![usize::MAX; source.len()];
    for (i, &row) in source.iter().enumerate() {
        require(
            row >= 0 && (start..start + count).contains(&(row as usize)),
            "row outside merge range",
        )?;
        let offset = (row as usize - start) * spill;
        let slot = positions[offset..offset + spill]
            .iter_mut()
            .find(|p| **p == usize::MAX)
            .ok_or_else(|| invalid("wrong number of shard memberships"))?;
        *slot = i * k;
    }
    let mut batch = Batch {
        positions,
        indices,
        distances,
        ids: Vec::new(),
        out_idx: vec![-1; count * k],
        out_dist: vec![f32::INFINITY; count * k],
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(io::Error::other)?;
    pool.install(|| batch.merge(rows, start, count, k, spill, (2 * k).next_power_of_two()))?;
    Ok((batch.out_idx, batch.out_dist))
}

pub(crate) struct MergeWriter {
    input: GraphSnapshot,
    _lock: File,
    dir: PathBuf,
    manifest: Manifest,
    indices: File,
    distances: File,
}

impl MergeWriter {
    /// The final cursors are also the original B2 receipts. A caller can
    /// reuse them only after open() revalidates the graph identity and files.
    pub(crate) fn completed(dir: &Path) -> io::Result<Option<Vec<Receipt>>> {
        let path = dir.join(MANIFEST);
        if !path.try_exists()? {
            return Ok(None);
        }
        regular(&path)?;
        require(
            fs::metadata(&path)?.len() <= 64 << 20,
            "oversized merge manifest",
        )?;
        let saved: Manifest = serde_json::from_slice(&fs::read(path)?)?;
        require(
            saved.crc32 == crc32fast::hash(&serde_json::to_vec(&saved.state)?),
            "merge manifest checksum mismatch",
        )?;
        if saved.state.rows_written != saved.state.identity.rows {
            return Ok(None);
        }
        Ok(Some(
            saved
                .state
                .cursors
                .into_iter()
                .map(|p| (p.rows, p.crc32[0], p.crc32[1], p.crc32[2]))
                .collect(),
        ))
    }

    pub(crate) fn open(
        partition: &Path,
        out: &Path,
        opts: &ShardBuildOptions,
        digest: &str,
        shards: &[Receipt],
    ) -> io::Result<Self> {
        let input = super::super::build::shuffled_snapshot(partition, opts, digest, shards)?;
        let lock = lock_output(out, LOCK)?;
        let manifest = checkpoint(out, &input)?;
        let state = &manifest.state;
        let n = state.rows_written;
        let k = input.k;
        let open = |i: usize, bytes: usize, crc| {
            let path = out.join(OUTPUT[i]);
            verify(&path, bytes as u64, crc, n < state.identity.rows)?;
            OpenOptions::new().append(true).open(path)
        };
        let indices = open(0, n * k * 8, state.indices_crc32)?;
        let distances = open(1, n * k * 4, state.distances_crc32)?;
        sync_dir(out)?;
        Ok(Self {
            input,
            _lock: lock,
            dir: out.to_owned(),
            manifest,
            indices,
            distances,
        })
    }

    pub(crate) fn written(&self) -> usize {
        self.manifest.state.rows_written
    }

    /// Combine range CRCs in stream order. A complete result must cover
    /// every byte of the same membership and candidate streams as local B3.
    pub(crate) fn append(
        &mut self,
        start: usize,
        cols: usize,
        ids: &[i64],
        ds: &[f32],
        parts: &[Receipt],
    ) -> io::Result<()> {
        let state = &mut self.manifest.state;
        let c = &self.input.partition.config;
        let k = self.input.k;
        let n = ids.len() / k;
        require(
            start == state.rows_written
                && cols == k
                && n > 0
                && n <= c.rows - start
                && n * k == ids.len()
                && ids.len() == ds.len()
                && parts.len() == c.n_clusters
                && parts.iter().map(|p| p.0 as u128).sum::<u128>() == n as u128 * c.spill as u128,
            "wrong merged range or shard counts",
        )?;
        let mut cursors = state.cursors.clone();
        for (j, (pos, &(size, a, b, d))) in cursors.iter_mut().zip(parts).enumerate() {
            let graph = &self.input.graphs[j];
            require(
                pos.rows <= graph.rows && size <= n && size <= graph.rows - pos.rows,
                "bad range cursor",
            )?;
            for ((crc, part), stride) in pos.crc32.iter_mut().zip([a, b, d]).zip([8, k * 8, k * 4])
            {
                let mut hash = Hasher::new_with_initial(*crc);
                hash.combine(&Hasher::new_with_initial_len(part, (size * stride) as u64));
                *crc = hash.finalize();
            }
            pos.rows += size;
            if start + n == c.rows {
                require(
                    pos.rows == graph.rows
                        && pos.crc32
                            == [
                                self.input.partition.shards[j].ids_crc32,
                                graph.indices_crc32,
                                graph.distances_crc32,
                            ],
                    "shuffled candidate checksum mismatch",
                )?;
            }
        }
        let mut missing = 0;
        let mut seen = std::collections::HashSet::with_capacity(k);
        for (i, (neighbors, dist)) in ids.chunks_exact(k).zip(ds.chunks_exact(k)).enumerate() {
            validate_row(start + i, c.rows, neighbors, dist)?;
            seen.clear();
            for &id in neighbors {
                if id == -1 {
                    missing += 1;
                } else {
                    require(seen.insert(id), "duplicate merged neighbor")?;
                }
            }
        }
        let ii = cast_slice(ids);
        let dd = cast_slice(ds);
        self.indices.write_all(ii)?;
        self.distances.write_all(dd)?;
        self.indices.sync_all()?;
        self.distances.sync_all()?;
        extend(&mut state.indices_crc32, ii);
        extend(&mut state.distances_crc32, dd);
        state.cursors = cursors;
        state.rows_written += n;
        state.missing_neighbors += missing;
        commit(&self.dir, &mut self.manifest)
    }
}
