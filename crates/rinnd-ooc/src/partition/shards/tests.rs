use super::build::*;
use crate::{partition, partition_ids_only, PartitionOptions, PartitionSource};
use std::fs;
use std::io;
use tempfile::tempdir;

fn vectors() -> Vec<f32> {
    (0..719 * 11)
        .map(|i| (i as f32 * 0.43).sin() + ((i * 31) % 103) as f32)
        .collect()
}

fn source(values: &[f32]) -> PartitionSource<'_> {
    PartitionSource::Slice { values, dim: 11 }
}

fn partition_options() -> PartitionOptions {
    PartitionOptions {
        n_clusters: Some(4),
        spill: 2,
        cap_rows: Some(719),
        threads: 2,
        ..Default::default()
    }
}

fn options() -> ShardBuildOptions {
    ShardBuildOptions {
        n_neighbors: 7,
        threads: 2,
        brute_force_threshold: 0,
        ..Default::default()
    }
}

#[test]
fn partition_search_reuses_approximate_shards_and_preserves_batch_order() -> io::Result<()> {
    use crate::{
        prepare_partitions, OpenOptions, PartitionedIndex, PrepareOptions, RowOrder, SearchOptions,
    };
    let root = tempdir()?;
    let part = root.path().join("b1");
    let graphs = root.path().join("b2");
    let out = root.path().join("routed");
    let x = vectors();
    partition_ids_only(source(&x), &part, partition_options())?;
    let report = build_shard_graphs(&part, &graphs, Some(source(&x)), options())?;
    assert!(report.shards.iter().any(|s| !s.exact));
    let config = PrepareOptions {
        row_order: RowOrder::NeighborChain,
        threads: 2,
        ..Default::default()
    };
    let info = prepare_partitions(&part, &graphs, &out, Some(source(&x)), config.clone())?;
    assert_eq!(info.row_store(), crate::PartitionRowStore::Shared);
    assert_eq!(
        info.row_bytes(),
        fs::metadata(out.join("shared/rows.f32"))?.len()
    );
    let index = PartitionedIndex::open(
        &out,
        OpenOptions {
            verify: true,
            ..Default::default()
        },
        1,
    )?;
    assert_eq!(index.info(), &info);
    let queries = &x[..11 * 32];
    let opts = SearchOptions::default();
    let mut stats = crate::PartitionedStats::default();
    let batch = index.query_batch_with_stats(queries, 2, opts, &mut stats)?;
    assert!(stats.reranked >= opts.k * 32);
    assert!(stats.reranked < stats.shortlisted);
    assert_eq!(batch.len(), 32);
    for (q, expected) in queries.as_chunks::<11>().0.iter().zip(batch) {
        let actual = index.query(q, 2, opts)?;
        assert_eq!(actual, expected);
        assert_eq!(index.cached_shards(), 1);
        for (i, &(id, d)) in actual.iter().enumerate() {
            assert!(id >= 0 && !actual[..i].iter().any(|&(v, _)| v == id));
            let start = id as usize * 11;
            assert_eq!(
                d,
                crate::Metric::SquaredEuclidean.distance(q, &x[start..start + 11])
            );
        }
    }
    let chunked = PartitionedIndex::open(
        &out,
        OpenOptions {
            // Enough scratch for a few reads, too little for a full union.
            memory_budget_bytes: 2 * crate::storage::page_size()? + 32 * 1024,
            ..Default::default()
        },
        0,
    )?;
    assert_eq!(
        chunked.query_batch(queries, 4, opts)?,
        index.query_batch(queries, 4, opts)?
    );
    let ordered = root.path().join("shared-chain");
    let chain = crate::prepare_partitions_with_store(
        &part,
        &graphs,
        &ordered,
        Some(source(&x)),
        config,
        crate::PartitionRowStore::SharedNeighborChain,
        |_, _| Ok(()),
    )?;
    assert_eq!(chain.row_bytes(), info.row_bytes());
    assert_eq!(
        chain.search_bytes(),
        info.search_bytes() + 8 * info.rows() as u64
    );
    let ordered = PartitionedIndex::open(
        &ordered,
        OpenOptions {
            memory_budget_bytes: 2 * crate::storage::page_size()? + 32 * 1024,
            verify: true,
            ..Default::default()
        },
        0,
    )?;
    assert_eq!(ordered.info(), &chain);
    let mut new_stats = crate::PartitionedStats::default();
    assert_eq!(
        ordered.query_batch_with_stats(queries, 2, opts, &mut new_stats)?,
        index.query_batch(queries, 2, opts)?
    );
    assert_eq!(new_stats, stats);
    assert_eq!(
        ordered.query_batch(queries, 4, opts)?,
        index.query_batch(queries, 4, opts)?
    );
    let small = PartitionedIndex::open(
        &out,
        OpenOptions {
            memory_budget_bytes: 8192,
            ..Default::default()
        },
        0,
    )?;
    assert!(small.query(&x[..11], 2, opts).is_err());
    Ok(())
}

#[test]
fn interrupt_resume_and_reject_damaged_graph() -> io::Result<()> {
    let dir = tempdir()?;
    let (part, out) = (dir.path().join("b1"), dir.path().join("b2"));
    let x = vectors();
    partition(source(&x), &part, partition_options())?;
    let mut first = None;
    let failed = build_shard_graphs_with_progress(&part, &out, None, options(), |event| {
        if let ShardBuildEvent::Committed(s) = event {
            first = Some(s.id);
            assert!(!s.exact && !s.resumed);
            assert!(build_shard_graphs(&part, &out, None, options())
                .unwrap_err()
                .to_string()
                .contains("busy"));
            assert!(partition(source(&x), &part, partition_options()).is_err());
            return Err(io::Error::other("stopped"));
        }
        Ok(())
    });
    assert_eq!(failed.unwrap_err().to_string(), "stopped");
    let j = first.unwrap();
    let idx = out.join(format!("c{j:05}.idx.i64"));
    let bytes = fs::read(&idx)?;
    let pending = (j + 1) % 4;
    fs::write(out.join(format!("c{pending:05}.idx.i64")), b"interrupted")?;
    fs::write(out.join(".manifest.next"), b"interrupted")?;
    let report = build_shard_graphs(&part, &out, None, options())?;
    assert_eq!(report.resumed_shards, 1);
    assert_eq!(report.shards.len(), 4);
    assert_eq!(report.shards[0].id, j);
    assert!(report.shards[0].resumed);
    assert_eq!(fs::read(&idx)?, bytes);
    assert_eq!(
        build_shard_graphs(&part, &out, None, options())?.resumed_shards,
        4
    );
    let altered = ShardBuildOptions {
        build_width: Some(15),
        ..options()
    };
    assert!(build_shard_graphs(&part, &out, None, altered).is_err());
    let mut corrupt = bytes;
    corrupt[0] ^= 1;
    fs::write(idx, corrupt)?;
    assert!(build_shard_graphs(&part, &out, None, options())
        .unwrap_err()
        .to_string()
        .contains("checksum"));
    Ok(())
}

#[test]
fn reject_changed_sources_malformed_shards_and_bad_limits() -> io::Result<()> {
    let dir = tempdir()?;
    let (part, out) = (dir.path().join("b1"), dir.path().join("b2"));
    let mut x = vectors();
    partition_ids_only(source(&x), &part, partition_options())?;
    assert!(build_shard_graphs(&part, &out, None, options()).is_err());
    x[0] += 1.;
    assert!(build_shard_graphs(&part, &out, Some(source(&x)), options())
        .unwrap_err()
        .to_string()
        .contains("changed"));
    x[0] -= 1.;
    for bad in [
        ShardBuildOptions {
            threads: 0,
            ..options()
        },
        ShardBuildOptions {
            max_shard_rows: Some(4),
            ..options()
        },
        ShardBuildOptions {
            build_width: Some(5),
            ..options()
        },
        ShardBuildOptions {
            n_neighbors: usize::MAX,
            ..options()
        },
    ] {
        assert!(build_shard_graphs(&part, &out, Some(source(&x)), bad).is_err());
    }
    assert!(!out.exists());
    fs::write(part.join("shards/c00000.ids.bin"), b"short")?;
    assert!(build_shard_graphs(&part, &out, Some(source(&x)), options())
        .unwrap_err()
        .to_string()
        .contains("length"));
    Ok(())
}

#[test]
fn empty_shards_and_ties_are_deterministic() -> io::Result<()> {
    let dir = tempdir()?;
    let (part, out) = (dir.path().join("b1"), dir.path().join("b2"));
    let x = vec![1.; 11 * 12];
    let b1 = partition(source(&x), &part, partition_options())?;
    let result = build_shard_graphs(&part, &out, None, options())?;
    assert_eq!(b1.cluster_sizes, [12, 12, 0, 0]);
    for item in result.shards {
        assert!(item.exact);
        let idx = fs::read(out.join(format!("c{:05}.idx.i64", item.id)))?;
        let dist = fs::read(out.join(format!("c{:05}.dist.f32", item.id)))?;
        assert_eq!(idx.len(), item.rows * 7 * 8);
        assert_eq!(dist, vec![0; item.rows * 7 * 4]);
        for (i, row) in idx.as_chunks::<{ 7 * 8 }>().0.iter().enumerate() {
            let expected: Vec<i64> = (0..12).filter(|&r| r != i as i64).take(7).collect();
            assert_eq!(row, bytemuck::cast_slice::<_, u8>(&expected));
        }
    }
    Ok(())
}
