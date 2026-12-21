use super::*;
use std::fs;
use tempfile::tempdir;

fn options() -> PartitionOptions {
    PartitionOptions {
        n_clusters: Some(5),
        spill: 2,
        cap_rows: Some(1000),
        sample_size: 513, // two full mini-batches and a one-row tail
        threads: 2,
        ..Default::default()
    }
}

fn data() -> Vec<f32> {
    (0..777 * 7)
        .map(|i| ((i as f32 * 0.013).sin() + (i * i % 29) as f32) / 30.)
        .collect()
}

fn source(values: &[f32]) -> PartitionSource<'_> {
    PartitionSource::Slice { values, dim: 7 }
}

#[test]
fn workspace_scales_with_sample_and_clusters_not_input_length() -> io::Result<()> {
    let mut opt = PartitionOptions {
        sample_size: 100_000,
        cap_rows: Some(130_000),
        threads: 8,
        memory_budget_bytes: 64 << 20,
        ..Default::default()
    };
    let plan = Plan::new(495328, 768, &opt)?;
    assert_eq!(plan.cfg.n_clusters, 16);
    assert_eq!(plan.cfg.balance_size, 100_000);
    opt.n_clusters = Some(16);
    opt.cap_rows = Some(300_000_000);
    let big = Plan::new(1_000_000_000, 768, &opt)?;
    assert_eq!(big.workspace_bytes, plan.workspace_bytes);
    opt.memory_budget_bytes = 13 << 20;
    let small = Plan::new(495328, 768, &opt)?;
    assert!(small.workspace_bytes <= opt.memory_budget_bytes);
    assert!(small.cfg.balance_size < opt.sample_size);
    assert!(small.block_rows < plan.block_rows);
    opt.memory_budget_bytes = 1;
    assert!(Plan::new(495328, 768, &opt).is_err());
    Ok(())
}

#[test]
fn offset_fit_reduces_overload_and_orders_ties() -> io::Result<()> {
    // Cluster 0 starts with 90 members. The offset should move its boundary
    // across the dense portion of the data, leaving cluster 1 with >= 40.
    let x: Vec<_> = (0..100).map(|i| i as f32 * 0.01).collect();
    let opt = PartitionOptions {
        n_clusters: Some(2),
        spill: 1,
        cap_rows: Some(60),
        cap_headroom: 0.,
        ..options()
    };
    let plan = Plan::new(100, 1, &opt)?;
    let rows = Rows::open(PartitionSource::Slice { values: &x, dim: 1 }, opt.metric)?;
    let r = router::balance(&rows, &plan, vec![0.5, 1.29], (0..100).collect())?;
    assert!(r.offsets[0] > 0.);
    let mut labels = vec![0; 100];
    r.assign(&x, 1, 1, &mut labels);
    assert!((40..=60).contains(&labels.iter().filter(|&&j| j == 0).count()));
    let r = router::Router {
        centers: vec![0., 2., 0., 3., 1.],
        offsets: vec![0.; 5],
    };
    let mut top = [0; 3];
    r.assign(&[1.], 1, 3, &mut top);
    assert_eq!(top, [4, 0, 1]);
    Ok(())
}

#[test]
fn early_labels_and_streamed_tail_match_serial_file_input() -> io::Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("data.f32");
    let x = data();
    fs::write(&path, bytemuck::cast_slice(&x))?;
    let raw = || PartitionSource::Raw {
        path: &path,
        dim: 7,
    };
    let opt = PartitionOptions {
        sample_size: 97,
        cap_rows: Some(777),
        metric: Metric::Cosine,
        ..options()
    };
    let plan = Plan::new(777, 7, &opt)?;
    let rows = Rows::open(raw(), opt.metric)?;
    let early = Prepared::fit(&rows, &plan, true)?;
    // 97 x 5 scores leave room for 242 complete pairs of labels.
    assert_eq!(early.prefix.len(), 484);
    let joined = dir.path().join("joined");
    let serial = dir.path().join("serial");
    partition(raw(), &joined, opt.clone())?;
    partition(raw(), &serial, PartitionOptions { threads: 1, ..opt })?;
    for name in [
        "manifest.json",
        "labels.u32",
        "centroids.f32",
        "offsets.f32",
    ] {
        assert_eq!(fs::read(joined.join(name))?, fs::read(serial.join(name))?);
    }
    Ok(())
}

#[test]
fn resumable_stages_preserve_completed_files() -> io::Result<()> {
    let dir = tempdir()?;
    let out = dir.path();
    let x = data();
    let opt = options();
    let plan = Plan::new(777, 7, &opt)?;
    let rows = Rows::open(source(&x), opt.metric)?;
    let hash = rows.validate(19)?;
    {
        let mut work = shards::Work::open(out, &plan.cfg, &hash, shards::Layout::Replicated)?;
        assert!(shards::Work::open(out, &plan.cfg, &hash, shards::Layout::Replicated).is_err());
        let (centers, sample) = router::train(&rows, &plan)?;
        let model = router::balance(&rows, &plan, centers, sample)?;
        work.store_router(&model)?;
        fs::write(out.join("labels.u32"), b"interrupted")?;
    }
    {
        let mut work = shards::Work::open(out, &plan.cfg, &hash, shards::Layout::Replicated)?;
        assert!(!work.assigned());
        let model = work.load_router()?.unwrap();
        work.assign(&rows, &model, 19, &[])?;
        fs::write(out.join("shards/c00000.ids.bin"), b"incomplete id")?;
        fs::write(out.join(".manifest.next"), b"interrupted")?;
    }
    let info = partition(source(&x), out, opt.clone())?;
    assert_eq!(info.training_seconds, 0.);
    assert_eq!(info.assignment_seconds, 0.);
    assert_eq!(info.cluster_sizes.iter().sum::<usize>(), 1554);
    let manifest = fs::read(out.join("manifest.json"))?;
    let resumed = partition(source(&x), out, opt.clone())?;
    assert_eq!(resumed.resumed_rows, 777);
    assert_eq!(fs::read(out.join("manifest.json"))?, manifest);
    let clean = tempdir()?;
    partition(
        source(&x),
        clean.path(),
        PartitionOptions {
            threads: 1,
            ..opt.clone()
        },
    )?;
    assert_eq!(fs::read(clean.path().join("manifest.json"))?, manifest);
    let target = out.join("shards/c00000.vecs.bin");
    let mut bytes = fs::read(&target)?;
    bytes[0] ^= 1;
    fs::write(target, bytes)?;
    assert!(partition(source(&x), out, opt)
        .unwrap_err()
        .to_string()
        .contains("checksum"));
    Ok(())
}

#[test]
fn skew_and_invalid_input_fail_before_shard_writes() -> io::Result<()> {
    let dir = tempdir()?;
    let out = dir.path().join("partition");
    let mut x = vec![1.; 777 * 7];
    let mut opt = options();
    opt.cap_rows = Some(30);
    assert!(partition(source(&x), &out, opt.clone()).is_err());
    opt.cap_rows = Some(400);
    x[0] = f32::NAN;
    assert!(partition(source(&x), &out, opt.clone()).is_err());
    assert!(!out.exists());
    x[0] = 1.;
    let err = partition(source(&x), &out, opt).unwrap_err();
    assert!(err.to_string().contains("777 rows"));
    assert!(!out.join("shards").exists());
    Ok(())
}

#[test]
fn id_shards_preserve_membership_and_require_the_same_snapshot_and_layout() -> io::Result<()> {
    let dir = tempdir()?;
    let ids = dir.path().join("ids");
    let full = dir.path().join("full");
    let x = data();
    let a = partition(source(&x), &full, options())?;
    let b = partition_ids_only(source(&x), &ids, options())?;
    assert_eq!(a.cluster_sizes, b.cluster_sizes);
    assert_eq!(a.data_sha256, b.data_sha256);
    assert_eq!(
        fs::read(full.join("labels.u32"))?,
        fs::read(ids.join("labels.u32"))?
    );
    for j in 0..a.n_clusters {
        let name = format!("shards/c{j:05}.ids.bin");
        assert_eq!(fs::read(full.join(&name))?, fs::read(ids.join(name))?);
        assert!(!ids.join(format!("shards/c{j:05}.vecs.bin")).exists());
    }
    assert!(partition(source(&x), &ids, options()).is_err());
    assert!(partition_ids_only(source(&x), &full, options()).is_err());
    let mut changed = x.clone();
    changed[0] += 1.;
    assert!(partition_ids_only(source(&changed), &ids, options()).is_err());
    let resumed = partition_ids_only(source(&x), &ids, options())?;
    assert_eq!(resumed.resumed_rows, b.rows);

    let path = ids.join("shards/c00000.ids.bin");
    let mut bytes = fs::read(&path)?;
    bytes[0] ^= 1;
    fs::write(path, bytes)?;
    assert!(partition_ids_only(source(&x), &ids, options())
        .unwrap_err()
        .to_string()
        .contains("checksum"));
    Ok(())
}
