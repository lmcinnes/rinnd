//! Preload only graph and quantization files, without acquiring shard
//! handles or touching the FP32 payloads. Shared tables are visited once.
use super::*;
use crate::{OpenOptions, Prewarm, PrewarmReport};

fn visit(
    root: &Path,
    info: &PartitionedInfo,
    mode: Prewarm,
    mut f: impl FnMut(&Path, u64) -> io::Result<()>,
) -> io::Result<()> {
    let mut visit_files = |dir: &Path, files: &storage::Components| -> io::Result<()> {
        for (name, len) in files.sizes() {
            let include = match name {
                "indptr.u64" | "neighbors.u32" | "neighbors.u64" => mode != Prewarm::Codes,
                "codes.u8" | "affine.f32" | "norms.f32" | "slots.u32" | "slots.u64" => {
                    mode != Prewarm::Graph
                }
                _ => false,
            };
            if include {
                f(&dir.join(name), len)?;
            }
        }
        Ok(())
    };
    for (j, entry) in info.shards.iter().enumerate() {
        if entry.rows < 2 {
            continue;
        }
        let path = root.join(format!("c{j:05}"));
        if let Some(local) = validate_local(&path, entry, &info.identity, false)? {
            visit_files(&path.join("index"), &local.files)?;
        }
    }
    if let Some(files) = &info.codes {
        visit_files(&root.join(codes::DIRECTORY), files)?;
    }
    Ok(())
}

pub(super) fn measure(root: &Path, info: &PartitionedInfo) -> io::Result<u64> {
    let page = storage::page_size()? as u64;
    let mut bytes = 0u64;
    visit(root, info, Prewarm::All, |_, len| {
        bytes = len
            .checked_next_multiple_of(page)
            .and_then(|size| bytes.checked_add(size))
            .ok_or_else(|| invalid("routed cache size overflow"))?;
        Ok(())
    })?;
    Ok(bytes)
}

pub(super) fn run(
    root: &Path,
    info: &PartitionedInfo,
    options: OpenOptions,
) -> io::Result<PrewarmReport> {
    let mut warmer = storage::Warmer::new(options, measure(root, info)?)?;
    if warmer.active() {
        visit(root, info, options.prewarm, |path, len| {
            warmer.warm_path(path, len)
        })?;
    }
    Ok(warmer.report)
}
