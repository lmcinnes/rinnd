//! A common scalar quantizer over the already committed shared FP32 rows.
//! Encode in physical order and retain only a local-to-code slot per member.
use super::*;
use std::sync::Arc;

pub(super) const DIRECTORY: &str = "codes";

fn table(c: &Identity) -> quantize::Table {
    quantize::Table {
        dim: c.dim,
        quantization: c.quantization,
        metric: c.metric(),
    }
}

pub(super) fn open(
    root: &Path,
    c: &Identity,
    files: &storage::Components,
    verify: bool,
) -> io::Result<Arc<quantize::Codes>> {
    let dir = root.join(DIRECTORY);
    require(dir.symlink_metadata()?.is_dir(), "missing shared codes")?;
    table(c).open(&dir, files, c.rows, verify)
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    identity: Identity,
    rows_crc32: u32,
    map_crc32: Option<u32>,
    files: storage::Components,
}

pub(super) struct Prepared {
    pub files: storage::Components,
    physical: Option<Mapped<u64>>,
}

pub(super) fn prepare(
    root: &Path,
    c: &Identity,
    rows_crc32: u32,
    map_crc32: Option<u32>,
    published: bool,
) -> io::Result<Prepared> {
    let dir = root.join(DIRECTORY);
    let physical = map_crc32
        .map(|crc| shared::positions(root, c.rows, crc, false))
        .transpose()?;
    if dir.try_exists()? {
        let saved: Checkpoint = load(&dir, ENTRY)?;
        require(
            saved.identity == *c && saved.rows_crc32 == rows_crc32 && saved.map_crc32 == map_crc32,
            "wrong shared code generation",
        )?;
        open(root, c, &saved.files, true)?;
        return Ok(Prepared {
            files: saved.files,
            physical,
        });
    }
    require(!published, "missing published shared codes")?;
    let tmp = tempfile::Builder::new()
        .prefix(".codes-")
        .tempdir_in(root)?;
    let data = Mapped::<f32>::raw(
        shared::open(root, c, rows_crc32, false)?,
        shared::bytes(c) as usize / 4,
    )?;
    if let Some(map) = &physical {
        require(
            map.iter().all(|&p| p < c.rows as u64),
            "invalid shared FP32 position",
        )?;
    }
    let mut saved = Checkpoint {
        identity: c.clone(),
        rows_crc32,
        map_crc32,
        files: storage::Components::default(),
    };
    table(c).encode(
        tmp.path(),
        &mut saved.files,
        &data[..c.rows * c.dim],
        None,
        physical.as_deref(),
        false,
    )?;
    publish(tmp.path(), ENTRY, &saved)?;
    fs::rename(tmp.path(), dir)?;
    sync_dir(root)?;
    Ok(Prepared {
        files: saved.files,
        physical,
    })
}

impl Prepared {
    pub(super) fn slots<'a>(&'a self, ids: &'a [i64], rows: usize) -> Slots<'a> {
        Slots {
            ids,
            positions: self.physical.as_deref(),
            rows,
        }
    }
}

pub(super) struct Slots<'a> {
    ids: &'a [i64],
    positions: Option<&'a [u64]>,
    rows: usize,
}

impl Slots<'_> {
    pub(super) fn write(
        &self,
        dir: &Path,
        files: &mut storage::Components,
        order: Option<&[u64]>,
    ) -> io::Result<()> {
        let compact = self.rows <= u32::MAX as usize;
        let mut writer =
            storage::Writer::new(dir, if compact { "slots.u32" } else { "slots.u64" })?;
        for p in 0..self.ids.len() {
            let local = order.map_or(p, |map| map[p] as usize);
            let id = self.ids[local] as usize;
            let slot = self.positions.map_or(id as u64, |map| map[id]);
            require(slot < self.rows as u64, "invalid shared code slot")?;
            if compact {
                writer.append(&[slot as u32])?;
            } else {
                writer.append(&[slot])?;
            }
        }
        writer.finish(files)
    }
}

#[test]
fn wide_slots_preserve_global_ids_in_local_chain_order() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut files = storage::Components::default();
    let high = 1i64 << 33;
    let slots = Slots {
        ids: &[9, high],
        positions: None,
        rows: high as usize + 1,
    };
    slots.write(dir.path(), &mut files, Some(&[1, 0]))?;
    let map = files.map::<u64>(dir.path(), "slots.u64", 2, true)?;
    assert_eq!(&*map, &[high as u64, 9]);
    Ok(())
}
