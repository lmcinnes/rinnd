//! Private CCNews benchmark fixtures, never part of a serving format.
//! The driver verifies the original files and constructs the alternate payloads
//! before cloning them into disposable, independently staged cache states.

use super::*;
use std::fs::File;
use std::sync::Arc;

pub(crate) struct Layout {
    pub compact: bool,
    pub(super) replicated: bool,
    pub(super) shared: Option<(Arc<Codes>, usize)>,
}

#[cfg(feature = "python")]
impl Layout {
    pub fn open(
        root: &Path,
        info: &crate::PartitionedInfo,
        compact: bool,
        code_layout: &str,
    ) -> io::Result<Self> {
        require(
            info.unit_cosine()
                && info.row_store() == crate::PartitionRowStore::SharedNeighborChain
                && info.rows() <= u32::MAX as usize,
            "expected unit-cosine CCNews fixture",
        )?;
        require(
            matches!(code_layout, "local" | "shared" | "replicated"),
            "unknown benchmark layout",
        )?;
        let shared = if code_layout == "shared" {
            let table = common(
                &root.join("shared"),
                info.rows(),
                info.dim(),
                info.quantization(),
            )?;
            Some((Arc::new(table), info.rows()))
        } else {
            None
        };
        Ok(Self {
            compact,
            shared,
            replicated: code_layout == "replicated",
        })
    }
}

pub(super) fn common(
    dir: &Path,
    rows: usize,
    dim: usize,
    quant: Quantization,
) -> io::Result<Codes> {
    let stats = Mapped::<f32>::raw(
        File::open(dir.join("affine.f32"))?,
        2 * dim + quant.width(dim),
    )?;
    require(
        stats.iter().all(|v| v.is_finite()),
        "invalid common affine parameters",
    )?;
    let stride = quant.stride(dim);
    Ok(Codes {
        bytes: Mapped::raw(File::open(dir.join("codes.u8"))?, rows * stride)?,
        stats,
        norms: None,
        stride,
        product: false,
        packed: quant == Quantization::Sq4,
        kernel: Kernel::detect(),
    })
}
