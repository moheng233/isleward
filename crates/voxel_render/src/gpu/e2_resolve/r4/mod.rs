//! R4 material-summary Resolve and independent debug/readback helpers.
//!
//! The producer is GPU Chunk8 emit over a real tree64 gather. The CPU helpers
//! are test oracles; they are not a source of prod/timed GPU buffer contents.

use crate::gpu::chunk8_mesh::{HALO_LEN, material_summary::SYMBOL_RESERVED};
use voxel::{SHAPE_COUNT, Symbol};

pub mod capture;
pub mod shader;

pub use crate::gpu::{
    chunk8_mesh::material_summary::{
        GEOMETRY_MASK, MATERIAL_SHIFT, VALID, geometry, summary, with_summary,
    },
    e2_m1::material_mode as mode,
};

pub const HALO_WORDS: usize = HALO_LEN + 1;
const STRIDE: [usize; 3] = [1, 10, 100];
const CHUNK_OCTANT: u32 = 0x888;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Quad,
    Slope,
}

fn source(word: u32) -> [usize; 3] {
    std::array::from_fn(|axis| ((word >> (4 * axis)) & 15) as usize)
}

fn quad_extents(word: u32) -> Option<[usize; 3]> {
    let dir = ((word >> 18) & 7) as usize;
    let class = (word >> 21) & 3;
    if dir >= 6 || class == 3 {
        return None;
    }
    let axis = dir / 2;
    let mut extents = [1; 3];
    extents[(axis + 1) % 3] = ((word >> 12) & 7) as usize + 1;
    extents[(axis + 2) % 3] = ((word >> 15) & 7) as usize + 1;
    Some(extents)
}

/// For B(Q46), keep the original reconstructed cell and only change the
/// material lookup. In particular a different normal plane needs a tree
/// lookup even if the rectangle's own source plane is uniform.
pub fn summary_for_quad_cell(word: u32, cell: [i32; 3]) -> Option<u8> {
    let material = summary(word)?;
    let lo = source(word);
    let extents = quad_extents(word)?;
    (0..3)
        .all(|i| ((lo[i] as i32)..((lo[i] + extents[i]) as i32)).contains(&cell[i]))
        .then_some(material)
}

fn material(raw: u16) -> u8 {
    Symbol(raw).material()
}

fn slope_shape(word: u32) -> Option<u16> {
    let shape = ((word >> 12) & 31) as u16;
    (word & 0x0060_0000 == 0 && (2..SHAPE_COUNT).contains(&usize::from(shape))).then_some(shape)
}

fn eligible_symbol(raw: u16) -> bool {
    // Symbol::is_air compares the *whole* symbol to zero. Reject malformed
    // shapes separately; solid material 0 is valid, as is material 255.
    let symbol = Symbol(raw);
    !symbol.is_air()
        && raw & SYMBOL_RESERVED == 0
        && (1..SHAPE_COUNT).contains(&usize::from(symbol.shape()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Derived {
    pub word: u32,
    /// Number of raw symbol loads by the scalar oracle (not a GPU byte count).
    pub source_loads: u32,
}

/// Same scan order as the emit helper, for isolated ABI tests. The production
/// slope loop instead amortizes its one source load across all its triangles.
pub fn derive_from_halo(word: u32, kind: Kind, halo: &[u32; HALO_WORDS]) -> Derived {
    let mut out = Derived {
        word: geometry(word),
        source_loads: 0,
    };
    let origin = halo[0];
    if origin & !CHUNK_OCTANT != 0 || word & CHUNK_OCTANT != origin {
        return out;
    }
    let local = source(word).map(|x| x & 7);
    let first = 112 + (0..3).map(|i| local[i] * STRIDE[i]).sum::<usize>();
    let shape = match kind {
        Kind::Slope => match slope_shape(word) {
            Some(shape) => Some(shape),
            None => return out,
        },
        Kind::Quad => None,
    };
    let raw = if shape.is_some() {
        out.source_loads = 1;
        halo[first] as u16
    } else {
        let Some(extents) = quad_extents(word) else {
            return out;
        };
        if (0..3).any(|i| local[i] + extents[i] > 8) {
            return out;
        }
        let axis = ((word >> 18) & 7) as usize / 2;
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let first_raw = halo[first] as u16;
        out.source_loads = 1;
        if !eligible_symbol(first_raw) {
            return out;
        }
        let expected = material(first_raw);
        for y in 0..extents[v] {
            let row = first + y * STRIDE[v];
            for x in usize::from(y == 0)..extents[u] {
                let raw = halo[row + x * STRIDE[u]] as u16;
                out.source_loads += 1;
                if !eligible_symbol(raw) || material(raw) != expected {
                    return out;
                }
            }
        }
        first_raw
    };
    if eligible_symbol(raw) && shape.is_none_or(|shape| u16::from(Symbol(raw).shape()) == shape) {
        out.word = with_summary(word, Some(material(raw)));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProofError {
    InvalidPrimitive,
    WrongCellCount { expected: usize, actual: usize },
    NonRenderableSource { index: usize, raw: u16 },
    WrongTemplateSource { expected: u16, actual: u16 },
    PackedMismatch { expected: u32, actual: u32 },
}

/// Checks a GPU-produced packed word against *every* source symbol returned
/// by an independent tree64 root traversal for this same Resident revision.
/// The caller must verify the revision and coordinates; a mesh/local lookup
/// against the same derived bytes is not an independent oracle.
pub fn verify_tree_readback(
    word: u32,
    kind: Kind,
    cells: impl ExactSizeIterator<Item = u16>,
) -> Result<Option<u8>, ProofError> {
    let (count, expected_shape) = match kind {
        Kind::Quad => {
            let extents = quad_extents(word).ok_or(ProofError::InvalidPrimitive)?;
            let lo = source(word);
            if (0..3).any(|i| (lo[i] & 7) + extents[i] > 8) {
                return Err(ProofError::InvalidPrimitive);
            }
            (extents.into_iter().product(), None)
        }
        Kind::Slope => (
            1,
            Some(slope_shape(word).ok_or(ProofError::InvalidPrimitive)?),
        ),
    };
    if cells.len() != count {
        return Err(ProofError::WrongCellCount {
            expected: count,
            actual: cells.len(),
        });
    }
    let mut min = u8::MAX;
    let mut max = u8::MIN;
    for (index, raw) in cells.enumerate() {
        if !eligible_symbol(raw) {
            return Err(ProofError::NonRenderableSource { index, raw });
        }
        if let Some(shape) = expected_shape {
            let actual = u16::from(Symbol(raw).shape());
            if actual != shape {
                return Err(ProofError::WrongTemplateSource {
                    expected: shape,
                    actual,
                });
            }
        }
        let m = material(raw);
        min = min.min(m);
        max = max.max(m);
    }
    let expected_summary = (min == max).then_some(min);
    let expected = with_summary(word, expected_summary);
    if word != expected {
        return Err(ProofError::PackedMismatch {
            expected,
            actual: word,
        });
    }
    Ok(expected_summary)
}

#[cfg(test)]
mod tests;
