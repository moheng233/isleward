//! PackedQuad/PackedSlopeTri 的 R4 高位摘要 ABI，以及 GPU halo emit 派生。
//! 原图元仍为四字节，同物理 slot/MicroBlock 发布，不另分配存储。

use std::fmt;
use voxel::{SHAPE_COUNT, Symbol};

pub const MATERIAL_SHIFT: u32 = 23;
pub const GEOMETRY_MASK: u32 = (1 << MATERIAL_SHIFT) - 1;
pub const VALID: u32 = 1 << (MATERIAL_SHIFT + u8::BITS);
pub const SYMBOL_RESERVED: u16 = !(Symbol::SHAPE_MASK | Symbol::MATERIAL_MASK);
pub const EMIT_OVERRIDE: &str = "R4_MATERIAL_SUMMARY";

#[inline]
pub const fn geometry(word: u32) -> u32 {
    word & GEOMETRY_MASK
}

#[inline]
pub const fn summary(word: u32) -> Option<u8> {
    if word & VALID == 0 {
        None
    } else {
        Some((word >> MATERIAL_SHIFT) as u8)
    }
}

/// 始终写规范编码，包括清除输入中已有的位段。
#[inline]
pub const fn with_summary(word: u32, material: Option<u8>) -> u32 {
    geometry(word)
        | match material {
            Some(m) => VALID | ((m as u32) << MATERIAL_SHIFT),
            None => 0,
        }
}

/// Mesh 和 Resolve 共用这份原始位布局；Rust 常量是唯一来源。
pub fn abi_wgsl() -> String {
    let functions = include_str!("material_summary_abi.wgsl");
    format!(
        "const R4_GEOMETRY_MASK: u32 = {GEOMETRY_MASK:#010x}u;\n\
         const R4_VALID: u32 = {VALID:#x}u;\n\
         const R4_MATERIAL_SHIFT: u32 = {MATERIAL_SHIFT}u;\n{functions}"
    )
}

/// Annex for the existing mesh WGSL; `input` is the packed GPU Gather halo.
pub fn mesh_shader(base: &str) -> String {
    let abi = abi_wgsl();
    let derive = include_str!("material_summary_derive.wgsl");
    let shape_mask = Symbol::SHAPE_MASK;
    let material_mask = Symbol::MATERIAL_MASK;
    let symbol_material_shift = material_mask.trailing_zeros();
    format!(
        "{base}\n{abi}\nconst R4_SHAPE_COUNT: u32 = {SHAPE_COUNT}u;\n\
         const R4_SYMBOL_RESERVED: u32 = {SYMBOL_RESERVED}u;\n\
         const R4_SYMBOL_SHAPE_MASK: u32 = {shape_mask}u;\n\
         const R4_SYMBOL_MATERIAL_MASK: u32 = {material_mask}u;\n\
         const R4_SYMBOL_MATERIAL_SHIFT: u32 = {symbol_material_shift}u;\n{derive}"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceDrift {
    pub anchor: &'static str,
    pub matches: usize,
}

impl fmt::Display for SourceDrift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "R4 shader anchor {:?}: expected once, matched {} times",
            self.anchor, self.matches
        )
    }
}

impl std::error::Error for SourceDrift {}

pub fn replace_once(
    src: &str,
    anchor: &'static str,
    old: &str,
    new: &str,
) -> Result<String, SourceDrift> {
    let matches = src.match_indices(old).count();
    if matches != 1 {
        return Err(SourceDrift { anchor, matches });
    }
    Ok(src.replacen(old, new, 1))
}

const QUAD_WRITE: &str =
    "        final_quads[c.quad_base + i] = intermediate[chunk * AXIS_BOUND + i];";
const QUAD_DERIVE: &str = r#"        var r4_quad = intermediate[chunk * AXIS_BOUND + i];
        if R4_MATERIAL_SUMMARY {
            r4_quad = r4_derive_quad(r4_quad, chunk * HALO_STRIDE);
        }
        final_quads[c.quad_base + i] = r4_quad;"#;
const SLOPE_LOOP: &str = r#"        var mask = slope_mask(shape, at);
        let voxel = origin + (p.x | (p.y << 4u) | (p.z << 8u));
        while mask != 0u {"#;
const SLOPE_DERIVE: &str = r#"        var mask = slope_mask(shape, at);
        let voxel = origin + (p.x | (p.y << 4u) | (p.z << 8u));
        var r4_slope = 0u;
        if R4_MATERIAL_SUMMARY && mask != 0u {
            // `halo[at]` is shape/face/class only. Keep the original Symbol
            // from the same GPU Gather record; +1 skips the Chunk8 origin.
            r4_slope = r4_slope_summary(input[chunk * HALO_STRIDE + 1u + at], shape);
        }
        while mask != 0u {"#;

/// Compose only the alternate emit pipeline, with the original storage ABI.
/// Count, allocate, marker, CPU halo, and poison use the unchanged module.
pub fn mesh_emit(base: &str) -> Result<String, SourceDrift> {
    let out = replace_once(base, "emit quad write", QUAD_WRITE, QUAD_DERIVE)?;
    let out = replace_once(&out, "emit slope voxel loop", SLOPE_LOOP, SLOPE_DERIVE)?;
    let out = replace_once(
        &out,
        "emit triangle write",
        "            final_slopes[off] = voxel | (shape << 12u) | (tri << 17u);",
        "            final_slopes[off] = voxel | (shape << 12u) | (tri << 17u) | r4_slope;",
    )?;
    Ok(format!(
        "{}\noverride {EMIT_OVERRIDE}: bool = false;\n",
        mesh_shader(&out)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_emit_leaves_count_allocate_and_marker_source_unchanged() {
        let base = super::super::SHADER;
        let candidate = mesh_emit(base).unwrap();
        let before_emit = base.split_once("fn emit(").unwrap().0;
        let marker = base.split_once("fn marker(").unwrap().1;
        let candidate_marker = candidate.split_once("fn marker(").unwrap().1;
        assert!(candidate.starts_with(before_emit));
        assert!(candidate_marker.starts_with(marker));
    }

    #[test]
    fn summary_emit_refuses_missing_or_duplicate_write() {
        let base = super::super::SHADER;
        for (src, matches) in [
            (base.replace(QUAD_WRITE, ""), 0),
            (format!("{base}\n{QUAD_WRITE}"), 2),
        ] {
            assert_eq!(
                mesh_emit(&src).unwrap_err(),
                SourceDrift {
                    anchor: "emit quad write",
                    matches
                }
            );
        }
    }
}
