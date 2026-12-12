//! Derive separate shader modules from the legacy B sources. The splice
//! contracts fail on drift rather than silently cloning divergent geometry.

use super::codec::{CELL_MASK, FRONTEND_BIT, ORDINAL_MASK, U_SHIFT, V_SHIFT};
use std::fmt::{self, Write};

const VISIBILITY: &str = include_str!("visibility.wgsl");
const FRAGMENT: &str = include_str!("raster_fragment.wgsl");
const RESOLVE_AXIS: &str = include_str!("resolve_axis.wgsl");

#[derive(Debug)]
pub struct ShaderSources {
    pub raster: String,
    pub resolve: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderDrift {
    pub anchor: &'static str,
}

impl fmt::Display for ShaderDrift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "R3 needs a unique B shader anchor: {}", self.anchor)
    }
}

impl std::error::Error for ShaderDrift {}

fn unique(text: &str, anchor: &'static str, needle: &str) -> Result<usize, ShaderDrift> {
    let mut matches = text.match_indices(needle);
    let Some((start, _)) = matches.next() else {
        return Err(ShaderDrift { anchor });
    };
    if matches.next().is_some() {
        return Err(ShaderDrift { anchor });
    }
    Ok(start)
}

fn replace(
    text: &mut String,
    anchor: &'static str,
    needle: &str,
    new: &str,
) -> Result<(), ShaderDrift> {
    let start = unique(text, anchor, needle)?;
    text.replace_range(start..start + needle.len(), new);
    Ok(())
}

fn replace_between(
    text: &mut String,
    anchor: &'static str,
    first: &str,
    end: &str,
    new: &str,
) -> Result<(), ShaderDrift> {
    let first = unique(text, anchor, first)?;
    let end = unique(text, anchor, end)?;
    if first >= end {
        return Err(ShaderDrift { anchor });
    }
    text.replace_range(first..end, new);
    Ok(())
}

fn append_codec(text: &mut String) {
    // A single source of truth for the host decoder and both shader stages.
    write!(
        text,
        "\nconst R3_ORDINAL_MASK: u32 = {ORDINAL_MASK}u;\n\
         const R3_FRONTEND_BIT: u32 = {FRONTEND_BIT}u;\n\
         const R3_U_SHIFT: u32 = {U_SHIFT}u;\n\
         const R3_V_SHIFT: u32 = {V_SHIFT}u;\n\
         const R3_CELL_MASK: u32 = {CELL_MASK}u;\n"
    )
    .expect("writing WGSL into String cannot fail");
    text.push_str(VISIBILITY);
}

fn raster(base: &str) -> Result<String, ShaderDrift> {
    let mut text = base.to_owned();
    replace(
        &mut text,
        "raster vertex interface",
        "    @location(0) @interpolate(flat) packed_id: u32,\n",
        concat!(
            "    @location(0) @interpolate(flat) packed_id: u32,\n",
            "    @location(1) @interpolate(perspective, center) face_uv: vec2<f32>,\n",
        ),
    )?;
    replace(
        &mut text,
        "raster clipped vertex",
        "    return VertexOut(vec4<f32>(2.0, 0.0, 0.0, 1.0), 0xffffffffu);\n",
        "    return VertexOut(vec4<f32>(2.0, 0.0, 0.0, 1.0), 0xffffffffu, vec2<f32>(0.0));\n",
    )?;
    replace(
        &mut text,
        "raster face locals",
        "    var bias = vec3<f32>(0.0);\n",
        "    var bias = vec3<f32>(0.0);\n    var face_uv = vec2<f32>(0.0);\n",
    )?;
    const AXIS_END: &str = "    }\n    // Integer assembly before a single f32 transform";
    replace(
        &mut text,
        "raster tangent coordinates after the original skirt geometry",
        AXIS_END,
        concat!(
            "        // Face-local coordinates of the actual projected vertex, including B's bias.\n",
            "        // The fragment, not the vertex, clamps back to the original rectangle.\n",
            "        face_uv = vec2<f32>(f32(point[ua]) + bias[ua], f32(point[va]) + bias[va]);\n",
            "    }\n    // Integer assembly before a single f32 transform",
        ),
    )?;
    replace(
        &mut text,
        "raster original clip return",
        "    return VertexOut(clip, ordinal | slope);\n",
        concat!(
            "    // Published capacity and prefix ensure ordinal fits before we draw.\n",
            "    let extent_bits = r3_pack_uv(vec2<u32>((word >> 12u) & 7u, (word >> 15u) & 7u));\n",
            "    return VertexOut(clip, ordinal | select(0u, extent_bits, slope == 0u), face_uv);\n",
        ),
    )?;
    replace(
        &mut text,
        "raster legacy fragment",
        concat!(
            "@fragment\nfn fs_main(input: VertexOut) -> @location(0) u32 {\n",
            "    return input.packed_id;\n}\n",
        ),
        FRAGMENT,
    )?;
    append_codec(&mut text);
    Ok(text)
}

fn resolve(base: &str) -> Result<String, ShaderDrift> {
    let mut text = base.to_owned();
    replace(
        &mut text,
        "resolve visibility ordinal",
        "    let nth = id & OFFSET;\n",
        "    let nth = id & R3_ORDINAL_MASK;\n",
    )?;
    replace(
        &mut text,
        "resolve visibility frontend guard",
        "|| (id & MICRO) != 0u {",
        "|| (id & R3_FRONTEND_BIT) != 0u {",
    )?;
    replace(
        &mut text,
        "resolve slope classification",
        concat!(
            "    let slope = (id & SLOPE) != 0u;\n",
            "    if (info & SLOPE) != (id & SLOPE) {\n",
            "        return Sample(BAD,vec4<i32>(0),true);\n",
            "    }\n",
        ),
        "    let slope = (info & SLOPE) != 0u;\n    let uv = r3_unpack_uv(id);\n",
    )?;
    replace(
        &mut text,
        "resolve template source branch",
        "    if slope {\n        shape = (packed >> 12u) & 31u;\n",
        concat!(
            "    if slope {\n",
            "        if any(uv != vec2<u32>(0u)) { return Sample(BAD,vec4<i32>(0),true); }\n",
            "        shape = (packed >> 12u) & 31u;\n",
        ),
    )?;
    replace_between(
        &mut text,
        "resolve original quad inverse projection",
        "        let width = i32((packed >> 12u) & 7u);\n",
        "    }\n    let query = symbol_at(slot, cell);",
        RESOLVE_AXIS,
    )?;
    replace_between(
        &mut text,
        "resolve legacy Q46-only helper block",
        "fn in_range_coord(",
        "struct Sample {",
        "",
    )?;
    append_codec(&mut text);
    Ok(text)
}

impl ShaderSources {
    /// Derive a paired R3 variant from the original fixed-geometry B sources.
    /// Bind-group ABI and entry-point names remain identical, including the
    /// unused D32 binding and Q46 uniform fields in the candidate.
    pub fn from_b(raster_b: &str, resolve_b: &str) -> Result<Self, ShaderDrift> {
        Ok(Self {
            raster: raster(raster_b)?,
            resolve: resolve(resolve_b)?,
        })
    }
}
