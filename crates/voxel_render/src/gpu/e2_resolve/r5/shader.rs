//! R5 adapters for frozen B. An anchor mismatch is a hard integration error.
//! The Q46, tree lookup, shape templates and raster projection stay in B.

use super::protocol::*;
use std::fmt::Write;

pub const B_CULL: &str = include_str!("../compact.wgsl");
pub const B_RASTER: &str = include_str!("../raster.wgsl");
pub const B_RESOLVE: &str = include_str!("../resolve.wgsl");
const CLASSIFY: &str = include_str!("classify.wgsl");
const CULL_N: &str = include_str!("cull_n.wgsl");
const DIRECTORY: &str = include_str!("directory.wgsl");
const JOBS: &str = include_str!("jobs.wgsl");

fn definitions() -> String {
    let mut text = String::new();
    for (name, value) in [
        ("MAX_ENTITIES", MAX_ENTITIES),
        ("MAX_PIXELS", MAX_PIXELS),
        ("TILE", TILE_WIDTH),
        ("LANES", LANES),
        ("STRIPES", STRIPES),
        ("SKY", SKY),
        ("FRONTEND", FRONTEND_BIT),
        ("ORDINAL", ORDINAL_MASK),
        ("KEY_INVALID", KEY_INVALID),
        ("TICKET_MASK", KEY_TICKET_MASK),
        ("MAP_WORDS", MAP_WORDS),
        ("CULL_STATUS", CULL_STATUS as u32),
        ("CULL_TOTAL", CULL_TOTAL as u32),
        ("CULL_NEXT", CULL_NEXT_ENTITY as u32),
        ("BATCH_STATUS", BATCH_STATUS_WORD as u32),
        ("R1_TAIL", R1_TRAILER_WORDS),
        ("CLASS_HEAD", CLASS_HEADER_WORDS),
        ("ENTITY_WORDS", ENTITY_WORDS),
        ("SCRATCH_HEAD", SCRATCH_HEADER_WORDS),
        ("INDIRECT_WORDS", INDIRECT_WORDS),
        ("CLASS_STATUS", CLASS_STATUS),
        ("CLASS_TOTAL", CLASS_TOTAL),
        ("CLASS_ENTITIES", CLASS_ENTITIES),
        ("CLASS_JOB_CAP", CLASS_JOB_CAP),
        ("CLASS_RUN", CLASS_RUN),
        ("UNARMED", UNARMED),
        ("FAULT_ABI", FAULT_ABI),
        ("FAULT_RANGE", FAULT_RANGE),
        ("FAULT_VIS", FAULT_VIS),
        ("FAULT_CAPACITY", FAULT_CAPACITY),
        ("FAULT_SCATTER", FAULT_SCATTER),
        ("FAULT_INDIRECT", FAULT_INDIRECT),
        ("FAULT_CULL", FAULT_CULL),
    ] {
        writeln!(text, "const R5_{name}: u32 = {value}u;").expect("writing to String");
    }
    text
}

pub fn classifier_source() -> String {
    let mut text = definitions();
    text.push_str(CLASSIFY);
    text
}

fn own_definitions(text: &mut String, r1_reserved: bool) {
    text.push('\n');
    text.push_str(&definitions());
    let reserved = if r1_reserved { R1_TRAILER_WORDS } else { 0 };
    writeln!(text, "const R5_FIXED_TRAILER: u32 = {reserved}u;").expect("writing to String");
}

fn anchor(text: &str, needle: &str, reason: &'static str) -> Result<usize> {
    let mut matches = text.match_indices(needle);
    match (matches.next(), matches.next()) {
        (Some((pos, _)), None) => Ok(pos),
        _ => Err(Error::Layout(reason)),
    }
}

fn replace(text: &mut String, needle: &str, new: &str, reason: &'static str) -> Result<()> {
    let pos = anchor(text, needle, reason)?;
    text.replace_range(pos..pos + needle.len(), new);
    Ok(())
}

pub fn cull_source(base: &str, r1_reserved: bool) -> Result<String> {
    let mut text = base.to_owned();
    let first = anchor(&text, "fn fail(reason: u32) {", "B compact failure anchor")?;
    let last = anchor(&text, "fn emit_word(", "B compact emit anchor")?;
    if first >= last {
        return Err(Error::Layout("B compact anchor order"));
    }
    text.replace_range(first..last, "");
    replace(
        &mut text,
        "params.info.z > 1u || frame[8] != 0u",
        "!r5_emit_ready()",
        "B compact emit guard",
    )?;
    replace(
        &mut text,
        "    let own = frame[params.info.z * 4u + 1u];\n    if local > own || job.x > own - local { return; }\n    let base = local + select(0u, frame[1], params.info.z == 1u);\n",
        "    let prior = r5_previous_end(params.info.z);\n    let own = frame[r5_cull_record(params.info.z)] - prior;\n    if local > own || job.x > own - local { return; }\n    let base = local + prior;\n",
        "B compact emit ordinal span",
    )?;
    own_definitions(&mut text, r1_reserved);
    text.push_str(CULL_N);
    Ok(text)
}

pub fn raster_source(base: &str, r1_reserved: bool) -> Result<String> {
    let mut text = base.to_owned();
    replace(
        &mut text,
        "    let ordinal = instance + select(0u, frame[1], params.info.z == 1u);\n",
        "    let span = r5_span();\n    if instance >= span.y - span.x { return clipped(); }\n    let ordinal = span.x + instance;\n",
        "B raster ordinal span",
    )?;
    own_definitions(&mut text, r1_reserved);
    text.push_str(DIRECTORY);
    Ok(text)
}

pub fn resolve_source(base: &str, r1_reserved: bool) -> Result<String> {
    let mut text = base.to_owned();
    replace(
        &mut text,
        "    if select(0u, 1u, nth >= frame[1u]) != params.info.z { return Sample(EMPTY,vec4<i32>(0),false); }\n",
        "    if !r5_owns(nth) { return Sample(EMPTY,vec4<i32>(0),false); }\n",
        "B Resolve owner filter",
    )?;
    own_definitions(&mut text, r1_reserved);
    text.push_str(DIRECTORY);
    text.push_str(JOBS);
    Ok(text)
}
