//! The isolated cross reserves the same legacy R1 trailer on all four arms.
//! No changes to the B shader algorithms or the registered N runner.

use super::{Result, abi, shader};
use std::fmt::Write as _;

pub const R1_TOKEN_CAP: u32 = 1 << 28;
pub const R1_DRAW_WORDS: u64 = 11;
pub const R1_STICKY_WORD: usize = 10;
const R1_GROUP_X: u32 = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseSizes {
    pub plan: u64,
    pub triangles: u64,
    pub args: u64,
    pub uniform: u64,
}

impl SparseSizes {
    pub fn new(cap: u32, published: [(u64, u64, u64); 2], bound: u64, groups: u32) -> Result<Self> {
        validate_capacity(cap, groups)?;
        let tris = published.iter().try_fold(0u64, |sum, &(r, q, w)| {
            if q > r || w > q.saturating_mul(4) {
                return Err("R5 cross inconsistent R1 edge counts");
            }
            r.checked_add(q)
                .zip(w.checked_mul(2))
                .and_then(|(a, b)| a.checked_add(b))
                .and_then(|n| sum.checked_add(n))
                .ok_or("R5 cross published triangles overflow")
        })?;
        if tris > u64::from(u32::MAX / 3) {
            return Err("R5 cross R1 indirect vertex count".into());
        }
        let s = Self {
            plan: 4 * (u64::from(cap) + u64::from(cap.div_ceil(64))),
            triangles: 4 * tris.max(1),
            args: 4 * R1_DRAW_WORDS,
            uniform: 16,
        };
        if [s.plan, s.triangles, s.args, 64 + 8 * u64::from(cap) + 16]
            .into_iter()
            .any(|n| n > bound)
        {
            return Err("R5 cross R1 storage capacity".into());
        }
        Ok(s)
    }

    pub fn total(self) -> u64 {
        self.plan + self.triangles + self.args + self.uniform
    }
}

pub fn validate_capacity(cap: u32, limit: u32) -> Result<()> {
    let groups = cap.div_ceil(abi::LANES);
    if cap == 0
        || cap > R1_TOKEN_CAP
        || limit == 0
        || groups.min(R1_GROUP_X) > limit
        || groups.div_ceil(R1_GROUP_X) > limit
    {
        return Err("R5 cross R1 token/dispatch capacity".into());
    }
    Ok(())
}

pub fn trailer(end0: u32, end1: u32, cap: u32, limit: u32) -> Result<[u32; 4]> {
    validate_capacity(cap, limit)?;
    if end0 > end1 || end1 > cap {
        return Err("R5 cross invalid two-entity ends".into());
    }
    let groups = end1.div_ceil(abi::LANES);
    let y = groups.div_ceil(R1_GROUP_X).max(1);
    let x = groups.div_ceil(y);
    Ok([x, y, 1, 0])
}

fn splice(text: &mut String, old: &str, new: &str) -> Result<()> {
    let mut matches = text.match_indices(old);
    if let (Some((at, _)), None) = (matches.next(), matches.next()) {
        text.replace_range(at..at + old.len(), new);
        Ok(())
    } else {
        Err(format!("R5 cross requires one immutable cull anchor: {old}").into())
    }
}

pub fn source(legacy: &str, limit: u32) -> Result<String> {
    validate_capacity(1, limit)?;
    let mut text = shader::cull_source(legacy, true)?;
    splice(
        &mut text,
        "if n == 0u || n > R5_MAX_ENTITIES || cap == 0u || cap > R5_ORDINAL",
        "if n != 2u || cap == 0u || cap > (1u << 28u)",
    )?;
    splice(
        &mut text,
        "fn r5_cull_fail(reason: u32) {\n    r5_zero_draws();",
        "fn r5_cull_fail(reason: u32) {\n    x_reset_r1();\n    r5_zero_draws();",
    )?;
    splice(
        &mut text,
        "fn r5_init() {\n    r5_zero_draws();",
        "fn r5_init() {\n    x_reset_r1();\n    r5_zero_draws();",
    )?;
    splice(
        &mut text,
        "    if prior != frame[R5_CULL_TOTAL] { r5_cull_fail(INVARIANT); }",
        "    if prior != frame[R5_CULL_TOTAL] { r5_cull_fail(INVARIANT); return; }\n    x_arm_r1();",
    )?;
    writeln!(text, "\nconst X_R1_DEVICE_LIMIT: u32 = {limit}u;")?;
    text.push_str(include_str!("bridge.wgsl"));
    Ok(text)
}
