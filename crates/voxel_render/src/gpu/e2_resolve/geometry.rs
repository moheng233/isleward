//! Host diagnostics and conservative expansion flags, derived from the actual
//! published M1 geometry. Raster vertices always pull the original GPU words.
use super::{Error, Result};
use crate::gpu::e2_m1::{SlotData, Snapshot, StoreConfig};
use glam::IVec3;
use std::collections::BTreeMap;
use voxel::SHAPE_TEMPLATES;

pub const MICRO: u32 = 0x8000_0000;
pub const KIND_SLOPE: u32 = 0x4000_0000;
pub const ORDINAL: u32 = 0x3fff_ffff;
pub const SKY: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    pub entity: u32,
    pub node_cell: IVec3,
    pub word: u32,
    pub slope: bool,
    pub address: u32,
    pub physical: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Quad {
    pub source: IVec3,
    pub dir: usize,
    pub width: i32,
    pub height: i32,
}

impl Primitive {
    pub fn source(self) -> IVec3 {
        self.node_cell
            + IVec3::new(
                (self.word & 15) as i32,
                ((self.word >> 4) & 15) as i32,
                ((self.word >> 8) & 15) as i32,
            )
    }
    pub fn quad(self) -> Option<Quad> {
        (!self.slope).then(|| Quad {
            source: self.source(),
            dir: ((self.word >> 18) & 7) as usize,
            width: ((self.word >> 12) & 7) as i32 + 1,
            height: ((self.word >> 15) & 7) as i32 + 1,
        })
    }
    pub fn triangle(self) -> Option<[IVec3; 3]> {
        if !self.slope {
            return None;
        }
        let shape = ((self.word >> 12) & 31) as usize;
        let tri = ((self.word >> 17) & 15) as usize;
        let template = SHAPE_TEMPLATES.get(shape)?;
        let t = template.triangles.get(tri)?;
        Some(
            t.vertices
                .map(|v| self.source() + IVec3::new(v[0] as i32, v[1] as i32, v[2] as i32)),
        )
    }
    pub fn normal(self) -> Option<IVec3> {
        if let Some(q) = self.quad() {
            return (q.dir < 6).then(|| normal_axis(q.dir));
        }
        let [a, b, c] = self.triangle()?;
        Some((b - a).cross(c - a).signum())
    }
}

pub fn normal_axis(dir: usize) -> IVec3 {
    let mut v = IVec3::ZERO;
    v[dir / 2] = if dir & 1 == 0 { -1 } else { 1 };
    v
}

pub fn normal_code(n: IVec3) -> u8 {
    match n.to_array() {
        [-1, 0, 0] => 0,
        [1, 0, 0] => 1,
        [0, -1, 0] => 2,
        [0, 1, 0] => 3,
        [0, 0, -1] => 4,
        [0, 0, 1] => 5,
        [x, y, z] => (6 + x + 1 + 3 * (y + 1) + 9 * (z + 1)) as u8,
    }
}

pub fn normal_from_code(code: u8) -> IVec3 {
    if code < 6 {
        return normal_axis(code as usize);
    }
    let code = i32::from(code) - 6;
    IVec3::new(code % 3 - 1, code / 3 % 3 - 1, code / 9 - 1)
}

impl Quad {
    pub fn axes(self) -> [usize; 3] {
        let a = self.dir / 2;
        [a, (a + 1) % 3, (a + 2) % 3]
    }
    pub fn corners(self) -> [IVec3; 4] {
        let [a, u, v] = self.axes();
        let mut p = self.source;
        p[a] += (self.dir & 1) as i32;
        let mut du = IVec3::ZERO;
        let mut dv = IVec3::ZERO;
        du[u] = self.width;
        dv[v] = self.height;
        [p, p + du, p + du + dv, p + dv]
    }
}

fn slot_base(c: StoreConfig) -> u32 {
    16 + c.logical + c.slots + 2 * c.blocks
}
fn record(c: StoreConfig, ent: u32, at: [i32; 3], slot: &SlotData, i: usize) -> Result<Primitive> {
    let physical = slot
        .physical_id
        .checked_sub(1)
        .ok_or_else(|| Error::new("unexpected zero slot ID"))?;
    let address = if slot.words.len() <= 8 {
        slot_base(c) + 20 * physical + 12 + i as u32
    } else {
        let b = slot
            .blocks
            .get(i / 64)
            .and_then(|id| id.checked_sub(1))
            .ok_or_else(|| Error::new("invalid MicroBlock chain"))?;
        MICRO | (64 * b + (i % 64) as u32)
    };
    let quads = slot
        .directions
        .iter()
        .map(|&c| usize::from(c))
        .sum::<usize>();
    Ok(Primitive {
        entity: ent,
        node_cell: IVec3::from_array(at) * 16,
        word: slot.words[i],
        slope: i >= quads,
        address,
        physical,
    })
}

/// Verifies that the GPU-prefix list points to unique, increasing records from
/// each physical GPU slot (not a CPU prepacked geometry input).
pub fn decode_map(
    configs: [StoreConfig; 2],
    snaps: [&Snapshot; 2],
    header: &[u32; 16],
    entries: &[[u32; 2]],
) -> Result<Vec<Primitive>> {
    if header[8] != 0 || header[9] as usize != entries.len() || header[1] + header[5] != header[9] {
        return Err(Error::new("bad visibility directory"));
    }
    let caches = std::array::from_fn::<_, 2, _>(|ent| {
        let mut ids = vec![None; configs[ent].slots as usize];
        for (&at, slot) in &snaps[ent].slots {
            ids[(slot.physical_id - 1) as usize] = Some((at, slot));
        }
        ids
    });
    let mut out = Vec::with_capacity(entries.len());
    let mut last = None;
    let mut used = std::collections::HashSet::new();
    for (n, &[info, address]) in entries.iter().enumerate() {
        let e = usize::from(n >= header[1] as usize);
        let c = configs[e];
        let id = info & 0x00ff_ffff;
        let (at, slot) = caches[e]
            .get(id as usize)
            .copied()
            .flatten()
            .ok_or_else(|| Error::new("visible frame points to a retired or invalid slot"))?;
        let key = (e, id);
        let index = if let Some((previous, i)) = last
            && previous == key
        {
            i + 1
        } else {
            if !used.insert(key) {
                return Err(Error::new("non-contiguous frame slot run"));
            }
            0_usize
        };
        if index >= slot.words.len()
            || (index == 0
                && last.is_some_and(|((old_e, old_id), i)| {
                    i + 1 != caches[old_e][old_id as usize].unwrap().1.words.len()
                }))
        {
            return Err(Error::new("frame slot run is not exact"));
        }
        let p = record(c, e as u32, at, slot, index)?;
        if p.address != address
            || p.slope != ((info & KIND_SLOPE) != 0)
            || (info & 0x8000_0000) != 0
        {
            return Err(Error::new(format!(
                "visibility address mismatch ordinal {n}: gpu={info:08x}/{address:08x} host={p:?}"
            )));
        }
        last = Some((key, index));
        out.push(p);
    }
    if last.is_some_and(|((e, id), i)| i + 1 != caches[e][id as usize].unwrap().1.words.len()) {
        return Err(Error::new("last frame slot run incomplete"));
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeStats {
    pub quads: u64,
    pub coplanar_edges: u64,
    pub noncoplanar_t_edges: u64,
    pub a_corner_suppressions: u64,
    pub a_enabled: u64,
    pub b_enabled: u64,
}

#[derive(Clone, Copy)]
struct Edge {
    lo: i32,
    hi: i32,
    normal: IVec3,
    inward: IVec3,
    address: u32,
    flag: u8,
}
type Line = (usize, i32, i32);
fn segment(p: IVec3, q: IVec3) -> Option<(Line, i32, i32)> {
    let d = q - p;
    if d.x.abs().min(1) + d.y.abs().min(1) + d.z.abs().min(1) != 1 {
        return None;
    }
    let a = if d.x != 0 {
        0
    } else if d.y != 0 {
        1
    } else {
        2
    };
    Some((
        (a, p[(a + 1) % 3], p[(a + 2) % 3]),
        p[a].min(q[a]),
        p[a].max(q[a]),
    ))
}

fn cover_mask(edges: &[Edge], e: Edge) -> u32 {
    let min = e.lo - 1;
    let max = e.hi + 1;
    let mut covered = 0;
    for n in edges {
        if n.lo >= max {
            break;
        }
        if n.hi > min && n.normal == e.normal && n.inward == -e.inward {
            let a = n.lo.max(min) - min;
            let b = n.hi.min(max) - min;
            covered |= ((1u32 << b) - 1) ^ ((1u32 << a) - 1);
        }
    }
    covered
}

/// The flags table indexes the actual 4 B source address. Each byte holds the
/// four A bits followed by the four B bits; non-mesh words remain zero.
pub(crate) fn flags(config: StoreConfig, snap: &Snapshot) -> Result<(Vec<u32>, EdgeStats)> {
    let arena_words = slot_base(config) + 20 * config.slots;
    let stride = arena_words + 64 * config.blocks;
    let mut data = vec![0u32; stride.div_ceil(4) as usize];
    let index = |a: u32| (a & !MICRO) + if a & MICRO != 0 { arena_words } else { 0 };
    let mut lines: BTreeMap<Line, Vec<Edge>> = BTreeMap::new();
    let mut stats = EdgeStats::default();
    for (&p, s) in &snap.slots {
        for i in 0..s.words.len() {
            let prim = record(config, 0, p, s, i)?;
            let normal = prim
                .normal()
                .ok_or_else(|| Error::new("unknown normal in published mesh"))?;
            if let Some(q) = prim.quad() {
                stats.quads += 1;
                let [_, u, v] = q.axes();
                let [a, b, c, d] = q.corners();
                for (bit, lo, hi, axis, sign) in [
                    (0, a, d, u, 1),
                    (1, b, c, u, -1),
                    (2, a, b, v, 1),
                    (3, d, c, v, -1),
                ] {
                    let (line, lo, hi) =
                        segment(lo, hi).ok_or_else(|| Error::new("empty axis edge"))?;
                    let mut inward = IVec3::ZERO;
                    inward[axis] = sign;
                    lines.entry(line).or_default().push(Edge {
                        lo,
                        hi,
                        normal,
                        inward,
                        address: prim.address,
                        flag: 1 << bit,
                    });
                }
            } else {
                let t = prim
                    .triangle()
                    .ok_or_else(|| Error::new("bad published triangle ID"))?;
                for j in 0..3 {
                    let a = t[j];
                    let b = t[(j + 1) % 3];
                    let c = t[(j + 2) % 3];
                    if let Some((line, lo, hi)) = segment(a, b) {
                        let mut inward = (c - a).signum();
                        inward[line.0] = 0;
                        lines.entry(line).or_default().push(Edge {
                            lo,
                            hi,
                            normal,
                            inward,
                            address: prim.address,
                            flag: 0,
                        });
                    }
                }
            }
        }
    }
    // Four extension bits in the second nibble (lo/hi extending join coverage);
    // they are used temporarily to hold corner witness on both ends of each edge.
    let mut reaches = std::collections::HashMap::<u32, u8>::new();
    for edges in lines.values_mut() {
        edges.sort_unstable_by_key(|e| (e.lo, e.hi));
        for &edge in edges.iter().filter(|e| e.flag != 0) {
            // M1 width/height <=8, so earlier than lo−9 cannot overlap/meet.
            let candidates = &edges[edges.partition_point(|e| e.lo < edge.lo - 9)..];
            let n = (edge.hi - edge.lo) as u32;
            let covered = cover_mask(candidates, edge);
            let has_exact_opposite = candidates.iter().take_while(|f| f.lo <= edge.lo).any(|f| {
                f.lo == edge.lo
                    && f.hi == edge.hi
                    && f.normal == edge.normal
                    && f.inward == -edge.inward
            });
            let a = !has_exact_opposite
                && (covered & (((1u32 << n) - 1) << 1)) == (((1u32 << n) - 1) << 1);
            let t = candidates.iter().take_while(|f| f.lo < edge.hi).any(|f| {
                f.normal.cross(edge.normal) != IVec3::ZERO
                    && f.hi > edge.lo
                    && ((edge.lo < f.lo && f.lo < edge.hi) || (edge.lo < f.hi && f.hi < edge.hi))
            });
            let w = index(edge.address);
            let shift = 8 * (w & 3);
            if a {
                stats.coplanar_edges += 1;
                data[(w / 4) as usize] |= u32::from(edge.flag) << shift;
                let side = edge.flag.trailing_zeros();
                let reach =
                    u8::from(covered & 1 != 0) | (u8::from(covered & (1 << (n + 1)) != 0) << 1);
                *reaches.entry(w).or_default() |= reach << (2 * side);
            }
            if t {
                stats.noncoplanar_t_edges += 1;
            }
            if t {
                data[(w / 4) as usize] |= u32::from(edge.flag) << (shift + 4);
            }
        }
    }
    for (w, reach) in reaches {
        let raw = &mut data[(w / 4) as usize];
        let shift = 8 * (w & 3);
        let mut m = (*raw >> shift) & 15;
        for (u, v, u_end, v_end) in [(0, 2, 0, 0), (0, 3, 1, 0), (1, 2, 0, 1), (1, 3, 1, 1)] {
            let joined = 1 << u | 1 << v;
            if m & joined == joined && reach & (1 << (2 * u + u_end) | 1 << (2 * v + v_end)) == 0 {
                m &= !(1 << v);
                stats.a_corner_suppressions += 1;
            }
        }
        *raw = (*raw & !(15 << shift)) | (m << shift) | (m << (shift + 4));
        // Do not re-enable a suppressed coplanar corner in B unless the
        // suppressed edge was independently marked as a noncoplanar T.
    }
    for &w in &data {
        stats.a_enabled += u64::from((w & 0x0f0f_0f0f).count_ones());
        stats.b_enabled += u64::from((w & 0xf0f0_f0f0).count_ones());
    }
    Ok((data, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_coplanar_intervals_and_a_noncoplanar_t_edge() {
        let config = StoreConfig {
            logical: 1,
            slots: 1,
            blocks: 1,
        };
        let q = |xyz: [u32; 3], d: u32, w: u32, h: u32| {
            xyz[0] | xyz[1] << 4 | xyz[2] << 8 | (w - 1) << 12 | (h - 1) << 15 | d << 18
        };
        let words = vec![
            q([0, 0, 0], 2, 1, 2),
            q([2, 0, 0], 2, 1, 2),
            q([0, 0, 0], 5, 4, 1),
            q([0, 1, 0], 5, 2, 1),
            q([2, 1, 0], 5, 2, 1),
        ];
        let mut snap = Snapshot {
            revision: 1,
            slots: BTreeMap::new(),
            usage: Default::default(),
        };
        snap.slots.insert(
            [0, 0, 0],
            SlotData {
                physical_id: 1,
                node16: [0; 4],
                directions: [0, 0, 2, 0, 0, 3],
                slopes: 0,
                words,
                blocks: Vec::new(),
            },
        );
        let (data, stats) = flags(config, &snap).unwrap();
        let index = slot_base(config) + 12 + 2;
        let bits = (data[(index / 4) as usize] >> (index % 4 * 8)) & 255;
        assert_eq!(
            bits & 0b00001100,
            0b00001000,
            "A sees the whole coplanar edge only"
        );
        assert_eq!(
            bits & 0b11000000,
            0b11000000,
            "B also sees the noncoplanar split endpoint"
        );
        assert!(stats.noncoplanar_t_edges > 0);
    }
}
