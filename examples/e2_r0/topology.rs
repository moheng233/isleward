//! Integer geometry only: census of same-entity shared edge subdivisions.
use crate::{Result, mesh::chunk};
use glam::IVec3;
use std::collections::HashMap;
use voxel_render::gpu::e2_resolve::Primitive;

#[derive(Clone, Copy, Debug, Default)]
pub struct Cuts {
    /// [same-plane same Chunk8, same-plane cross Chunk8, fold same, fold cross].
    /// Each lane is one of the four oriented rectangle perimeter edges.
    /// Bit k is the integer point lo+k, strictly inside the edge.
    pub shared: [[u8; 4]; 4],
    pub cross_node: [u8; 4],
    pub point_only: [u8; 4],
    pub forced_any_boundary: [u8; 4],
    /// Initial local cost only, before closing new T contacts on the line.
    pub forced_shared_cross: [u8; 4],
    pub forced_cross_closure: [u8; 4],
    pub old_a: u8,
    pub old_non: u8,
    pub old_flags: u8,
    reach: u8,
}

pub fn union(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    std::array::from_fn(|i| a[i] | b[i])
}

#[derive(Default)]
pub struct Audit {
    pub overlapping_pairs: u64,
    pub local_force_mismatch_pairs: u64,
    pub local_force_mismatch_pair_sites: u64,
}

impl Cuts {
    pub fn demand(self) -> [u8; 4] {
        self.shared.into_iter().fold([0; 4], union)
    }
}

#[derive(Clone, Copy)]
struct Edge {
    primitive: usize,
    quad_side: Option<usize>,
    lo: i32,
    hi: i32,
    normal: IVec3,
    inward: IVec3,
}

type Line = (usize, i32, i32);

fn axis_line(a: IVec3, b: IVec3) -> Option<(Line, i32, i32)> {
    let d = a - b;
    let axis = (0..3).find(|&i| d[i] != 0)?;
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    (d[u] == 0 && d[v] == 0).then_some((
        (axis, a[u], a[v]),
        a[axis].min(b[axis]),
        a[axis].max(b[axis]),
    ))
}

fn at_line((a, u, v): Line, offset: i32) -> IVec3 {
    let mut p = IVec3::ZERO;
    p[a] = offset;
    p[(a + 1) % 3] = u;
    p[(a + 2) % 3] = v;
    p
}

fn bits_between(lo: i32, hi: i32) -> u32 {
    ((1 << hi) - 1) ^ ((1 << lo) - 1)
}

pub fn analyze(prims: &[Primitive]) -> Result<(Vec<Cuts>, Audit)> {
    let mut lines = HashMap::<Line, Vec<Edge>>::new();
    let mut vertices = HashMap::<IVec3, Vec<usize>>::new();
    let owners: Vec<_> = prims.iter().map(|p| chunk(p.source(), 8)).collect();
    let mut out = vec![Cuts::default(); prims.len()];
    let mut audit = Audit::default();
    for (i, &p) in prims.iter().enumerate() {
        if p.entity != prims[0].entity {
            return Err("split census must be per entity".into());
        }
        let normal = p.normal().ok_or("missing published normal")?;
        if let Some(q) = p.quad() {
            let [_, u, v] = q.axes();
            let [a, b, c, d] = q.corners();
            for corner in [a, b, c, d] {
                vertices.entry(corner).or_default().push(i);
            }
            for (side, (a, b, inward)) in [
                (a, d, IVec3::AXES[u]),
                (b, c, -IVec3::AXES[u]),
                (a, b, IVec3::AXES[v]),
                (d, c, -IVec3::AXES[v]),
            ]
            .into_iter()
            .enumerate()
            {
                let (line, lo, hi) = axis_line(a, b).ok_or("rectangle edge is not axis-aligned")?;
                if !(1..=8).contains(&(hi - lo)) {
                    return Err("rectangle edge outside Chunk8 domain".into());
                }
                lines.entry(line).or_default().push(Edge {
                    primitive: i,
                    quad_side: Some(side),
                    lo,
                    hi,
                    normal,
                    inward,
                });
            }
        } else {
            let t = p.triangle().ok_or("bad packed template triangle")?;
            for v in t {
                vertices.entry(v).or_default().push(i);
            }
            for j in 0..3 {
                let (a, b, c) = (t[j], t[(j + 1) % 3], t[(j + 2) % 3]);
                if a == b || (a - b).abs().max_element() > 1 {
                    return Err(
                        "a template edge is degenerate or may contain integer interior points"
                            .into(),
                    );
                }
                if let Some((line, lo, hi)) = axis_line(a, b) {
                    let mut inward = (c - a).signum();
                    inward[line.0] = 0;
                    lines.entry(line).or_default().push(Edge {
                        primitive: i,
                        quad_side: None,
                        lo,
                        hi,
                        normal,
                        inward,
                    });
                }
            }
        }
    }
    for (line, intervals) in &mut lines {
        intervals.sort_unstable_by_key(|e| (e.lo, e.hi));
        for &edge in intervals.iter().filter(|e| e.quad_side.is_some()) {
            let side = edge.quad_side.unwrap();
            let target = &mut out[edge.primitive];
            let owner = owners[edge.primitive];
            let node = prims[edge.primitive].node_cell;
            let count = edge.hi - edge.lo;
            let wide_lo = edge.lo - 1;
            let wide_hi = edge.hi + 1;
            let mut cover = 0u32;
            let mut exact = false;
            let start = intervals.partition_point(|e| e.lo < wide_lo - 8);
            let mut shared_cross = false;
            for &other in intervals[start..].iter().take_while(|e| e.lo < wide_hi) {
                if other.primitive == edge.primitive || other.hi <= wide_lo {
                    continue;
                }
                if edge.normal == other.normal && edge.inward == -other.inward {
                    cover |= bits_between(
                        other.lo.max(wide_lo) - wide_lo,
                        other.hi.min(wide_hi) - wide_lo,
                    );
                    exact |= (edge.lo, edge.hi) == (other.lo, other.hi);
                }
                if other.hi <= edge.lo || other.lo >= edge.hi {
                    continue;
                }
                let cross = owners[other.primitive] != owner;
                shared_cross |= cross;
                let fold = other.normal.cross(edge.normal) != IVec3::ZERO;
                let kind = 2 * usize::from(fold) + usize::from(cross);
                for endpoint in [other.lo, other.hi] {
                    if edge.lo < endpoint && endpoint < edge.hi {
                        let bit = 1 << (endpoint - edge.lo);
                        target.shared[kind][side] |= bit;
                        if prims[other.primitive].node_cell != node {
                            target.cross_node[side] |= bit;
                        }
                        if fold {
                            target.old_non |= 1 << side;
                        }
                    }
                }
            }
            if !exact && (cover & bits_between(1, count + 1)) == bits_between(1, count + 1) {
                target.old_a |= 1 << side;
                target.reach |= (u8::from(cover & 1 != 0)
                    | (u8::from(cover & (1 << (count + 1)) != 0) << 1))
                    << (2 * side);
            }
            let demand = target.demand()[side];
            let interior = bits_between(1, count) as u8;
            for k in 1..count {
                if demand & (1 << k) == 0
                    && vertices
                        .get(&at_line(*line, edge.lo + k))
                        .is_some_and(|vs| vs.iter().any(|&p| p != edge.primitive))
                {
                    target.point_only[side] |= 1 << k;
                }
            }
            target.forced_shared_cross[side] = if shared_cross { interior } else { demand };
            target.forced_any_boundary[side] =
                if line.1.rem_euclid(8) == 0 || line.2.rem_euclid(8) == 0 {
                    interior
                } else {
                    demand
                };
            if shared_cross && target.forced_shared_cross[side] != target.forced_any_boundary[side]
            {
                return Err("positive-length cross-Chunk8 edge not on a chunk plane".into());
            }
        }
        // A local force policy can introduce new sites on the other end of a
        // long edge. Closing it cannot introduce any new coordinate along
        // this line: insert all its seed sites into every covering edge.
        let mut seeds = Vec::new();
        for edge in intervals.iter().filter(|e| e.quad_side.is_some()) {
            let side = edge.quad_side.unwrap();
            let c = out[edge.primitive];
            let new = c.forced_shared_cross[side] & !c.demand()[side];
            for k in 1..edge.hi - edge.lo {
                if new & (1 << k) != 0 {
                    seeds.push(edge.lo + k);
                }
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        for edge in intervals.iter().filter(|e| e.quad_side.is_some()) {
            let side = edge.quad_side.unwrap();
            let c = &mut out[edge.primitive];
            let i = seeds.partition_point(|&k| k <= edge.lo);
            c.forced_cross_closure[side] = c.demand()[side];
            for &k in seeds[i..].iter().take_while(|&&k| k < edge.hi) {
                c.forced_cross_closure[side] |= 1 << (k - edge.lo);
            }
        }
        for (i, &edge) in intervals.iter().enumerate() {
            for &other in intervals[i + 1..].iter().take_while(|e| e.lo < edge.hi) {
                if edge.primitive == other.primitive {
                    continue;
                }
                let (lo, hi) = (edge.lo.max(other.lo), edge.hi.min(other.hi));
                if lo >= hi {
                    continue;
                }
                audit.overlapping_pairs += 1;
                let mut mismatch = false;
                for k in lo..=hi {
                    let masks = |e: Edge| {
                        if k == e.lo || k == e.hi {
                            return [true; 4];
                        }
                        let s = e
                            .quad_side
                            .expect("template edge is unit length on an axis");
                        let c = out[e.primitive];
                        [
                            c.demand()[s],
                            c.forced_shared_cross[s],
                            c.forced_cross_closure[s],
                            c.forced_any_boundary[s],
                        ]
                        .map(|v| v & (1 << (k - e.lo)) != 0)
                    };
                    let [d1, l1, c1, f1] = masks(edge);
                    let [d2, l2, c2, f2] = masks(other);
                    if d1 != d2 || c1 != c2 || f1 != f2 {
                        return Err(format!(
                            "nonconforming shared-edge schedule at {line:?} coordinate {k}"
                        )
                        .into());
                    }
                    if l1 != l2 {
                        mismatch = true;
                        audit.local_force_mismatch_pair_sites += 1;
                    }
                }
                audit.local_force_mismatch_pairs += u64::from(mismatch);
            }
        }
    }
    for target in &mut out {
        // Independent comparison with the old A/B table, not the R2 policy.
        let mut a = target.old_a;
        for (u, v, eu, ev) in [(0, 2, 0, 0), (0, 3, 1, 0), (1, 2, 0, 1), (1, 3, 1, 1)] {
            let joined = (1 << u) | (1 << v);
            if a & joined == joined
                && target.reach & ((1 << (2 * u + eu)) | (1 << (2 * v + ev))) == 0
            {
                a &= !(1 << v);
            }
        }
        target.old_flags = a | ((a | target.old_non) << 4);
    }
    Ok((out, audit))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(at: IVec3, d: u32, w: u32, h: u32) -> Primitive {
        let node_cell = chunk(at, 16) * 16;
        let c = (at - node_cell).to_array().map(|x| x as u32);
        Primitive {
            entity: 0,
            node_cell,
            word: c[0] | c[1] << 4 | c[2] << 8 | (w - 1) << 12 | (h - 1) << 15 | d << 18,
            slope: false,
            address: 0,
            physical: 0,
        }
    }

    #[test]
    fn shared_targets_deduplicate_endpoints_without_losing_witness_kinds() {
        let q = [
            p(IVec3::new(-8, -1, -1), 5, 4, 1),
            p(IVec3::new(-8, 0, -1), 5, 2, 1),
            p(IVec3::new(-6, 0, -1), 5, 2, 1),
            p(IVec3::new(-6, -1, 0), 3, 1, 1),
        ];
        // Last primitive's positive-Y edge runs along X on Y=Z=0.
        let s = analyze(&q).unwrap().0[0];
        assert_eq!(s.shared[1][3], 1 << 2);
        assert_eq!(s.shared[3][3], (1 << 2) | (1 << 3));
        assert_eq!(s.cross_node[3], (1 << 2) | (1 << 3));
        assert_eq!(s.demand()[3], (1 << 2) | (1 << 3));
        assert_eq!(s.forced_shared_cross[3], 0b1110);
        assert_eq!(s.forced_any_boundary[3], 0b1110);
        assert_ne!(s.old_flags & 0x80, 0);
    }

    #[test]
    fn shorter_aligned_edge_can_be_a_expanded_but_not_need_a_split() {
        let q = [
            p(IVec3::new(0, 0, 0), 5, 4, 1),
            p(IVec3::new(0, 1, 0), 5, 2, 1),
            p(IVec3::new(2, 1, 0), 5, 2, 1),
        ];
        let (s, _) = analyze(&q).unwrap();
        assert_eq!(s[0].demand()[3], 1 << 2);
        assert_eq!(s[1].demand()[2], 0);
        assert_ne!(s[1].old_a & (1 << 2), 0);
        assert_eq!(s[0].forced_shared_cross[3], 1 << 2);
    }

    #[test]
    fn strict_interiors_exclude_point_only_and_shared_ends() {
        let q = [
            p(IVec3::new(1, 1, 1), 5, 4, 1),
            // Y-normal face intersects Z=2 only at its high YZ corner along X;
            // this alternative uses an X-normal face so neither edge follows X.
            p(IVec3::new(3, 2, 2), 0, 1, 1),
            p(IVec3::new(5, 2, 2), 0, 1, 1),
        ];
        let s = analyze(&q).unwrap().0[0];
        assert_eq!(s.demand(), [0; 4]);
        assert_eq!(s.point_only[3], 1 << 2);
        assert_eq!(s.forced_any_boundary, [0; 4]);
    }

    #[test]
    fn force_cross_only_locally_can_create_a_t_that_closure_repairs() {
        let q = [
            p(IVec3::new(0, 0, 7), 5, 8, 1),
            p(IVec3::new(0, 1, 8), 2, 1, 4),
            p(IVec3::new(4, 1, 7), 5, 4, 1),
        ];
        // A's [0,4] shares a Chunk8 boundary with B; [4,8] joins C in
        // A's own chunk. The one-sided force on A introduces X=5,6,7.
        let (s, witness) = analyze(&q).unwrap();
        assert_eq!(s[0].demand()[3], 1 << 4);
        assert_eq!(s[0].forced_shared_cross[3], 0b1111_1110);
        assert_eq!(s[2].forced_shared_cross[2], 0);
        assert_eq!(s[2].forced_cross_closure[2], 0b1110);
        assert_eq!(s[2].forced_any_boundary[2], 0b1110);
        assert_eq!(witness.local_force_mismatch_pairs, 1);
        assert_eq!(witness.local_force_mismatch_pair_sites, 3);
    }

    #[test]
    fn integer_perimeter_bisection_achieves_two_plus_sites_without_degenerates() {
        use glam::IVec2;
        let corners = [
            IVec2::ZERO,
            IVec2::new(8, 0),
            IVec2::splat(8),
            IVec2::new(0, 8),
        ];
        for edge_mask in 0..16 {
            for samples in [0b0001_0000u8, 0b1100_0110, 0b1111_1110] {
                let [a, b, c, d] = corners;
                let mut mesh = vec![[a, b, c], [a, c, d]];
                for side in 0..4 {
                    if edge_mask & (1u32 << side) == 0 {
                        continue;
                    }
                    let (mut lo, hi) = (corners[side], corners[(side + 1) % 4]);
                    let step = (hi - lo) / 8;
                    for k in 1..8 {
                        if samples & (1 << k) == 0 {
                            continue;
                        }
                        let next = corners[side] + step * k;
                        let (idx, j) = mesh
                            .iter()
                            .enumerate()
                            .find_map(|(i, t)| {
                                (0..3)
                                    .find(|&j| t[j] == lo && t[(j + 1) % 3] == hi)
                                    .map(|j| (i, j))
                            })
                            .expect(
                                "exactly one existing triangle incident on each boundary segment",
                            );
                        let far = mesh[idx][(j + 2) % 3];
                        mesh[idx] = [lo, next, far];
                        mesh.push([next, hi, far]);
                        lo = next;
                    }
                }
                assert_eq!(
                    mesh.len(),
                    2 + ((edge_mask as u32).count_ones() * samples.count_ones()) as usize
                );
                let mut doubled_area = 0;
                for [a, b, c] in mesh {
                    let area = (b - a).perp_dot(c - a);
                    assert!(area > 0);
                    doubled_area += area;
                }
                assert_eq!(doubled_area, 2 * 8 * 8);
            }
        }
    }
}
