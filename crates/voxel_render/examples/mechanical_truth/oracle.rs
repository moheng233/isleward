//! f64 oracle: no Arena lookup, DDA, MeshCell geometry, SHAPE_FACES or shader
//! planes. Build the four canonical closed polyhedra from lattice corners, then
//! reflect/swap axes. Cancellation of opposing contact triangles gives the
//! boundary of the opaque union, even if the eye or near plane is inside it.
//!
//! E1 独立真值（MiniMax）：本文件是 src/gpu/tree64/tests/reference.rs 的副本
//! （生成时 sha256 = 43e5b2ce8d4627114ded1552e69c3729613e4c741a3988506cf73eace8bdc699，
//! selftest 每次重新核对），仅放宽可见性；文件末尾的扩展段（crossing / resolve / BVH）
//! 只做候选裁剪与取证，不改动以上任何逐三角形算术。

use glam::{DVec3, IVec3};
use voxel::{ModelVersion, Symbol};

use super::super::draw::{FAR, NEAR};
use crate::scene::METERS_PER_VOXEL;

pub const NORMALS: [[i32; 3]; 14] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [1, 0, 1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, 1],
    [1, 0, -1],
    [-1, 0, -1],
    [0, 1, -1],
    [0, -1, -1],
];

pub fn classify(n: DVec3) -> u8 {
    NORMALS
        .iter()
        .map(|&v| n.dot(IVec3::from_array(v).as_dvec3().normalize()))
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0 as u8
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub depth: f64,
    pub material: u8,
    pub face: u8,
    pub normal: DVec3,
    // A has no native voxel field. B vs oracle verifies this additional field.
    pub voxel: Option<IVec3>,
}

pub struct Ray {
    pub eye: DVec3,
    pub dir: DVec3,
    pub right: DVec3,
    pub down: DVec3,
}

pub struct Triangle {
    pub p: [DVec3; 3],
    pub normal: DVec3,
    pub edge_in: [DVec3; 3],
    pub unit: DVec3,
    pub face: u8,
    pub voxel: IVec3,
    pub material: u8,
}

pub struct Oracle(pub Vec<Triangle>);

impl Oracle {
    pub fn new(model: &ModelVersion) -> Self {
        let mut out = Self(Vec::new());
        model.for_each_block(|block, slot| {
            let bounds = slot.block_aabb(block);
            for z in bounds.min.z..=bounds.max.z {
                for y in bounds.min.y..=bounds.max.y {
                    for x in bounds.min.x..=bounds.max.x {
                        let p = IVec3::new(x, y, z);
                        let s = model.symbol_at(p);
                        if !s.is_air() {
                            out.voxel(p, s);
                        }
                    }
                }
            }
        });
        out
    }

    fn voxel(&mut self, cell: IVec3, symbol: Symbol) {
        let s = symbol.shape();
        let ceiling = match s {
            1 => [1, 1, 1, 1],
            2..=9 => [1, 0, 0, 1],
            10..=17 => [1, 0, 0, 0],
            18..=25 => [1, 1, 0, 1],
            _ => panic!("shape {s}"),
        };
        let mut vertices = [DVec3::ZERO; 8];
        let variant = s.saturating_sub(2) % 8;
        let swap = (2..=9).contains(&s) && variant % 4 >= 2;
        let flip_x = s != 1 && variant % 2 != 0;
        let flip_y = s >= 10 && variant % 4 >= 2;
        let flip_z = s != 1 && variant >= 4;
        for (i, [x, y]) in [[0, 0], [1, 0], [1, 1], [0, 1]].into_iter().enumerate() {
            for (j, z) in [(i, 0), (i + 4, ceiling[i])] {
                let mut p = IVec3::new(
                    if flip_x { 1 - x } else { x },
                    if flip_y { 1 - y } else { y },
                    if flip_z { 1 - z } else { z },
                );
                if swap {
                    p = IVec3::new(p.y, p.x, p.z);
                }
                vertices[j] = (cell + p).as_dvec3();
            }
        }
        let mut add = |a: usize, mut b: usize, mut c: usize| {
            if swap ^ flip_x ^ flip_y ^ flip_z {
                std::mem::swap(&mut b, &mut c);
            }
            let p = [vertices[a], vertices[b], vertices[c]];
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            let Some(unit) = normal.try_normalize() else {
                return;
            };
            let edge_in = std::array::from_fn(|i| normal.cross(p[(i + 1) % 3] - p[i]));
            self.0.push(Triangle {
                p,
                normal,
                edge_in,
                unit,
                face: classify(unit),
                voxel: cell,
                material: symbol.material(),
            });
        };
        add(0, 2, 1);
        add(0, 3, 2);
        add(4, 5, 6);
        add(4, 6, 7);
        for i in 0..4 {
            let j = (i + 1) % 4;
            add(i, j, j + 4);
            add(i, j + 4, i + 4);
        }
    }

    pub fn trace(&self, ray: &Ray) -> Option<Sample> {
        let mut crossings = Vec::new();
        for tri in &self.0 {
            let den = tri.normal.dot(ray.dir);
            if den == 0. {
                continue;
            }
            let t = tri.normal.dot(tri.p[0] - ray.eye) / den;
            let meters = t * METERS_PER_VOXEL;
            if !(NEAR..FAR).contains(&meters) {
                continue;
            }
            let p = ray.eye + ray.dir * t;
            let dx = ray.right - ray.dir * (tri.normal.dot(ray.right) / den);
            let dy = ray.down - ray.dir * (tri.normal.dot(ray.down) / den);
            // Only f64 evaluation roundoff at an exact shared edge uses this
            // symbolic tie. No pixel is excluded, including silhouettes.
            let roundoff = 32. * f64::EPSILON * (1. + ray.eye.abs().max_element() + t.abs());
            if !(0..3).all(|i| {
                let e = tri.edge_in[i];
                let side = e.dot(p - tri.p[i]);
                if side.abs() > roundoff {
                    return side > 0.;
                }
                let dx = e.dot(dx);
                if dx.abs() > 32. * f64::EPSILON {
                    return dx > 0.;
                }
                e.dot(dy) >= 0.
            }) {
                continue;
            }
            crossings.push((t, den < 0., tri));
        }
        crossings.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.2.voxel.to_array().cmp(&b.2.voxel.to_array()))
                .then(a.2.face.cmp(&b.2.face))
        });
        for &(t, front, tri) in &crossings {
            if !front {
                continue;
            }
            if tri.face < 6
                && crossings.iter().any(|&(other, front, b)| {
                    !front
                        && b.face == (tri.face ^ 1)
                        && b.voxel == tri.voxel + IVec3::from_array(NORMALS[usize::from(tri.face)])
                        && (t - other).abs() <= 32. * f64::EPSILON * t.abs().max(1.)
                })
            {
                continue;
            }
            let meters = t * METERS_PER_VOXEL;
            return Some(Sample {
                depth: NEAR * (FAR - meters) / (meters * (FAR - NEAR)),
                material: tri.material,
                face: tri.face,
                normal: tri.unit,
                voxel: Some(tri.voxel),
            });
        }
        None
    }
}

// ---------------------------------------------------------------------------
// E1 扩展段（MiniMax）。以上与 reference.rs 相同；以下只做候选裁剪与取证。
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Crossing<'a> {
    pub t: f64,
    pub front: bool,
    pub tri: &'a Triangle,
    /// 命中点到最近三角形边的面内距离（体素单位）。
    pub edge_margin: f64,
    /// 至少一条边落在 roundoff 内（由符号 tie 规则裁决）。
    pub edge_tie: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f64,
    pub sample: Sample,
    pub edge_margin: f64,
    pub edge_tie: bool,
    /// 与命中点最近的另一 crossing 的 |Δt|（体素单位）；没有则为 INFINITY。
    pub alt_gap: f64,
    /// 命中前因接触面抵消而跳过的 front crossing 数。
    pub cancelled: u32,
}

impl Oracle {
    pub fn sample(t: f64, tri: &Triangle) -> Sample {
        let meters = t * METERS_PER_VOXEL;
        Sample {
            depth: NEAR * (FAR - meters) / (meters * (FAR - NEAR)),
            material: tri.material,
            face: tri.face,
            normal: tri.unit,
            voxel: Some(tri.voxel),
        }
    }

    /// `trace` 循环体的逐运算副本；额外记录边距。
    pub fn crossing_clip<'a>(tri: &'a Triangle, ray: &Ray, near: f64, far: f64) -> Option<Crossing<'a>> {
        let den = tri.normal.dot(ray.dir);
        if den == 0. {
            return None;
        }
        let t = tri.normal.dot(tri.p[0] - ray.eye) / den;
        let meters = t * METERS_PER_VOXEL;
        if !(near..far).contains(&meters) {
            return None;
        }
        let p = ray.eye + ray.dir * t;
        let dx = ray.right - ray.dir * (tri.normal.dot(ray.right) / den);
        let dy = ray.down - ray.dir * (tri.normal.dot(ray.down) / den);
        let roundoff = 32. * f64::EPSILON * (1. + ray.eye.abs().max_element() + t.abs());
        let mut margin = f64::INFINITY;
        let mut edge_tie = false;
        let mut accepted = true;
        for i in 0..3 {
            let e = tri.edge_in[i];
            let side = e.dot(p - tri.p[i]);
            margin = margin.min(side.abs() / e.length());
            if side.abs() > roundoff {
                accepted &= side > 0.;
            } else {
                edge_tie = true;
                let ex = e.dot(dx);
                if ex.abs() > 32. * f64::EPSILON {
                    accepted &= ex > 0.;
                } else {
                    accepted &= e.dot(dy) >= 0.;
                }
            }
        }
        accepted.then_some(Crossing {
            t,
            front: den < 0.,
            tri,
            edge_margin: margin,
            edge_tie,
        })
    }

    pub fn crossing<'a>(tri: &'a Triangle, ray: &Ray) -> Option<Crossing<'a>> {
        Self::crossing_clip(tri, ray, NEAR, FAR)
    }

    /// `trace` 排序与选取循环的逐运算副本；返回 (命中下标, 被抵消的 front 数)。
    pub fn resolve(crossings: &mut [Crossing<'_>]) -> Option<(usize, u32)> {
        crossings.sort_by(|a, b| {
            a.t.total_cmp(&b.t)
                .then_with(|| a.tri.voxel.to_array().cmp(&b.tri.voxel.to_array()))
                .then(a.tri.face.cmp(&b.tri.face))
        });
        let mut cancelled = 0;
        for (i, c) in crossings.iter().enumerate() {
            if !c.front {
                continue;
            }
            if c.tri.face < 6
                && crossings.iter().any(|o| {
                    !o.front
                        && o.tri.face == (c.tri.face ^ 1)
                        && o.tri.voxel
                            == c.tri.voxel + IVec3::from_array(NORMALS[usize::from(c.tri.face)])
                        && (c.t - o.t).abs() <= 32. * f64::EPSILON * c.t.abs().max(1.)
                })
            {
                cancelled += 1;
                continue;
            }
            return Some((i, cancelled));
        }
        None
    }

    pub fn trace_with_clip(&self, ray: &Ray, near: f64, far: f64) -> Option<Hit> {
        let mut crossings: Vec<Crossing<'_>> = self
            .0
            .iter()
            .filter_map(|tri| Self::crossing_clip(tri, ray, near, far))
            .collect();
        Self::hit(&mut crossings)
    }

    pub fn trace_bvh_with_clip(
        &self,
        bvh: &Bvh,
        ray: &Ray,
        near: f64,
        far: f64,
    ) -> Option<Hit> {
        let mut crossings = self.collect_clip(bvh, ray, near, far);
        Self::hit(&mut crossings)
    }

    fn collect_clip<'a>(
        &'a self,
        bvh: &Bvh,
        ray: &Ray,
        near: f64,
        far: f64,
    ) -> Vec<Crossing<'a>> {
        let mut out = Vec::new();
        if bvh.nodes.is_empty() {
            return out;
        }
        let eye = ray.eye.to_array();
        let dir = ray.dir.to_array();
        let t_max = far / METERS_PER_VOXEL;
        let t_min = near / METERS_PER_VOXEL;
        let mut stack = Vec::with_capacity(64);
        stack.push(0u32);
        while let Some(i) = stack.pop() {
            let node = &bvh.nodes[i as usize];
            let Some((a, b)) = slab(&node.lo, &node.hi, &eye, &dir) else {
                continue;
            };
            if a > t_max || b < t_min {
                continue;
            }
            if node.left == u32::MAX {
                for &(_, start, end) in &bvh.voxels[node.start as usize..node.end as usize] {
                    for tri in &self.0[start as usize..end as usize] {
                        if let Some(c) = Self::crossing_clip(tri, ray, near, far) {
                            out.push(c);
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        out
    }

    fn hit(crossings: &mut [Crossing<'_>]) -> Option<Hit> {
        let (i, cancelled) = Self::resolve(crossings)?;
        let c = crossings[i];
        let alt_gap = crossings
            .iter()
            .filter(|o| !std::ptr::eq(o.tri, c.tri))
            .map(|o| (o.t - c.t).abs())
            .fold(f64::INFINITY, f64::min);
        Some(Hit {
            t: c.t,
            sample: Self::sample(c.t, c.tri),
            edge_margin: c.edge_margin,
            edge_tie: c.edge_tie,
            alt_gap,
            cancelled,
        })
    }

    /// 全量三角形 + 扩展段循环体（selftest 用：与 `trace` 互证）。
    pub fn trace_full(&self, ray: &Ray) -> Option<Hit> {
        let mut crossings: Vec<Crossing<'_>> =
            self.0.iter().filter_map(|tri| Self::crossing(tri, ray)).collect();
        Self::hit(&mut crossings)
    }

    /// 候选裁剪后的等价 trace：只访问与射线相交的体素三角形。
    pub fn trace_bvh(&self, bvh: &Bvh, ray: &Ray) -> Option<Hit> {
        for shrink in [true, false] {
            let mut crossings = self.collect(bvh, ray, shrink);
            if let Some(hit) = Self::hit(&mut crossings) {
                return Some(hit);
            }
            if crossings.is_empty() {
                return None;
            }
        }
        None
    }

    fn collect<'a>(&'a self, bvh: &Bvh, ray: &Ray, shrink: bool) -> Vec<Crossing<'a>> {
        let mut out = Vec::new();
        if bvh.nodes.is_empty() {
            return out;
        }
        let eye = ray.eye.to_array();
        let dir = ray.dir.to_array();
        let eye_abs = ray.eye.abs().max_element();
        let mut t_max = FAR / METERS_PER_VOXEL;
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &bvh.nodes[stack[sp] as usize];
            let slack = 64. * f64::EPSILON * (1. + eye_abs + t_max.abs());
            let Some((t_in, t_out)) = slab(&node.lo, &node.hi, &eye, &dir) else {
                continue;
            };
            if t_in > t_max + slack || t_out < -slack {
                continue;
            }
            if node.left == u32::MAX {
                for &(_, start, end) in &bvh.voxels[node.start as usize..node.end as usize] {
                    for tri in &self.0[start as usize..end as usize] {
                        if let Some(c) = Self::crossing(tri, ray) {
                            if c.t <= t_max + slack {
                                out.push(c);
                                if shrink && c.front && c.t < t_max {
                                    t_max = c.t;
                                }
                            }
                        }
                    }
                }
            } else {
                let l = &bvh.nodes[node.left as usize];
                let r = &bvh.nodes[node.right as usize];
                let tl = slab(&l.lo, &l.hi, &eye, &dir).map_or(f64::INFINITY, |x| x.0);
                let tr = slab(&r.lo, &r.hi, &eye, &dir).map_or(f64::INFINITY, |x| x.0);
                let (near, far) = if tl <= tr {
                    (node.left, node.right)
                } else {
                    (node.right, node.left)
                };
                stack[sp] = far;
                stack[sp + 1] = near;
                sp += 2;
            }
        }
        out
    }
}

const BVH_LEAF: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct BvhNode {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub left: u32,
    pub right: u32,
    pub start: u32,
    pub end: u32,
}

/// 体素叶 BVH；盒已按 `pad` 外扩，只用于候选裁剪。
#[derive(Clone, Debug)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub voxels: Vec<(IVec3, u32, u32)>,
    pub pad: f64,
}

impl Bvh {
    pub fn build(triangles: &[Triangle]) -> Self {
        let mut voxels: Vec<(IVec3, u32, u32)> = Vec::new();
        for (i, tri) in triangles.iter().enumerate() {
            let i = i as u32;
            match voxels.last_mut() {
                Some(last) if last.0 == tri.voxel => last.2 = i + 1,
                _ => voxels.push((tri.voxel, i, i + 1)),
            }
        }
        let mut order: Vec<u32> = (0..voxels.len() as u32).collect();
        let mut nodes = Vec::with_capacity(voxels.len() / BVH_LEAF * 2 + 1);
        if !order.is_empty() {
            Self::build_node(&voxels, &mut order, 0, &mut nodes, 1e-6);
        }
        let voxels = order.into_iter().map(|v| voxels[v as usize]).collect();
        Self {
            nodes,
            voxels,
            pad: 1e-6,
        }
    }

    fn build_node(
        voxels: &[(IVec3, u32, u32)],
        order: &mut [u32],
        base: usize,
        nodes: &mut Vec<BvhNode>,
        pad: f64,
    ) -> u32 {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut clo = [f64::INFINITY; 3];
        let mut chi = [f64::NEG_INFINITY; 3];
        for &v in order.iter() {
            let cell = voxels[v as usize].0;
            for a in 0..3 {
                let c = f64::from(cell[a]);
                lo[a] = lo[a].min(c);
                hi[a] = hi[a].max(c + 1.);
                clo[a] = clo[a].min(c + 0.5);
                chi[a] = chi[a].max(c + 0.5);
            }
        }
        for a in 0..3 {
            lo[a] -= pad;
            hi[a] += pad;
        }
        let index = nodes.len() as u32;
        nodes.push(BvhNode {
            lo,
            hi,
            left: u32::MAX,
            right: u32::MAX,
            start: 0,
            end: 0,
        });
        if order.len() <= BVH_LEAF {
            nodes[index as usize].start = base as u32;
            nodes[index as usize].end = (base + order.len()) as u32;
            return index;
        }
        let axis = (0..3)
            .max_by(|&a, &b| (chi[a] - clo[a]).total_cmp(&(chi[b] - clo[b])))
            .unwrap();
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            voxels[a as usize].0[axis]
                .cmp(&voxels[b as usize].0[axis])
                .then(a.cmp(&b))
        });
        let (l, r) = order.split_at_mut(mid);
        let left = Self::build_node(voxels, l, base, nodes, pad);
        let right = Self::build_node(voxels, r, base + mid, nodes, pad);
        nodes[index as usize].left = left;
        nodes[index as usize].right = right;
        index
    }
}

/// 射线-盒 slab 测试；方向分量为零时按平行处理。
pub fn slab(lo: &[f64; 3], hi: &[f64; 3], eye: &[f64; 3], dir: &[f64; 3]) -> Option<(f64, f64)> {
    let mut t0 = f64::NEG_INFINITY;
    let mut t1 = f64::INFINITY;
    for a in 0..3 {
        if dir[a] == 0. {
            if eye[a] < lo[a] || eye[a] > hi[a] {
                return None;
            }
        } else {
            let inv = 1. / dir[a];
            let mut a0 = (lo[a] - eye[a]) * inv;
            let mut a1 = (hi[a] - eye[a]) * inv;
            if a0 > a1 {
                std::mem::swap(&mut a0, &mut a1);
            }
            t0 = t0.max(a0);
            t1 = t1.min(a1);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}
