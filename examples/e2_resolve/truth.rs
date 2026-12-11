//! E2 CPU oracle: immutable model symbols and isolated shape geometry only.
//!
//! A ray is `eye + dir * t` in world meters. For a perspective pixel, construct
//! `dir` with `dir.dot(camera_forward) == 1`, **without normalizing**; then `t`
//! is absolute view-forward depth. The half-open clip is `[near, far)` (the
//! far plane has the same reversed depth as the cleared attachment).

use std::sync::LazyLock;

use bootstarp_render::scene::RigidPose;
use glam::{DVec3, IVec3};
use voxel::model::I3Ops;
use voxel::{Aabb, BLOCK_SIZE, ModelVersion, SHAPE_TEMPLATES, Shape, Slot, Symbol};
use voxel_render::scene::METERS_PER_VOXEL;

const ROUND: f64 = 32. * f64::EPSILON;
const BLOCK: i64 = BLOCK_SIZE as i64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Index into the input model/pose arrays, not a GPU handle.
    pub entity: u32,
    pub voxel: IVec3,
    pub material: u8,
    /// Outward, unnormalized, in entity-local axes. Rotate and normalize in
    /// f64 if comparing with a world-space unit normal.
    pub normal: [i32; 3],
    pub meters: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Trace {
    pub hit: Option<Hit>,
    /// The clipped ray starts strictly within the opaque union of each model.
    /// No synthetic near cap, and no backfacing exit, is emitted in this case.
    pub start_inside: [bool; 2],
    /// The winning point lies on an original triangle edge (including a planar
    /// triangulation diagonal); no raster sample/top-left rule is being assumed.
    pub template_edge: bool,
    /// Different entity/voxel/normal owners qualify at the same depth within
    /// f64 roundoff. The lexicographically first owner wins deterministically.
    pub equal_depth: bool,
    /// A front axis face encountered during traversal was hidden by an opposing
    /// template covering the same point. Those faces are not external surfaces.
    pub coplanar_contact: bool,
    /// An examined axis-face contact lies on the edge of a partial neighbor
    /// template. This covers seams where closed-edge ownership can differ from
    /// a rasterizer's sample/top-left convention.
    pub contact_edge: bool,
}

pub struct Scene<'a> {
    models: [&'a ModelVersion; 2],
    poses: [RigidPose; 2],
    bounds: [Option<Aabb>; 2],
}

impl<'a> Scene<'a> {
    pub fn new(models: [&'a ModelVersion; 2], poses: &[RigidPose; 2]) -> Self {
        Self {
            models,
            poses: *poses,
            bounds: models.map(ModelVersion::aabb),
        }
    }

    pub fn trace(&self, eye: DVec3, dir: DVec3, near: f64, far: f64) -> Option<Hit> {
        self.trace_impl(eye, dir, near, far, false).hit
    }

    pub fn trace_detailed(&self, eye: DVec3, dir: DVec3, near: f64, far: f64) -> Trace {
        self.trace_impl(eye, dir, near, far, true)
    }

    fn trace_impl(&self, eye: DVec3, dir: DVec3, near: f64, far: f64, detailed: bool) -> Trace {
        let mut result = Trace::default();
        if !eye.is_finite()
            || !dir.is_finite()
            || dir == DVec3::ZERO
            || !near.is_finite()
            || near < 0.
            || far.is_nan()
            || near >= far
        {
            return result;
        }
        let clip = Span { lo: near, hi: far };
        for (entity, &model) in self.models.iter().enumerate() {
            let Some(bounds) = self.bounds[entity] else {
                continue;
            };
            let pose = self.poses[entity];
            let ray = Ray {
                o: pose.inverse_point(eye) / METERS_PER_VOXEL,
                d: (pose.rotation().conjugate() * dir) / METERS_PER_VOXEL,
            };
            if !ray.o.is_finite() || !ray.d.is_finite() || ray.d == DVec3::ZERO {
                continue;
            }
            let min = bounds.min.as_dvec3();
            let max = bounds.max.as_dvec3() + DVec3::ONE;
            let Some(span) = ray.slab(min, max, clip) else {
                continue;
            };
            let mut walker = Entity {
                model,
                ray,
                clip,
                entity: entity as u32,
                result: &mut result,
            };
            if detailed && !earlier(near, span.lo) {
                walker.result.start_inside[entity] = walker.inside(near);
            }
            if !walker.past(span.lo) {
                walker.blocks(span);
            }
        }
        result
    }
}

pub fn trace(
    models: [&ModelVersion; 2],
    poses: &[RigidPose; 2],
    eye: DVec3,
    dir: DVec3,
    near: f64,
    far: f64,
) -> Option<Hit> {
    Scene::new(models, poses).trace(eye, dir, near, far)
}

#[derive(Clone, Copy)]
struct Span {
    lo: f64,
    hi: f64,
}

impl Span {
    fn point(t: f64) -> Self {
        Self { lo: t, hi: t }
    }

    fn contains(self, t: f64) -> bool {
        !earlier(t, self.lo) && !earlier(self.hi, t)
    }
}

fn earlier(a: f64, b: f64) -> bool {
    a < b && (!a.is_finite() || !b.is_finite() || b - a > ROUND * a.abs().max(b.abs()).max(1.))
}

#[derive(Clone, Copy)]
struct Ray {
    o: DVec3,
    d: DVec3,
}

impl Ray {
    fn point(self, t: f64) -> DVec3 {
        self.d.mul_add(DVec3::splat(t), self.o)
    }

    fn epsilon(self, t: f64) -> DVec3 {
        ROUND * (DVec3::ONE + self.o.abs() + self.d.abs() * t.abs())
    }

    fn slab(self, min: DVec3, max: DVec3, mut span: Span) -> Option<Span> {
        for a in 0..3 {
            if self.d[a] == 0. {
                let eps = ROUND * (1. + self.o[a].abs());
                if self.o[a] < min[a] - eps || self.o[a] > max[a] + eps {
                    return None;
                }
                continue;
            }
            let lo = (min[a] - self.o[a]) / self.d[a];
            let hi = (max[a] - self.o[a]) / self.d[a];
            span.lo = span.lo.max(lo.min(hi));
            span.hi = span.hi.min(lo.max(hi));
            if earlier(span.hi, span.lo) || !span.lo.is_finite() {
                return None;
            }
        }
        span.hi = span.hi.max(span.lo);
        Some(span)
    }

    /// At a plane, the moving axis owns the forward cell; a stationary axis
    /// owns both incident cells for the interval. `alternate` also contains
    /// backward cells, for exact boundary/corner point queries.
    fn cells_at(self, t: f64, step: i64) -> ([i64; 3], [i64; 3]) {
        let scale = step as f64;
        let p = self.point(t) / scale;
        let eps = self.epsilon(t) / scale;
        let mut cell = [0; 3];
        let mut alternate = [0; 3];
        for a in 0..3 {
            let close = p[a].round();
            if (p[a] - close).abs() <= eps[a] {
                let plane = close as i64;
                cell[a] = plane - i64::from(self.d[a] < 0.);
                alternate[a] = plane - i64::from(self.d[a] >= 0.);
            } else {
                cell[a] = p[a].floor() as i64;
                alternate[a] = cell[a];
            }
        }
        (cell, alternate)
    }

    fn boundary(self, axis: usize, cell: i64, sign: i64, step: i64) -> f64 {
        if sign == 0 {
            f64::INFINITY
        } else {
            let plane = (cell + i64::from(sign > 0)) * step;
            (plane as f64 - self.o[axis]) / self.d[axis]
        }
    }

    /// Supercover DDA. Side cells at a simultaneous cross are examined for
    /// only that instant. Plane times are recomputed from integer coordinates,
    /// not accumulated via t += delta. Coordinates stay i64 across i32 edges.
    fn walk(self, span: Span, step: i64, mut visit: impl FnMut(IVec3, Span) -> bool) {
        let (mut cell, alternate) = self.cells_at(span.lo, step);
        let sign = std::array::from_fn::<_, 3, _>(|a| {
            i64::from(self.d[a] > 0.) - i64::from(self.d[a] < 0.)
        });
        let parallel =
            mask(cell, alternate) & (0..3).fold(0, |m, a| m | (u8::from(sign[a] == 0) << a));
        let at_start = mask(cell, alternate);
        if at_start != parallel
            && !variants(cell, alternate, at_start, |c, bits| {
                bits & !parallel == 0 || visit(c, Span::point(span.lo))
            })
        {
            return;
        }

        let mut next = std::array::from_fn::<_, 3, _>(|a| self.boundary(a, cell[a], sign[a], step));
        let mut lo = span.lo;
        loop {
            let cut = next[0].min(next[1]).min(next[2]);
            let hi = span.hi.min(cut).max(lo);
            if !variants(cell, alternate, parallel, |c, _| visit(c, Span { lo, hi })) {
                return;
            }
            if !cut.is_finite() || earlier(span.hi, cut) {
                return;
            }
            let mut forward = cell;
            let mut crossing = 0u8;
            for a in 0..3 {
                if !earlier(cut, next[a]) {
                    crossing |= 1 << a;
                    forward[a] += sign[a];
                    next[a] = self.boundary(a, forward[a], sign[a], step);
                }
            }
            let at_end = !earlier(cut, span.hi);
            if crossing.count_ones() > 1 || at_end {
                let around = std::array::from_fn(|a| {
                    if parallel & (1 << a) != 0 {
                        alternate[a]
                    } else {
                        forward[a]
                    }
                });
                if !variants(cell, around, crossing | parallel, |c, bits| {
                    let cros = bits & crossing;
                    cros == 0 || (!at_end && cros == crossing) || visit(c, Span::point(hi))
                }) {
                    return;
                }
            }
            if at_end {
                return;
            }
            cell = forward;
            lo = hi;
        }
    }
}

fn mask(cell: [i64; 3], other: [i64; 3]) -> u8 {
    (0..3).fold(0, |m, a| m | (u8::from(cell[a] != other[a]) << a))
}

fn variants(
    cell: [i64; 3],
    other: [i64; 3],
    axes: u8,
    mut visit: impl FnMut(IVec3, u8) -> bool,
) -> bool {
    let mut bits = axes;
    loop {
        let c = std::array::from_fn::<_, 3, _>(|a| {
            if bits & (1 << a) == 0 {
                cell[a]
            } else {
                other[a]
            }
        });
        if let [Ok(x), Ok(y), Ok(z)] = c.map(i32::try_from) {
            if !visit(IVec3::new(x, y, z), bits) {
                return false;
            }
        }
        if bits == 0 {
            return true;
        }
        bits = (bits - 1) & axes;
    }
}

struct Triangle {
    p: [DVec3; 3],
    n: DVec3,
    inward: [DVec3; 3],
    normal: [i32; 3],
    axis: bool,
}

impl Triangle {
    /// Closed edges. Report the tolerance band rather than pretending this is
    /// the GPU raster ownership rule. `eps` is a local position error bound.
    fn covers(&self, p: DVec3, eps: DVec3) -> Option<bool> {
        let mut edge = false;
        for a in 0..3 {
            let e = self.inward[a];
            let side = e.dot(p - self.p[a]);
            let tol = e.abs().dot(eps);
            if side < -tol {
                return None;
            }
            edge |= side <= tol;
        }
        Some(edge)
    }
}

static TRIANGLES: LazyLock<Vec<Vec<Triangle>>> = LazyLock::new(|| {
    SHAPE_TEMPLATES
        .iter()
        .map(|shape| {
            shape
                .triangles
                .iter()
                .map(|source| {
                    let p = source.vertices.map(|v| v.as_dvec3());
                    let n = (p[1] - p[0]).cross(p[2] - p[0]);
                    let normal = n.as_ivec3().to_array().map(i32::signum);
                    let inward = std::array::from_fn(|a| n.cross(p[(a + 1) % 3] - p[a]));
                    let axis = normal.iter().filter(|&&x| x != 0).count() == 1;
                    Triangle {
                        p,
                        n,
                        inward,
                        normal,
                        axis,
                    }
                })
                .collect()
        })
        .collect()
});

fn triangles(symbol: Symbol) -> &'static [Triangle] {
    &TRIANGLES[symbol.shape() as usize]
}

struct Entity<'a> {
    model: &'a ModelVersion,
    ray: Ray,
    clip: Span,
    entity: u32,
    result: &'a mut Trace,
}

impl Entity<'_> {
    fn past(&self, t: f64) -> bool {
        self.result.hit.is_some_and(|h| earlier(h.meters, t))
    }

    fn blocks(&mut self, span: Span) {
        self.ray.walk(span, BLOCK, |block, in_block| {
            if self.past(in_block.lo) {
                return false;
            }
            match self.model.block_slot(block) {
                None | Some(Slot::Empty) => (),
                Some(Slot::Uniform(_)) => {
                    // All internal voxel faces cancel. Any front-facing block
                    // boundary must be at this block's entry, including a point
                    // contact. Recover the original voxel/symbol at that point.
                    let t = in_block.lo;
                    let (cell, other) = self.ray.cells_at(t, 1);
                    variants(cell, other, mask(cell, other), |c, _| {
                        if c.block() == block {
                            self.cell(c, Span::point(t));
                        }
                        true
                    });
                }
                Some(Slot::Chunk(_)) => {
                    self.ray.walk(in_block, 1, |cell, in_cell| {
                        if self.past(in_cell.lo) {
                            return false;
                        }
                        if cell.block() == block {
                            self.cell(cell, in_cell);
                        }
                        true
                    });
                }
            }
            true
        });
    }

    fn cell(&mut self, voxel: IVec3, span: Span) {
        let symbol = self.model.symbol_at(voxel);
        if symbol.is_air() {
            return;
        }
        let origin = self.ray.o - voxel.as_dvec3();
        for tri in triangles(symbol) {
            let den = tri.n.dot(self.ray.d);
            if den >= 0. {
                continue;
            } // outward winding; hardware backface cull
            let t = tri.n.dot(tri.p[0] - origin) / den;
            if !t.is_finite()
                || t < self.clip.lo
                || t >= self.clip.hi
                || !span.contains(t)
                || self.past(t)
            {
                continue;
            }
            let p = self.ray.d.mul_add(DVec3::splat(t), origin);
            let eps = self.ray.epsilon(t);
            let Some(edge) = tri.covers(p, eps) else {
                continue;
            };
            if tri.axis && self.contact(voxel, p, eps, tri.normal) {
                continue;
            }
            let hit = Hit {
                entity: self.entity,
                voxel,
                material: symbol.material(),
                normal: tri.normal,
                meters: t,
            };
            match self.result.hit {
                Some(best) if !earlier(t, best.meters) => {
                    let key = |h: Hit| (h.entity, h.voxel.to_array(), h.normal);
                    if key(hit) == key(best) {
                        self.result.template_edge |= edge;
                        self.result.hit = Some(Hit {
                            meters: best.meters.min(t),
                            ..best
                        });
                    } else {
                        self.result.equal_depth = true;
                        if key(hit) < key(best) {
                            self.result.hit = Some(hit);
                            self.result.template_edge = edge;
                        }
                    }
                }
                _ => {
                    self.result.hit = Some(hit);
                    self.result.template_edge = edge;
                    self.result.equal_depth = false;
                }
            }
        }
    }

    fn contact(&mut self, cell: IVec3, p: DVec3, eps: DVec3, n: [i32; 3]) -> bool {
        let c = cell.to_array();
        let q = std::array::from_fn::<_, 3, _>(|a| c[a].checked_add(n[a]));
        let [Some(x), Some(y), Some(z)] = q else {
            return false;
        };
        let neighbor = self.model.symbol_at(IVec3::new(x, y, z));
        if neighbor.is_air() {
            return false;
        }
        if neighbor.shape() == Shape::Full as u8 {
            self.result.coplanar_contact = true;
            return true;
        }
        let local = p - IVec3::from_array(n).as_dvec3();
        let mut covered = false;
        let mut strict = false;
        for tri in triangles(neighbor) {
            if tri.normal == n.map(|v| -v) {
                if let Some(edge) = tri.covers(local, eps) {
                    strict |= !edge;
                    covered = true;
                }
            }
        }
        self.result.coplanar_contact |= covered;
        // This deliberately also reports diagonals within a planar neighbor.
        self.result.contact_edge |= covered && !strict;
        covered
    }

    fn inside(&self, t: f64) -> bool {
        let p = self.ray.point(t);
        let eps = self.ray.epsilon(t);
        let (cell, other) = self.ray.cells_at(t, 1);
        // At a grid plane, every incident cell must contain its inward
        // neighborhood. Only an axis cap onto another occupied cell can be
        // interior; an on-slope point is on a genuine external boundary.
        variants(cell, other, mask(cell, other), |c, _| {
            let s = self.model.symbol_at(c);
            if s.is_air() {
                return false;
            }
            if s.shape() == Shape::Full as u8 {
                return true;
            }
            let q = p - c.as_dvec3();
            let mut lower = false;
            let mut upper = false;
            for tri in triangles(s) {
                if tri.n.z == 0. {
                    continue;
                }
                let z = q.z + tri.n.dot(tri.p[0] - q) / tri.n.z;
                if tri.covers(DVec3::new(q.x, q.y, z), eps).is_none() {
                    continue;
                }
                let dz = if tri.n.z > 0. { z - q.z } else { q.z - z };
                let tol = tri.n.abs().dot(eps) / tri.n.z.abs();
                if dz < -tol || (dz <= tol && !tri.axis) {
                    return false;
                }
                lower |= tri.n.z < 0.;
                upper |= tri.n.z > 0.;
            }
            lower && upper
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use std::sync::Arc;
    use voxel::VoxelModel;

    const S: f64 = METERS_PER_VOXEL;

    fn model(edit: impl FnOnce(&mut voxel::ModelEdit<'_>)) -> Arc<ModelVersion> {
        let mut model = VoxelModel::empty();
        let mut e = model.begin_edit();
        edit(&mut e);
        e.publish();
        model.snapshot()
    }

    fn full(mat: u8) -> Symbol {
        Symbol::new(Shape::Full as u8, mat)
    }

    fn check(
        hit: Option<Hit>,
        entity: u32,
        voxel: IVec3,
        material: u8,
        normal: [i32; 3],
        meters: f64,
    ) {
        let h = hit.expect("expected a visible front face");
        assert_eq!(
            (h.entity, h.voxel, h.material, h.normal),
            (entity, voxel, material, normal)
        );
        assert!(
            (h.meters - meters).abs() < 1e-13,
            "{h:?}; expected {meters}"
        );
    }

    #[test]
    fn uniform_blocks_negative_inside_and_near_clip() {
        let first = IVec3::new(-64, -32, 0);
        let target = IVec3::new(35, -3, 4);
        let a = model(|e| {
            e.fill(first, IVec3::new(-33, -1, 31), full(1)).unwrap();
            e.fill(IVec3::new(-32, -32, 0), IVec3::new(31, -1, 31), full(2))
                .unwrap();
            e.set(target, full(3)).unwrap();
        });
        let b = model(|_| {});
        for x in -2..=0 {
            assert!(matches!(
                a.block_slot(IVec3::new(x, -1, 0)),
                Some(Slot::Uniform(_))
            ));
        }
        let scene = Scene::new([&a, &b], &[RigidPose::default(); 2]);
        let eye = DVec3::new(-65., -2.75, 4.125) * S;
        check(
            scene.trace(eye, DVec3::X, S, 120. * S),
            0,
            first.with_y(-3).with_z(4),
            1,
            [-1, 0, 0],
            S,
        );
        assert!(scene.trace(eye, DVec3::X, 0., S).is_none()); // far is exclusive
        let r = scene.trace_detailed(eye, DVec3::X, 33. * S, 120. * S);
        check(r.hit, 0, target, 3, [-1, 0, 0], 100. * S);
        assert_eq!(r.start_inside, [true, false]); // exactly on an internal block plane
        assert!(r.coplanar_contact);
        assert!(scene.trace(eye, DVec3::X, 33. * S, 100. * S).is_none());
        let inside_eye = DVec3::new(-32.5, -2.75, 4.125) * S;
        check(
            scene.trace(inside_eye, DVec3::X, 0., 100. * S),
            0,
            target,
            3,
            [-1, 0, 0],
            67.5 * S,
        );
    }

    #[test]
    fn ramps_and_pointwise_axis_face_subtraction() {
        let a = model(|e| {
            e.set(IVec3::ZERO, Symbol::new(Shape::RampUpXPos as u8, 11))
                .unwrap();
            e.set(IVec3::Y, full(12)).unwrap();
        });
        let b = model(|_| {});
        let scene = Scene::new([&a, &b], &[RigidPose::default(); 2]);
        let eye = |x, y, z| DVec3::new(x, y, z) * S;
        check(
            scene.trace(eye(0.25, 0.375, 2.), -DVec3::Z, 0., 4. * S),
            0,
            IVec3::ZERO,
            11,
            [1, 0, 1],
            1.25 * S,
        );
        check(
            scene.trace(eye(0.25, -1., 0.5), DVec3::Y, 0., 4. * S),
            0,
            IVec3::ZERO,
            11,
            [0, -1, 0],
            S,
        );
        check(
            scene.trace(eye(0.25, -1., 0.875), DVec3::Y, 0., 4. * S),
            0,
            IVec3::Y,
            12,
            [0, -1, 0],
            2. * S,
        );

        let inside = scene.trace_detailed(eye(0.25, 0.5, 0.5), DVec3::Y, 0., 4. * S);
        assert_eq!(inside.start_inside, [true, false]);
        assert!(
            inside.hit.is_none() && inside.coplanar_contact && !inside.contact_edge,
            "{inside:?}"
        );
        let edge = scene.trace_detailed(eye(0.25, 0.5, 0.75), DVec3::Y, 0., 4. * S);
        assert_eq!(edge.start_inside, [false, false]);
        assert!(
            edge.hit.is_none() && edge.coplanar_contact && edge.contact_edge,
            "{edge:?}"
        );
    }

    #[test]
    fn nonconvex_shape_can_exit_then_reenter_in_one_voxel() {
        let a = model(|e| {
            e.set(IVec3::ZERO, Symbol::new(18, 9)).unwrap();
        });
        let b = model(|_| {});
        let r = Scene::new([&a, &b], &[RigidPose::default(); 2]).trace_detailed(
            DVec3::new(1., 0., 0.75) * S,
            DVec3::new(-1., 1., 0.),
            0.1 * S,
            2. * S,
        );
        check(r.hit, 0, IVec3::ZERO, 9, [1, 0, 1], 0.75 * S);
        assert_eq!(r.start_inside, [true, false]);
    }

    #[test]
    fn side_cell_at_simultaneous_block_cross_and_stationary_plane() {
        let cell = IVec3::new(-1, 0, 0);
        let a = model(|e| {
            e.set(cell, full(17)).unwrap();
        });
        let b = model(|_| {});
        let scene = Scene::new([&a, &b], &[RigidPose::default(); 2]);
        let r = scene.trace_detailed(
            DVec3::new(-2., -2., 0.375) * S,
            DVec3::new(1., 1., 0.),
            0.,
            4. * S,
        );
        check(r.hit, 0, cell, 17, [0, -1, 0], 2. * S);
        assert!(r.template_edge && !r.equal_depth);
        check(
            scene.trace(DVec3::new(0., 2., 0.125) * S, -DVec3::Y, 0., 4. * S),
            0,
            cell,
            17,
            [0, 1, 0],
            S,
        );
        assert!(
            scene
                .trace(DVec3::new(1e-7, 2., 0.125) * S, -DVec3::Y, 0., 4. * S)
                .is_none()
        );

        // Make the content AABB include air on both sides of the corner, so
        // the supercover loop (rather than just the initial slab entry) is hit.
        let a = model(|e| {
            e.set(cell, full(17)).unwrap();
            e.set(IVec3::new(-4, -4, 1), full(18)).unwrap();
            e.set(IVec3::new(4, 4, 1), full(19)).unwrap();
        });
        check(
            Scene::new([&a, &b], &[RigidPose::default(); 2]).trace(
                DVec3::new(-2., -2., 0.375) * S,
                DVec3::new(1., 1., 0.),
                0.,
                4. * S,
            ),
            0,
            cell,
            17,
            [0, -1, 0],
            2. * S,
        );
    }

    #[test]
    fn rotated_entity_absolute_depth_and_entity_tie() {
        fn shared<T: Sync>(_: &T) {}
        let a = model(|e| {
            e.set(IVec3::ZERO, full(1)).unwrap();
        });
        let b = model(|e| {
            e.set(IVec3::ZERO, full(2)).unwrap();
        });
        let base = DVec3::new(30_000., -40_000., 50_000.);
        let rotate = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let p0 = RigidPose::new(base, DQuat::IDENTITY).unwrap();
        let p1 = RigidPose::new(base + DVec3::X * S, rotate).unwrap();
        let p2 = RigidPose::new(base + DVec3::new(1., 2., 0.) * S, rotate).unwrap();
        let eye = base + DVec3::new(0.25, 4., 0.375) * S;
        let dir = DVec3::new(0., -2., 0.125); // intentionally non-unit
        let same = Scene::new([&a, &b], &[p0, p1]);
        shared(&same);
        let r = same.trace_detailed(eye, dir, 0., 5. * S);
        check(r.hit, 0, IVec3::ZERO, 1, [0, 1, 0], 1.5 * S);
        assert!(r.equal_depth);
        check(
            trace([&a, &b], &[p0, p2], eye, dir, 0.25 * S, 5. * S),
            1,
            IVec3::ZERO,
            2,
            [1, 0, 0],
            0.5 * S,
        );
    }

    #[test]
    fn hierarchical_walk_matches_explicit_cell_enumeration() {
        let mut cells = Vec::new();
        for z in -2..3 {
            for y in -3..4 {
                for x in -3..4 {
                    if (x + 3 * y + 7 * z) % 4 != 0 {
                        cells.push(IVec3::new(x, y, z));
                    }
                }
            }
        }
        let a = model(|e| {
            for (i, p) in cells.iter().enumerate() {
                // Exercise all 25 solids without exceeding the legacy per-block
                // palette limit (32 entries, including air when present).
                let shape = 1 + (i % 25) as u8;
                e.set(*p, Symbol::new(shape, 32 + shape)).unwrap();
            }
        });
        let b = model(|_| {});
        let scene = Scene::new([&a, &b], &[RigidPose::default(); 2]);
        let mut rng = 0xd129_246d_78a9_1351_u64;
        let mut sample = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 32) % 33) as f64 - 16.
        };
        for i in 0..4096 {
            // Dyadic coordinates intentionally create exact grid-plane cases;
            // the other half exercises non-dyadic plane-crossing times.
            let o = DVec3::new(sample(), sample(), sample()) * 0.5;
            let mut d = DVec3::new(sample(), sample(), sample()) * 0.25;
            if i % 2 == 0 {
                d /= 3.;
            }
            if i % 5 == 0 {
                d[i % 3] = 0.;
            }
            if d == DVec3::ZERO {
                continue;
            }
            let clip = Span {
                lo: (i % 3) as f64 * S,
                hi: 20. * S,
            };
            let actual = scene.trace(o * S, d, clip.lo, clip.hi);
            let mut brute = Trace::default();
            let mut entity = Entity {
                model: &a,
                ray: Ray { o, d: d / S },
                clip,
                entity: 0,
                result: &mut brute,
            };
            for &c in &cells {
                entity.cell(c, clip);
            }
            assert_eq!(actual, brute.hit, "ray {i}: o={o:?} d={d:?}");
        }
    }
}
