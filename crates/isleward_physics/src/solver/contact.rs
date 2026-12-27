use super::{Aabb, Body, Collider, Constraint, DVec3, LocalTree, Pair, Pose, support};
use crate::geometry::distance::{Convex, Nearest};
use crate::precision::{
    AXIS_CLOSING_MPS, AXIS_MIN_LENGTH_SQ, AXIS_TIE_DEPTH_M, EDGE_DET_MIN_M2, HULL_MERGE_M,
    MANIFOLD_MARGIN_M, PENETRATION_M, RIGID_CONTACT_M,
};
use glam::{DMat3, DVec2};
use std::collections::BTreeMap;

pub(super) struct Shape<'a> {
    pose: Pose,
    shape: &'a Collider,
    axes: DMat3,
}

impl<'a> Shape<'a> {
    pub(super) fn new(pose: Pose, shape: &'a Collider) -> Self {
        Self {
            pose,
            shape,
            axes: DMat3::from_quat(pose.rotation),
        }
    }

    pub(super) fn project(&self, axis: DVec3, origin: DVec3) -> (f64, f64) {
        let local = self.axes.transpose() * axis;
        let offset = (self.pose.translation - origin).dot(axis);
        if let Some(h) = &self.shape.hull {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in &h.vertices {
                let d = local.dot(*p);
                lo = lo.min(d);
                hi = hi.max(d);
            }
            return (lo + offset, hi + offset);
        }
        let a = self.shape.min * local;
        let b = self.shape.max * local;
        (
            a.min(b).element_sum() + offset,
            a.max(b).element_sum() + offset,
        )
    }

    pub(super) fn gap_on(&self, other: &Self, axis: DVec3) -> f64 {
        other.project(axis, self.pose.translation).0 - self.project(axis, self.pose.translation).1
    }

    pub(super) fn contact_band(&self, other: &Self) -> f64 {
        let origin = self
            .pose
            .translation
            .abs()
            .max(other.pose.translation.abs());
        let scale = origin.max_element()
            + Aabb::from(self.shape).radius(DVec3::ZERO)
            + Aabb::from(other.shape).radius(DVec3::ZERO);
        (64. * f64::EPSILON * (1. + scale)).min(PENETRATION_M)
    }

    pub(super) fn within_distance(&self, other: &Self, margin: f64) -> bool {
        let offset = other.pose.translation - self.pose.translation;
        let (a, b) = (self.shape, other.shape);
        if a.hull.is_none() && b.hull.is_none() && self.axes == other.axes {
            let shift = self.axes.transpose() * offset;
            let gap = (b.min + shift - a.max).max(a.min - (b.max + shift));
            return gap.max(DVec3::ZERO).length_squared() < margin * margin;
        }
        // SAT 的最大投影间隙只是距离下界，角点错开时还需检查点面和棱棱距离。
        let gap = separation(self, other).gap;
        if gap <= 0. || gap >= margin {
            return gap <= 0.;
        }
        let (a, b) = (Convex::new(a), Convex::new(b));
        let near = |source: &Convex<'_>, target: &Convex<'_>, rotation: DMat3, shift: DVec3| {
            source.edges().any(|(x, y)| {
                match target.nearest(rotation * x + shift, rotation * y + shift) {
                    Nearest::Exterior(p, q) => p.distance_squared(q) < margin * margin,
                    Nearest::Interior { .. } => true,
                }
            })
        };
        let rotation = self.axes.transpose() * other.axes;
        near(&b, &a, rotation, self.axes.transpose() * offset)
            || near(
                &a,
                &b,
                rotation.transpose(),
                other.axes.transpose() * -offset,
            )
    }

    pub(super) fn moved_surface(&self, point: DVec3, n: DVec3, end: &Self) -> DVec3 {
        let height = self.surface_height(point, DVec3::ZERO, n, self.project(n, point).1);
        end.pose.point(self.pose.local(point + height * n))
    }

    fn surface_height(&self, origin: DVec3, p: DVec3, n: DVec3, support: f64) -> f64 {
        let mut height = support;
        let extent = self.shape.min.abs().max(self.shape.max.abs());
        let scale = extent.max_element()
            + (self.pose.translation - origin).abs().max_element()
            + p.abs().max_element();
        let roundoff = 16. * f64::EPSILON * scale;
        self.normals(|axis| {
            let cosine = axis.dot(n);
            if cosine * cosine < AXIS_MIN_LENGTH_SQ {
                return;
            }
            let (lo, hi) = self.project(axis, origin);
            let limit = if cosine > 0. { hi } else { lo };
            let offset = limit - p.dot(axis);
            // 先在面法向上确认越界；近乎平行的侧面会把棱端的舍入误差放大成假间隙。
            if (height * cosine - offset) * cosine.signum() > roundoff {
                height = offset / cosine;
            }
        });
        height
    }

    fn box_face(&self, normal: DVec3) -> (DVec3, f64) {
        let q = self.axes.transpose() * normal;
        let mut slope = q.abs();
        let i = slope.max_position();
        slope[i] = 0.;
        let span = slope.dot(self.shape.max - self.shape.min);
        (self.axes.col(i) * q[i].signum(), span)
    }

    pub(super) fn nearest_axis(&self, n: DVec3) -> DVec3 {
        let mut best = DVec3::ZERO;
        self.normals(|axis| {
            let cosine = axis.dot(n);
            if cosine.abs() > best.dot(n) {
                best = axis * cosine.signum();
            }
        });
        best
    }

    pub(super) fn has_face(&self, n: DVec3) -> bool {
        let u = n.any_orthonormal_vector();
        self.feature(n, self.pose.translation, HULL_MERGE_M, u, n.cross(u))
            .len()
            >= 3
    }

    fn clipped_face(&self, n: DVec3, origin: DVec3, limit: f64, u: DVec3, v: DVec3) -> Vec<DVec2> {
        let q = self.axes.transpose() * n;
        let i = q.abs().max_position();
        let lo = self.shape.min;
        let hi = self.shape.max;
        let corners = [(false, false), (true, false), (true, true), (false, true)].map(|(x, y)| {
            let mut p = lo;
            for (axis, high) in [(i, q[i] > 0.), ((i + 1) % 3, x), ((i + 2) % 3, y)] {
                if high {
                    p[axis] = hi[axis];
                }
            }
            self.axes * p + (self.pose.translation - origin)
        });
        let project = |p: DVec3| DVec2::new(p.dot(u), p.dot(v));
        let mut points = Vec::with_capacity(5);
        let mut a = corners[3];
        for b in corners {
            let da = a.dot(n) - limit;
            let db = b.dot(n) - limit;
            if (da >= 0.) != (db >= 0.) {
                points.push(project(a.lerp(b, da / (da - db))));
            }
            if db >= 0. {
                points.push(project(b));
            }
            a = b;
        }
        convex_hull(points)
    }

    fn normals(&self, mut push: impl FnMut(DVec3)) {
        if let Some(h) = &self.shape.hull {
            for n in &h.normals {
                push(self.axes * *n);
            }
        } else {
            for i in 0..3 {
                push(self.axes.col(i));
            }
        }
    }

    fn edges(&self, mut push: impl FnMut(DVec3)) {
        if let Some(h) = &self.shape.hull {
            for &(a, b) in &h.edges {
                push(self.axes * (h.vertices[b] - h.vertices[a]).normalize());
            }
        } else {
            for i in 0..3 {
                push(self.axes.col(i));
            }
        }
    }

    fn feature(&self, normal: DVec3, origin: DVec3, band: f64, u: DVec3, v: DVec3) -> Vec<DVec2> {
        let limit = self.project(normal, origin).1 - band;
        let mut points = Vec::with_capacity(4);
        vertices(self.shape, |local| {
            let p = self.axes * local + (self.pose.translation - origin);
            if p.dot(normal) >= limit {
                points.push(DVec2::new(p.dot(u), p.dot(v)));
            }
        });
        convex_hull(points)
    }
}

pub(super) fn vertices(shape: &Collider, mut visit: impl FnMut(DVec3)) {
    if let Some(hull) = &shape.hull {
        hull.vertices.iter().copied().for_each(visit);
        return;
    }
    let (lo, hi) = (shape.min, shape.max);
    for x in [lo.x, hi.x] {
        for y in [lo.y, hi.y] {
            for z in [lo.z, hi.z] {
                visit(DVec3::new(x, y, z));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum AxisSource {
    FirstFace,
    SecondFace,
    Edges(DVec3, DVec3),
}

pub(super) struct Plane {
    pub gap: f64,
    pub normal: DVec3,
    pub source: AxisSource,
}

pub(super) fn separation(a: &Shape<'_>, b: &Shape<'_>) -> Plane {
    // 扫掠没有闭合方向偏好。并列间隙保留遍历到的第一个轴及其符号。
    let mut best = Plane {
        gap: f64::NEG_INFINITY,
        normal: DVec3::ZERO,
        source: AxisSource::FirstFace,
    };
    axes(a, b, |forward, reverse, axis, source| {
        let backwards = reverse > forward;
        let gap = if backwards { reverse } else { forward };
        if gap > best.gap {
            best = Plane {
                gap,
                normal: if backwards { -axis } else { axis },
                source,
            };
        }
    });
    best
}

#[test]
fn sweep_preserves_axis_sign_and_feature_at_ties() {
    use crate::{CELL, geometry::cell_colliders};
    use glam::{DQuat, IVec3};
    let mut leaves = vec![Collider::cuboid(DVec3::ZERO, DVec3::splat(CELL))];
    leaves.extend(cell_colliders(
        IVec3::ZERO,
        voxel::Symbol::from_geometry(voxel::Shape::RampUpXPos as u8, 1),
    ));
    let source = |s| match s {
        AxisSource::FirstFace => (0, DVec3::ZERO, DVec3::ZERO),
        AxisSource::SecondFace => (1, DVec3::ZERO, DVec3::ZERO),
        AxisSource::Edges(x, y) => (2, x, y),
    };
    for leaf in &leaves {
        for other in &leaves {
            for angle in [0., 1e-13, 1e-11, 1e-7, -0.3125, 1.25] {
                for gap in [
                    -CELL,
                    -1e-9,
                    -AXIS_TIE_DEPTH_M,
                    0.,
                    1e-10,
                    RIGID_CONTACT_M,
                    1.,
                ] {
                    for offset in [DVec3::Z, DVec3::X + DVec3::Z, -DVec3::ONE] {
                        let a = Shape::new(Pose::IDENTITY, leaf);
                        let b = Shape::new(
                            Pose {
                                rotation: DQuat::from_scaled_axis(DVec3::new(1., -2., 3.) * angle),
                                translation: offset * (CELL + gap),
                            },
                            other,
                        );
                        for (x, y) in [(&a, &b), (&b, &a)] {
                            let axis = separation(x, y);
                            let reference = separating_axis(x, y, DVec3::ZERO);
                            assert_eq!(axis.gap.to_bits(), reference.gap.to_bits());
                            assert_eq!(axis.normal, reference.normal);
                            assert_eq!(source(axis.source), source(reference.source));
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn merge_supports<'a>(
    contacts: &mut Vec<Constraint>,
    bodies: &[Body],
    surface: impl Fn(usize) -> &'a LocalTree,
    initial: Option<f64>,
) {
    let mut count = 0;
    let mut start = 0;
    while start < contacts.len() {
        let p = contacts[start].pair;
        let end = start
            + contacts[start..]
                .iter()
                .take_while(|c| (c.pair.a, c.pair.b) == (p.a, p.b))
                .count();
        let rows = &mut contacts[start..end];
        let kept = on_support_plane(rows, bodies, &surface, initial).unwrap_or(rows.len());
        if count != start {
            for i in 0..kept {
                contacts.swap(start + i, count + i);
            }
        }
        count += kept;
        start = end;
    }
    contacts.truncate(count);
}

// 多片共顶点时，经过该点的每一段半边都必须被反向邻边封闭；缺角不能靠凸包补齐。
fn interior<'a>(tiles: impl Iterator<Item = &'a [DVec2]> + Clone, p: DVec2) -> bool {
    if tiles
        .clone()
        .any(|tile| contains(tile, p, -MANIFOLD_MARGIN_M))
    {
        return true;
    }
    let mut covered = false;
    for (a, b) in tiles.clone().flat_map(edges) {
        let d = (b - a).normalize();
        let left = (p - a).dot(d);
        let right = (b - p).dot(d);
        if (p - a).perp_dot(d).abs() > MANIFOLD_MARGIN_M || left.min(right) < -HULL_MERGE_M {
            continue;
        }
        covered = true;
        for (length, offset) in [(left, -HULL_MERGE_M), (right, HULL_MERGE_M)] {
            if length <= HULL_MERGE_M {
                continue;
            }
            if !tiles.clone().flat_map(edges).any(|(c, e)| {
                (c - a).perp_dot(d).abs() <= HULL_MERGE_M
                    && (e - a).perp_dot(d).abs() <= HULL_MERGE_M
                    && (c - p).dot(d) > offset
                    && (e - p).dot(d) < offset
            }) {
                return false;
            }
        }
    }
    covered
}

#[test]
fn only_opposite_sides_of_a_shared_edge_hide_a_contact() {
    let patch = |x: f64, y: f64| {
        let a = DVec2::new(x, y);
        [a, a + DVec2::X, a + DVec2::ONE, a + DVec2::Y]
    };
    let a = patch(0., 0.);
    let b = patch(1., 0.25);
    let p = DVec2::new(1., 0.5);
    let inside = |tiles: &[[DVec2; 4]], p| interior(tiles.iter().map(|t| t.as_slice()), p);
    assert!(inside(&[a, b], p) && inside(&[b, a], p));
    assert!(!inside(&[a, b], DVec2::new(1., 0.2)));
    assert!(!inside(&[a, a], p));
    assert!(!inside(&[a, patch(1., 1.)], DVec2::ONE));
    assert!(!inside(&[a, patch(1. + MANIFOLD_MARGIN_M, 0.)], p));
    let meeting = [a, patch(1., 0.), patch(1., 1.), patch(0., 1.)];
    assert!(inside(&meeting, DVec2::ONE));
    assert!(!inside(&meeting[..3], DVec2::ONE));
}

// 拼缝把同一承压棱裁成多段。先验证完整顶点覆盖，有限支面还需保留裁剪形成的真实端点。
fn on_support_plane<'a>(
    rows: &mut [Constraint],
    bodies: &[Body],
    surface: impl Fn(usize) -> &'a LocalTree,
    initial: Option<f64>,
) -> Option<usize> {
    let pair = rows[0].pair;
    let a = &bodies[pair.a];
    let b = &bodies[pair.b];
    let free = !a.prescribed && !b.prescribed;
    let first_is_base = if free {
        // 可动拼板也会切碎对方的承压棱。只归并一片跨多片的冗余行，不改变双方自由度。
        if rows.len() <= 2 || pair == rows.last()?.pair {
            return None;
        }
        if rows.iter().all(|r| r.pair.cb == pair.cb) {
            true
        } else if rows.iter().all(|r| r.pair.ca == pair.ca) {
            false
        } else {
            return None;
        }
    } else {
        a.prescribed
    };
    let (i, j, sign) = if first_is_base {
        (pair.a, pair.b, 1.)
    } else {
        (pair.b, pair.a, -1.)
    };
    let base = &bodies[i];
    let load = &bodies[j];
    let tree = surface(i);
    let support = tree.colliders();
    let cargo = surface(j).colliders();
    let indices = |p: Pair| {
        if first_is_base {
            (p.ca, p.cb)
        } else {
            (p.cb, p.ca)
        }
    };
    if !rows.iter().any(|row| {
        let (l, r) = indices(row.pair);
        cargo[r].hull.is_some() || support[l].hull.is_some()
    }) {
        return None;
    }
    let anchor = if rows.iter().any(|r| r.normal.dot(rows[0].normal) <= 0.) {
        rows.iter().max_by(|a, b| a.depth.total_cmp(&b.depth))?
    } else {
        &rows[0]
    };
    let (l, _) = indices(anchor.pair);
    let plane = Shape::new(base.pose, &support[l]);
    let n = plane.nearest_axis(sign * anchor.normal).normalize();
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let origin = base.pose.translation;
    let top = plane.project(n, origin).1;
    // 相邻片即便未生成接触行，也可能封闭拼缝。只在见证点附近查同一刚体的真实共面片。
    let inside = |pos: DVec3| {
        let p = DVec2::new(pos.dot(u), pos.dot(v));
        let x = base.pose.rotation.conjugate() * (pos + (top - pos.dot(n)) * n);
        let mut tiles = Vec::new();
        tree.any(
            Aabb { min: x, max: x }.expanded(MANIFOLD_MARGIN_M),
            |index| {
                let face = Shape::new(base.pose, &support[index]);
                if (face.project(n, origin).1 - top).abs() <= HULL_MERGE_M {
                    let tile = face.feature(n, origin, HULL_MERGE_M, u, v);
                    if tile.len() >= 3 && contains(&tile, p, MANIFOLD_MARGIN_M) {
                        tiles.push(tile);
                    }
                }
                false
            },
        );
        interior(tiles.iter().map(Vec::as_slice), p)
    };
    let constraint = |pair, pos: DVec3, gap: f64| {
        let point = origin + pos - 0.5 * gap * n;
        Constraint {
            pair,
            point,
            normal: sign * n,
            depth: (-gap).max(0.),
            steady: initial.is_some_and(|dt| support::was_still(a, b, point, dt)),
            j: 0.,
            friction: DVec3::ZERO,
        }
    };
    let mut coverage = BTreeMap::new();
    let mut candidates = Vec::new();
    for chunk in rows.chunk_by(|x, y| x.pair == y.pair) {
        let p = chunk[0].pair;
        let (l, r) = indices(p);
        let f = Shape::new(base.pose, &support[l]);
        if (f.project(n, origin).1 - top).abs() > HULL_MERGE_M {
            return None;
        }
        let polygon = f.feature(n, origin, HULL_MERGE_M, u, v);
        if polygon.len() < 3 {
            return None;
        }
        for row in chunk.iter().filter(|c| c.normal.dot(sign * n) <= 0.) {
            let pos = row.point - origin;
            if (pos.dot(n) - top).abs() > MANIFOLD_MARGIN_M
                || !inside(pos)
                || !rows.iter().any(|other| {
                    let (k, s) = indices(other.pair);
                    k != l && s == r && other.normal.dot(sign * n) > 0.
                })
            {
                return None;
            }
        }
        // 裁剪见证点沿各自的分离轴取中点，并非真实高度。直接在公共面上验算每片。
        let mut near = false;
        vertices(&cargo[r], |x| {
            let pos = (load.pose.translation - origin) + load.pose.rotation * x;
            let gap = pos.dot(n) - top;
            if gap > RIGID_CONTACT_M {
                return;
            }
            near = true;
            let key = x.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
            let covered = coverage.entry(key).or_insert(false);
            let uv = DVec2::new(pos.dot(u), pos.dot(v));
            if *covered || !contains(&polygon, uv, MANIFOLD_MARGIN_M) {
                return;
            }
            *covered = true;
            candidates.push(constraint(p, pos, gap));
        });
        if !near {
            return None;
        }
    }
    if candidates.len() != coverage.len() {
        if free {
            return None;
        }
        // 悬伸的端点可能真正在外棱，不能整片换轴。已证共面的内部点仍只有面法线。
        for row in rows.iter_mut() {
            let cosine = row.normal.dot(sign * n);
            let pos = row.point - origin;
            if row.normal == sign * n
                || cosine <= 0.
                || (pos.dot(n) - top).abs() > RIGID_CONTACT_M
                || row.depth * (1. - cosine) > PENETRATION_M
            {
                continue;
            }
            if inside(pos) {
                row.normal = sign * n;
                row.depth *= cosine;
            }
        }
        // 悬伸时按实际交片取极点，只保留有来源的见证点，不能把凸包内部当作实面。
        let mut clipped = Vec::new();
        for chunk in rows.chunk_by(|x, y| x.pair == y.pair) {
            let pair = chunk[0].pair;
            let (l, r) = indices(pair);
            let face = Shape::new(load.pose, &cargo[r]);
            let axis = face.nearest_axis(-n);
            let span = (cargo[r].max - cargo[r].min).length();
            if (axis + n).length() * span > RIGID_CONTACT_M
                || chunk
                    .iter()
                    .any(|row| (row.normal - sign * n).length() * span > RIGID_CONTACT_M)
            {
                return None;
            }
            let foot = face.feature(axis, origin, HULL_MERGE_M, u, v);
            if foot.len() < 3 {
                return None;
            }
            let tile = Shape::new(base.pose, &support[l]).feature(n, origin, HULL_MERGE_M, u, v);
            let patch = intersection(&tile, &foot);
            if patch.is_empty() {
                return None;
            }
            let bottom = face.project(n, origin).0;
            for uv in patch {
                let offset = u * uv.x + v * uv.y;
                let low = -face.surface_height(origin, offset, -n, -bottom);
                let gap = low - top;
                if !(-PENETRATION_M..=RIGID_CONTACT_M).contains(&gap) {
                    return None;
                }
                clipped.push((uv, constraint(pair, offset + low * n, gap)));
            }
        }
        let mut outer = convex_hull(clipped.iter().map(|(uv, _)| *uv).collect());
        candidates.clear();
        for (uv, row) in clipped {
            if let Some(i) = outer.iter().position(|&p| p == uv) {
                outer.swap_remove(i);
                candidates.push(row);
            }
        }
    }
    let count = candidates.len();
    if count == 0 || count > rows.len() || (free && count != 2) {
        return None;
    }
    // 内部裁剪点可以消去，真实的纠位深度不能因换用公共支面而消失或增大。
    let deepest = |patch: &[Constraint]| patch.iter().map(|c| c.depth).fold(0., f64::max);
    if (deepest(rows) - deepest(&candidates)).abs() > PENETRATION_M {
        return None;
    }
    for (dst, c) in rows.iter_mut().zip(candidates) {
        *dst = c;
    }
    Some(count)
}

pub(super) fn contact_plane(a: &Shape<'_>, b: &Shape<'_>, closing: DVec3) -> Plane {
    let best = separating_axis(a, b, closing);
    if best.gap > RIGID_CONTACT_M || a.shape.hull.is_some() || b.shape.hull.is_some() {
        return best;
    }
    // 微倾小盒的法线会把大平面裁成一条缝边，改用大面的法线裁剪对面。
    let (na, sa) = a.box_face(best.normal);
    let (nb, sb) = b.box_face(best.normal);
    if sa.max(sb) <= MANIFOLD_MARGIN_M {
        return best;
    }
    let (normal, span, source) = if sa > sb {
        (na, b.box_face(na).1, AxisSource::FirstFace)
    } else {
        (nb, a.box_face(nb).1, AxisSource::SecondFace)
    };
    if span > MANIFOLD_MARGIN_M {
        return best;
    }
    let gap = a.gap_on(b, normal);
    if (gap - best.gap).abs() > MANIFOLD_MARGIN_M {
        return best;
    }
    Plane {
        gap,
        normal,
        source,
    }
}

fn separating_axis(a: &Shape<'_>, b: &Shape<'_>, closing: DVec3) -> Plane {
    let mut best = Plane {
        gap: f64::NEG_INFINITY,
        normal: DVec3::ZERO,
        source: AxisSource::FirstFace,
    };
    let mut consider = |gap: f64, normal: DVec3, source| {
        // 已解支撑上的舍入残速不能让共棱擦过变成迎面撞击。
        let separating = |d: f64, n: DVec3| {
            (-AXIS_TIE_DEPTH_M..=RIGID_CONTACT_M).contains(&d) && closing.dot(n) <= AXIS_CLOSING_MPS
        };
        let replace = if gap > RIGID_CONTACT_M || best.gap > RIGID_CONTACT_M {
            gap > best.gap
        } else {
            (separating(gap, normal), gap) > (separating(best.gap, best.normal), best.gap)
        };
        if replace {
            best = Plane {
                gap,
                normal,
                source,
            };
        }
    };
    axes(a, b, |forward, reverse, axis, source| {
        consider(forward, axis, source);
        consider(reverse, -axis, source);
    });
    best
}

fn axes(a: &Shape<'_>, b: &Shape<'_>, mut visit: impl FnMut(f64, f64, DVec3, AxisSource)) {
    if a.shape.hull.is_some() || b.shape.hull.is_some() {
        return generic_axes(a, b, visit);
    }
    // 同轴两盒并排投影，仍按局部 x、y、z 累加。改用中心和半径会改变临界间隙的舍入。
    let pack = |x: DVec3, y: DVec3| {
        [
            DVec2::new(x.x, y.x),
            DVec2::new(x.y, y.y),
            DVec2::new(x.z, y.z),
        ]
    };
    let axes = [0, 1, 2].map(|k| pack(a.axes.col(k), b.axes.col(k)));
    let low = pack(a.shape.min, b.shape.min);
    let high = pack(a.shape.max, b.shape.max);
    let delta = b.pose.translation - a.pose.translation;
    let mut test = |axis: DVec3, source| {
        let len = axis.length_squared();
        if len < AXIS_MIN_LENGTH_SQ {
            return;
        }
        let n = axis / len.sqrt();
        let component = |k: usize| {
            let [x, y, z] = axes[k];
            let local = x * n.x + y * n.y + z * n.z;
            let u = low[k] * local;
            let v = high[k] * local;
            (u.min(v), u.max(v))
        };
        let (x0, x1) = component(0);
        let (y0, y1) = component(1);
        let (z0, z1) = component(2);
        let offset = DVec2::new(DVec3::ZERO.dot(n), delta.dot(n));
        let lo = x0 + y0 + z0 + offset;
        let hi = x1 + y1 + z1 + offset;
        visit(lo.y - hi.x, lo.x - hi.y, n, source);
    };
    for k in 0..3 {
        test(a.axes.col(k), AxisSource::FirstFace);
    }
    for k in 0..3 {
        test(b.axes.col(k), AxisSource::SecondFace);
    }
    for i in 0..3 {
        for j in 0..3 {
            let (x, y) = (a.axes.col(i), b.axes.col(j));
            test(x.cross(y), AxisSource::Edges(x, y));
        }
    }
}

#[test]
fn offset_box_axes_match_generic_projections_in_order() {
    use glam::DQuat;
    let a = Collider::cuboid(DVec3::new(-0.5, 0., -1.25), DVec3::new(1., 2., 0.25));
    let b = Collider::cuboid(DVec3::new(8., -5., 3.), DVec3::new(8.125, -4., 3.0625));
    for i in 0..256 {
        let angle = match i {
            0 => 0.,
            1..=15 => 10_f64.powi(-i),
            _ => i as f64 * 0.073,
        };
        let pose = Pose {
            translation: DVec3::new(1e7, -7.25, -1e6),
            rotation: DQuat::from_rotation_y(angle * 0.5),
        };
        let left = Shape::new(pose, &a);
        let right = Shape::new(
            Pose {
                translation: pose.translation + DVec3::new(-8., 4.5, -3.),
                rotation: DQuat::from_scaled_axis(DVec3::new(-0.7, 1., 2.5) * angle),
            },
            &b,
        );
        for (x, y) in [(&left, &right), (&right, &left)] {
            let mut expected = Vec::new();
            generic_axes(x, y, |f, r, n, s| {
                expected.push((f.to_bits(), r.to_bits(), n, s))
            });
            let mut actual = Vec::new();
            axes(x, y, |f, r, n, s| {
                actual.push((f.to_bits(), r.to_bits(), n, s))
            });
            assert_eq!(actual, expected, "angle={angle}");
        }
    }
}

fn generic_axes(a: &Shape<'_>, b: &Shape<'_>, mut visit: impl FnMut(f64, f64, DVec3, AxisSource)) {
    let origin = a.pose.translation;
    let mut test = |axis: DVec3, source| {
        let len = axis.length_squared();
        if len < AXIS_MIN_LENGTH_SQ {
            return;
        }
        let axis = axis / len.sqrt();
        let (amin, amax) = a.project(axis, origin);
        let (bmin, bmax) = b.project(axis, origin);
        visit(bmin - amax, amin - bmax, axis, source);
    };
    a.normals(|n| test(n, AxisSource::FirstFace));
    b.normals(|n| test(n, AxisSource::SecondFace));
    a.edges(|ea| b.edges(|eb| test(ea.cross(eb), AxisSource::Edges(ea, eb))));
}

fn convex_hull(mut points: Vec<DVec2>) -> Vec<DVec2> {
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    // 同一角的两个交点可能相差一个 ULP，按 x 排序后中间还会夹着另一端的角。
    let mut count = 0;
    for i in 0..points.len() {
        let p = points[i];
        if points[..count]
            .iter()
            .rev()
            .take_while(|q| p.x - q.x <= HULL_MERGE_M)
            .any(|q| (p.y - q.y).abs() <= HULL_MERGE_M)
        {
            continue;
        }
        points[count] = p;
        count += 1;
    }
    points.truncate(count);
    if points.len() <= 2 {
        return points;
    }
    let mut hull = Vec::<DVec2>::with_capacity(points.len() + 1);
    for _ in 0..2 {
        let start = hull.len();
        for &p in &points {
            while hull.len() >= start + 2 {
                let n = hull.len();
                let edge = hull[n - 1] - hull[n - 2];
                if edge.perp_dot(p - hull[n - 1]) > HULL_MERGE_M * edge.length() {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
        points.reverse();
    }
    hull
}

fn edges(poly: &[DVec2]) -> impl Iterator<Item = (DVec2, DVec2)> + '_ {
    let count = if poly.len() < 3 {
        poly.len().saturating_sub(1)
    } else {
        poly.len()
    };
    (0..count).map(|i| (poly[i], poly[(i + 1) % poly.len()]))
}

fn contains(poly: &[DVec2], p: DVec2, tolerance: f64) -> bool {
    match poly {
        [] => false,
        [a] => a.abs_diff_eq(p, tolerance),
        [a, b] => {
            let d = *b - *a;
            d.perp_dot(p - *a).abs() <= tolerance * d.length()
                && (p - *a).dot(p - *b) <= tolerance * d.length()
        }
        _ => edges(poly).all(|(a, b)| (b - a).perp_dot(p - a) >= -tolerance * (b - a).length()),
    }
}

fn nearest(poly: &[DVec2], p: DVec2) -> DVec2 {
    if poly.len() == 1 {
        return poly[0];
    }
    if poly.len() >= 3 && edges(poly).all(|(a, b)| (b - a).perp_dot(p - a) >= 0.) {
        return p;
    }
    edges(poly)
        .map(|(a, b)| {
            let d = b - a;
            a + d * ((p - a).dot(d) / d.length_squared()).clamp(0., 1.)
        })
        .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
        .unwrap()
}

fn intersection(a: &[DVec2], b: &[DVec2]) -> Vec<DVec2> {
    // 两个面有真实交集时，法向接受带不能沿切向扩大支面。仅相邻而不相交时保留擦边见证。
    let faces = a.len().min(b.len()) >= 3;
    let tolerance = if faces {
        HULL_MERGE_M
    } else {
        MANIFOLD_MARGIN_M
    };
    // 接受带允许棱贴近面边缘，但不能把面角并入棱，凭空增加承压宽度。
    let mut points = Vec::new();
    if a.len().min(3) <= b.len() {
        points.extend(a.iter().copied().filter(|&p| contains(b, p, tolerance)));
    }
    if b.len().min(3) <= a.len() {
        points.extend(b.iter().copied().filter(|&p| contains(a, p, tolerance)));
    }
    for (p, q) in edges(a) {
        let d = q - p;
        for (r, s) in edges(b) {
            let e = s - r;
            let det = d.perp_dot(e);
            if det.abs() < EDGE_DET_MIN_M2 {
                continue;
            }
            let t = (r - p).perp_dot(e) / det;
            let u = (r - p).perp_dot(d) / det;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                // 重建端点 p + (q - p) 可能偏移一位，给对称压力引入额外力矩。
                points.push(if t == 1. {
                    q
                } else if t == 0. {
                    p
                } else if u == 0. {
                    r
                } else if u == 1. {
                    s
                } else {
                    p + t * d
                });
            }
        }
    }
    if faces && points.is_empty() {
        points.extend(
            a.iter()
                .copied()
                .filter(|&p| contains(b, p, MANIFOLD_MARGIN_M)),
        );
        points.extend(
            b.iter()
                .copied()
                .filter(|&p| contains(a, p, MANIFOLD_MARGIN_M)),
        );
    }
    convex_hull(points)
}

#[derive(Debug)]
pub(super) struct ContactPoint {
    pub point: DVec3,
    pub depth: f64,
}

// 有符号的面间距只供试算位姿，不能把未落下的角作为冲量约束。
pub(super) fn face_gaps(a: &Shape<'_>, b: &Shape<'_>, n: DVec3, limit: f64) -> Vec<ContactPoint> {
    if a.shape.hull.is_some() || b.shape.hull.is_some() {
        // 坡顶可能只有一条棱，最近的面法线还可能指向凸体的背面。
        let origin = a.pose.translation;
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let left = a.feature(n, origin, limit, u, v);
        let right = b.feature(-n, origin, limit, u, v);
        let top = a.project(n, origin).1;
        let bottom = b.project(n, origin).0;
        return intersection(&left, &right)
            .into_iter()
            .map(|uv| {
                let p = uv.x * u + uv.y * v;
                let high = a.surface_height(origin, p, n, top);
                let low = -b.surface_height(origin, p, -n, -bottom);
                ContactPoint {
                    point: origin + p + (high + low) * 0.5 * n,
                    depth: high - low,
                }
            })
            .collect();
    }
    let na = a.nearest_axis(n);
    let nb = b.nearest_axis(n);
    if na.dot(nb) < 0.85 || na.dot(n) < 0.85 || nb.dot(n) < 0.85 {
        return Vec::new();
    }
    let origin = a.pose.translation;
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let left = a.feature(na, origin, HULL_MERGE_M, u, v);
    let right = b.feature(-nb, origin, HULL_MERGE_M, u, v);
    if left.len() < 3 || right.len() < 3 {
        return Vec::new();
    }
    let top = a.project(na, origin).1;
    let bottom = b.project(nb, origin).0;
    intersection(&left, &right)
        .into_iter()
        .map(|uv| {
            let p = uv.x * u + uv.y * v;
            let high = (top - p.dot(na)) / na.dot(n);
            let low = (bottom - p.dot(nb)) / nb.dot(n);
            ContactPoint {
                point: origin + p + (high + low) * 0.5 * n,
                depth: high - low,
            }
        })
        .collect()
}

pub(super) fn manifold(a: &Shape<'_>, b: &Shape<'_>, plane: &Plane) -> Vec<ContactPoint> {
    patch(a, b, plane, MANIFOLD_MARGIN_M)
}

pub(super) fn touching(a: &Shape<'_>, b: &Shape<'_>, plane: &Plane) -> Vec<ContactPoint> {
    patch(a, b, plane, PENETRATION_M)
}

fn patch(a: &Shape<'_>, b: &Shape<'_>, plane: &Plane, band: f64) -> Vec<ContactPoint> {
    let origin = a.pose.translation;
    let n = plane.normal;
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let depth = (-plane.gap).max(0.);
    let top = a.project(n, origin).1;
    let bottom = b.project(n, origin).0;
    let feature = |s: &Shape<'_>, axis, opposite| {
        if s.shape.hull.is_none() && plane.gap > 0. {
            let span = s.box_face(axis).1;
            if span <= band && span + plane.gap > RIGID_CONTACT_M {
                return s.clipped_face(axis, origin, opposite - RIGID_CONTACT_M, u, v);
            }
        }
        s.feature(axis, origin, depth + band, u, v)
    };
    let face_a = feature(a, n, bottom);
    let face_b = feature(b, -n, -top);
    let mut patch = intersection(&face_a, &face_b);
    let local_depth = depth > PENETRATION_M && !patch.is_empty();
    if patch.is_empty() {
        // 容差内的擦边接触可能只剩一对互不覆盖的点。
        let mut shortest = f64::INFINITY;
        let mut witness = DVec2::ZERO;
        for &x in &face_a {
            for &y in &face_b {
                if x.distance_squared(y) < shortest {
                    shortest = x.distance_squared(y);
                    witness = (x + y) * 0.5;
                }
            }
        }
        patch.push(witness);
    } else if plane.gap > 0. && face_a.len().min(face_b.len()) <= 2 {
        // 接受带可让悬在面外的棱进入裁剪结果。作用点取双方见证点的中点，不能沿单侧法线外推力臂。
        for p in &mut patch {
            *p = (nearest(&face_a, *p) + nearest(&face_b, *p)) * 0.5;
        }
    }
    let witness = |p: DVec2| {
        let offset = u * p.x + v * p.y;
        let (high, low) = if local_depth {
            (
                a.surface_height(origin, offset, n, top),
                -b.surface_height(origin, offset, -n, -bottom),
            )
        } else {
            (top, bottom)
        };
        (low - high <= RIGID_CONTACT_M).then_some(ContactPoint {
            point: origin + u * p.x + v * p.y + n * ((high + low) * 0.5),
            depth: (high - low).max(0.),
        })
    };
    let mut contacts: Vec<_> = patch.into_iter().filter_map(witness).collect();
    if local_depth && contacts.iter().all(|c| c.depth + PENETRATION_M < depth) {
        // 穿入带可把相交的两条棱扩成面。最深交点可能在裁剪多边形内部，不能只核对外圈角点。
        let support_a = a.feature(n, origin, PENETRATION_M, u, v);
        let support_b = b.feature(-n, origin, PENETRATION_M, u, v);
        for c in intersection(&support_a, &support_b)
            .into_iter()
            .filter_map(witness)
        {
            if c.depth + PENETRATION_M >= depth {
                contacts.push(c);
            }
        }
    }
    contacts
}
