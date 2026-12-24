use super::{Collider, DVec3, Pose};
use crate::precision::{
    AXIS_CLOSING_MPS, AXIS_MIN_LENGTH_SQ, AXIS_TIE_DEPTH_M, EDGE_DET_MIN_M2, HULL_MERGE_M,
    MANIFOLD_MARGIN_M, PENETRATION_M, RIGID_CONTACT_M,
};
use glam::{DMat3, DVec2};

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

    fn project(&self, axis: DVec3, origin: DVec3) -> (f64, f64) {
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

    fn surface_height(&self, origin: DVec3, p: DVec3, n: DVec3, support: f64) -> f64 {
        let mut height = support;
        self.normals(|axis| {
            let cosine = axis.dot(n);
            if cosine * cosine < AXIS_MIN_LENGTH_SQ {
                return;
            }
            let (lo, hi) = self.project(axis, origin);
            let limit = if cosine > 0. { hi } else { lo };
            height = height.min((limit - p.dot(axis)) / cosine);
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

    fn nearest_axis(&self, n: DVec3) -> DVec3 {
        let mut best = DVec3::ZERO;
        self.normals(|axis| {
            let cosine = axis.dot(n);
            if cosine.abs() > best.dot(n) {
                best = axis * cosine.signum();
            }
        });
        best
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
        let mut visit = |local: DVec3| {
            let p = self.axes * local + (self.pose.translation - origin);
            if p.dot(normal) >= limit {
                points.push(DVec2::new(p.dot(u), p.dot(v)));
            }
        };
        if let Some(hull) = &self.shape.hull {
            hull.vertices.iter().copied().for_each(visit);
        } else {
            let lo = self.shape.min;
            let hi = self.shape.max;
            for x in [lo.x, hi.x] {
                for y in [lo.y, hi.y] {
                    for z in [lo.z, hi.z] {
                        visit(DVec3::new(x, y, z));
                    }
                }
            }
        }
        convex_hull(points)
    }
}

#[derive(Clone, Copy)]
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
    separating_axis(a, b, DVec3::ZERO)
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
    let origin = a.pose.translation;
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
    let mut test = |axis: DVec3, source| {
        let len = axis.length_squared();
        if len < AXIS_MIN_LENGTH_SQ {
            return;
        }
        let axis = axis / len.sqrt();
        let (amin, amax) = a.project(axis, origin);
        let (bmin, bmax) = b.project(axis, origin);
        consider(bmin - amax, axis, source);
        consider(amin - bmax, -axis, source);
    };
    a.normals(|n| test(n, AxisSource::FirstFace));
    b.normals(|n| test(n, AxisSource::SecondFace));
    a.edges(|ea| b.edges(|eb| test(ea.cross(eb), AxisSource::Edges(ea, eb))));
    best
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

fn contains(poly: &[DVec2], p: DVec2) -> bool {
    match poly {
        [] => false,
        [a] => a.abs_diff_eq(p, MANIFOLD_MARGIN_M),
        [a, b] => {
            let d = *b - *a;
            d.perp_dot(p - *a).abs() <= MANIFOLD_MARGIN_M * d.length()
                && (p - *a).dot(p - *b) <= MANIFOLD_MARGIN_M * d.length()
        }
        _ => edges(poly)
            .all(|(a, b)| (b - a).perp_dot(p - a) >= -MANIFOLD_MARGIN_M * (b - a).length()),
    }
}

fn intersection(a: &[DVec2], b: &[DVec2]) -> Vec<DVec2> {
    // 接受带允许棱贴近面边缘，但不能把面角并入棱，凭空增加承压宽度。
    let mut points = Vec::new();
    if a.len().min(3) <= b.len() {
        points.extend(a.iter().copied().filter(|&p| contains(b, p)));
    }
    if b.len().min(3) <= a.len() {
        points.extend(b.iter().copied().filter(|&p| contains(a, p)));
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
                points.push(p + t * d);
            }
        }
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
            if span <= MANIFOLD_MARGIN_M && span + plane.gap > RIGID_CONTACT_M {
                return s.clipped_face(axis, origin, opposite - RIGID_CONTACT_M, u, v);
            }
        }
        s.feature(axis, origin, depth + MANIFOLD_MARGIN_M, u, v)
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
    }
    patch
        .into_iter()
        .filter_map(|p| {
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
        })
        .collect()
}
