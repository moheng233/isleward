use super::{Checks, Frame, Site};
use glam::{DQuat, DVec3};
use isleward_physics::{Body, Collider, Pose};

const ROUND: f64 = 1e-10;
const BAND: f64 = 1e-8;
const PARALLEL: f64 = 1e-11;

#[derive(Clone, Copy)]
struct Plane {
    n: DVec3,
    d: f64,
}

struct Polytope {
    vertices: Vec<DVec3>,
    faces: Vec<Plane>,
    edges: Vec<DVec3>,
}

fn direction(v: DVec3) -> Option<DVec3> {
    (v.length() > PARALLEL).then(|| v.normalize())
}

fn span(points: &[DVec3], n: DVec3) -> (f64, f64) {
    points
        .iter()
        .map(|p| p.dot(n))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (l.min(x), h.max(x))
        })
}

impl Polytope {
    fn new(pose: Pose, c: &Collider) -> Result<Self, &'static str> {
        let vertices: Vec<_> = if let Some(hull) = &c.hull {
            hull.vertices.iter().map(|&p| pose.point(p)).collect()
        } else {
            (0..8)
                .map(|i| {
                    pose.point(DVec3::new(
                        if i & 1 == 0 { c.min.x } else { c.max.x },
                        if i & 2 == 0 { c.min.y } else { c.max.y },
                        if i & 4 == 0 { c.min.z } else { c.max.z },
                    ))
                })
                .collect()
        };
        if !(4..=32).contains(&vertices.len()) || vertices.iter().any(|v| !v.is_finite()) {
            return Err("invalid or oversized convex piece");
        }
        // 不使用生产碰撞体的法线、棱或流形；三点定义支撑面，两面共线定义棱。
        let mut faces: Vec<Plane> = Vec::new();
        for (i, &a) in vertices.iter().enumerate() {
            for (j, &b) in vertices[..i].iter().enumerate() {
                for &p in &vertices[..j] {
                    let Some(mut n) = direction((a - b).cross(p - b)) else {
                        continue;
                    };
                    let (lo, hi) = span(&vertices, n);
                    if hi - lo <= ROUND {
                        return Err("flat convex piece");
                    }
                    if a.dot(n) - lo <= ROUND {
                        n = -n;
                    } else if hi - a.dot(n) > ROUND {
                        continue;
                    }
                    if !faces.iter().any(|f| f.n.distance(n) < PARALLEL) {
                        faces.push(Plane { n, d: n.dot(a) });
                    }
                }
            }
        }
        let mut edges: Vec<DVec3> = Vec::new();
        for (i, &p) in vertices.iter().enumerate() {
            for &q in &vertices[..i] {
                let Some(u) = direction(p - q) else { continue };
                let common = faces.iter().filter(|f| {
                    (p.dot(f.n) - f.d).abs() <= ROUND && (q.dot(f.n) - f.d).abs() <= ROUND
                });
                if common.count() >= 2 && !edges.iter().any(|e| e.cross(u).length() < PARALLEL) {
                    edges.push(u);
                }
            }
        }
        if faces.len() < 4 || edges.len() < 3 {
            return Err("degenerate hull");
        }
        Ok(Self {
            vertices,
            faces,
            edges,
        })
    }

    fn dimension(&self, plane: Plane) -> u8 {
        let points: Vec<_> = self
            .vertices
            .iter()
            .copied()
            .filter(|v| (v.dot(plane.n) - plane.d).abs() <= ROUND)
            .collect();
        let Some(&a) = points.first() else { return 3 };
        let Some(u) = points.iter().find_map(|&b| direction(b - a)) else {
            return 0;
        };
        if points.iter().any(|p| u.cross(*p - a).length() > ROUND) {
            2
        } else {
            1
        }
    }
}

fn intersect(a: Plane, b: Plane, c: Plane) -> Option<DVec3> {
    let det = a.n.dot(b.n.cross(c.n));
    (det.abs() > PARALLEL)
        .then(|| (a.d * b.n.cross(c.n) + b.d * c.n.cross(a.n) + c.d * a.n.cross(b.n)) / det)
}

fn smooth_seam(parts: &[Polytope], p: DVec3) -> Option<DVec3> {
    let mut edges = Vec::new();
    for part in parts {
        if part.faces.iter().any(|f| p.dot(f.n) > f.d + ROUND) {
            continue;
        }
        let active: Vec<_> = part
            .faces
            .iter()
            .filter(|f| (p.dot(f.n) - f.d).abs() <= ROUND)
            .collect();
        let [a, b] = active[..] else { return None };
        edges.push([a.n, b.n]);
    }
    // 仅消去两片同面、同一条棱且分别占据棱两侧的内部拼缝。
    let [first, second] = edges[..] else {
        return None;
    };
    for n in first {
        if second.iter().any(|m| n.distance(*m) < PARALLEL)
            && direction(n.cross(first[0] + first[1]))?
                .dot(direction(n.cross(second[0] + second[1]))?)
                < -1. + PARALLEL
        {
            return Some(n);
        }
    }
    None
}

fn separation(left: &Polytope, right: &Polytope) -> (f64, Vec<DVec3>) {
    separating_axes(left, right, BAND)
}

pub(crate) fn predicted_contact(bodies: &[Body], distance: f64) -> bool {
    let shapes = pieces(bodies).unwrap();
    let [left, right] = shapes.as_slice() else {
        panic!("expected one pair")
    };
    left.iter().any(|a| {
        right
            .iter()
            .any(|b| separating_axes(a, b, distance).0 < distance)
    })
}

fn separating_axes(left: &Polytope, right: &Polytope, cutoff: f64) -> (f64, Vec<DVec3>) {
    let crosses = left.edges.iter().flat_map(|u| {
        right
            .edges
            .iter()
            .filter_map(move |&v| direction(u.cross(v)))
    });
    let mut best = f64::NEG_INFINITY;
    let mut normals: Vec<DVec3> = Vec::new();
    let normals_on_faces = left.faces.iter().chain(&right.faces).map(|f| f.n);
    for axis in normals_on_faces.chain(crosses) {
        let (l, h) = span(&left.vertices, axis);
        let (s, t) = span(&right.vertices, axis);
        for (n, gap) in [(axis, s - h), (-axis, l - t)] {
            if gap > cutoff {
                return (gap, Vec::new());
            }
            best = best.max(gap);
            if gap.abs() <= ROUND && !normals.iter().any(|u| u.distance(n) < PARALLEL) {
                normals.push(n);
            }
        }
    }
    (best, normals)
}

fn patch(
    a: usize,
    b: usize,
    left: &Polytope,
    right: &Polytope,
    out: &mut Vec<Site>,
) -> Result<(), &'static str> {
    let (best, normals) = separation(left, right);
    if best > BAND {
        return Ok(());
    }
    if best < -ROUND {
        return Err("initial interpenetration");
    }
    if best > ROUND || normals.is_empty() {
        return Err("nonzero gap in contact band");
    }
    let axis = direction(normals.iter().copied().sum()).ok_or("nonpointed normals")?;
    let face = Plane {
        n: axis,
        d: span(&left.vertices, axis).1,
    };
    let dims = [left.dimension(face), right.dimension(face)];
    if dims.contains(&3) {
        return Err("inconsistent support planes");
    }
    let n = if normals.len() == 1 {
        axis
    } else {
        DVec3::ZERO
    };
    let mut hit = false;
    let planes: Vec<_> = left.faces.iter().chain(&right.faces).copied().collect();
    for (i, &l) in planes.iter().enumerate() {
        for &r in &planes[..i] {
            let Some(p) = intersect(face, l, r) else {
                continue;
            };
            if !p.is_finite() || planes.iter().any(|q| p.dot(q.n) > q.d + ROUND) {
                continue;
            }
            hit = true;
            if !out.iter().any(|s| {
                s.a == a && s.b == b && p.distance(s.p) <= ROUND && n.distance(s.n) < PARALLEL
            }) {
                out.push(Site { a, b, p, n, dims });
            }
        }
    }
    if !hit {
        return Err("no certified intersection vertex");
    }
    Ok(())
}

fn pieces(bodies: &[Body]) -> Result<Vec<Vec<Polytope>>, &'static str> {
    if bodies.iter().map(|b| b.colliders.len()).sum::<usize>() > 128 {
        return Err("too many convex pieces");
    }
    bodies
        .iter()
        .map(|b| {
            b.colliders
                .iter()
                .map(|c| Polytope::new(b.pose, c))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect()
}

fn vertices(body: &Body) -> Result<Vec<DVec3>, &'static str> {
    let mut out = Vec::new();
    for c in body.colliders.iter() {
        out.extend(Polytope::new(body.pose, c)?.vertices);
    }
    if !(4..=32).contains(&out.len()) {
        return Err("unsupported landing geometry");
    }
    Ok(out)
}

pub(super) fn lowest(body: &Body, normal: DVec3) -> Result<f64, &'static str> {
    Ok(span(&vertices(body)?, normal).0)
}

// 仅重建整块刚体在解析平面上的邻近落姿，不能把每个近面顶点独立压平。
pub(super) fn seated(body: &Body, normal: DVec3) -> Result<(Body, f64), &'static str> {
    let points = vertices(body)?;
    if span(&points, normal).0 < -ROUND {
        return Err("landing interpenetration");
    }
    let near: Vec<_> = points
        .iter()
        .copied()
        .filter(|p| p.dot(normal).abs() <= BAND)
        .collect();
    let mut best = None;
    for (i, &a) in near.iter().enumerate() {
        for (j, &b) in near[..i].iter().enumerate() {
            for &c in &near[..j] {
                let Some(mut axis) = direction((b - a).cross(c - a)) else {
                    continue;
                };
                if axis.dot(normal) < 0. {
                    axis = -axis;
                }
                let h = span(&points, axis).0;
                if a.dot(axis) - h > ROUND {
                    continue;
                }
                let v = axis.cross(normal);
                let q = DQuat::from_xyzw(v.x, v.y, v.z, 1. + axis.dot(normal)).normalize();
                let center = body.center();
                let delta = (axis.dot(center) - h - normal.dot(center)) * normal;
                let shift = points
                    .iter()
                    .map(|p| {
                        let r = *p - center;
                        (delta + q * r - r).length()
                    })
                    .fold(0., f64::max);
                if shift <= BAND && best.as_ref().is_none_or(|&(_, d)| shift < d) {
                    let mut result = body.clone();
                    result.pose.rotation = q * body.pose.rotation;
                    result.pose.translation =
                        center + delta - result.pose.rotation * body.mass.center;
                    best = Some((result, shift));
                }
            }
        }
    }
    best.ok_or("no rigid supporting face within contact band")
}

pub(super) fn check_frame(c: &mut Checks, f: &Frame) {
    let Ok(before) = pieces(&f.before) else {
        c.undecided("invalid input geometry");
        return;
    };
    for r in f
        .contacts
        .iter()
        .filter(|r| r.time == 0. && r.normal_impulse > 1e-10)
    {
        for (id, n) in [(r.first, r.normal), (r.second, -r.normal)] {
            let i = f.before.iter().position(|b| b.id == id).unwrap();
            let gap = before[i]
                .iter()
                .map(|piece| {
                    let support = (span(&piece.vertices, n).1 - r.point.dot(n)).abs();
                    piece
                        .faces
                        .iter()
                        .map(|p| r.point.dot(p.n) - p.d)
                        .fold(support, f64::max)
                })
                .fold(f64::INFINITY, f64::min);
            c.scalar(
                "loaded-surface[m]",
                format_args!("{id} {:?}", r.point),
                gap,
                0.,
                BAND,
            );
        }
    }
    let Ok(after) = pieces(&f.after) else {
        c.undecided("invalid result geometry");
        return;
    };
    for (b, right) in after.iter().enumerate() {
        for (a, left) in after[..b].iter().enumerate() {
            if f.after[a].prescribed && f.after[b].prescribed {
                continue;
            }
            let mut depth = 0_f64;
            for l in left {
                for r in right {
                    depth = depth.max(-separation(l, r).0);
                }
            }
            c.scalar(
                "final-penetration[m]",
                format_args!("{}:{}", f.after[a].id, f.after[b].id),
                depth,
                0.,
                ROUND,
            );
        }
    }
}

pub(crate) fn check_advance(c: &mut Checks, f: &Frame) {
    for (prev, next) in f.audit.substeps.iter().zip(f.audit.substeps.iter().skip(1)) {
        // 不能拿校正后的高度证明推进没有越过接触。若发生滚动或贴面，还要复核其落点。
        let mut start = &prev.path;
        for end in [&next.fit_from, &next.before] {
            if end.is_empty() || start.iter().zip(end).all(|(a, b)| a.pose == b.pose) {
                continue;
            }
            assert_eq!(f.before.len(), end.len());
            let mut bodies = f.before.clone();
            for (b, m) in bodies.iter_mut().zip(end) {
                assert_eq!(b.id, m.id);
                b.pose = m.pose;
            }
            check_depth(c, &bodies, next.time);
            start = end;
        }
    }
}

fn check_depth(c: &mut Checks, bodies: &[Body], time: f64) {
    let Ok(parts) = pieces(bodies) else {
        c.undecided("invalid swept geometry");
        return;
    };
    let mut deepest = (0_f64, 0, 0);
    for (b, right) in parts.iter().enumerate() {
        for (a, left) in parts[..b].iter().enumerate() {
            if bodies[a].prescribed && bodies[b].prescribed {
                continue;
            }
            for l in left {
                for r in right {
                    let d = -separation(l, r).0;
                    if d > deepest.0 {
                        deepest = (d, bodies[a].id, bodies[b].id);
                    }
                }
            }
        }
    }
    c.scalar(
        "advance-penetration[m]",
        format_args!("t={time}:{}:{}", deepest.1, deepest.2),
        deepest.0,
        0.,
        1e-5,
    );
}

pub(super) fn contacts(bodies: &[Body]) -> Result<Vec<Site>, &'static str> {
    let parts = pieces(bodies)?;
    let mut out = Vec::new();
    for b in 0..bodies.len() {
        for a in 0..b {
            if bodies[a].prescribed && bodies[b].prescribed {
                continue;
            }
            let start = out.len();
            for l in &parts[a] {
                for r in &parts[b] {
                    patch(a, b, l, r, &mut out)?;
                }
            }
            for site in &mut out[start..] {
                if site.n != DVec3::ZERO {
                    continue;
                }
                for (i, k, sign) in [(a, 0, 1.), (b, 1, -1.)] {
                    if let Some(n) = smooth_seam(&parts[i], site.p) {
                        site.n = sign * n;
                        site.dims[k] = 2;
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::cube;

    #[test]
    fn seating_is_rigid_and_cannot_manufacture_a_face() {
        let mut b = cube(2, 1., DVec3::Z * (0.5 + 3e-9), DVec3::ZERO);
        b.pose.rotation = DQuat::from_rotation_x(4e-9);
        let (exact, shift) = seated(&b, DVec3::Z).unwrap();
        assert!((3e-9..=BAND).contains(&shift));
        assert!(lowest(&exact, DVec3::Z).unwrap().abs() < 1e-14);
        assert!(exact.pose.rotation.to_scaled_axis().length() < 1e-14);
        b.pose.translation.z = 0.5 + 2.1e-8;
        assert!(seated(&b, DVec3::Z).is_err());
        b.pose.rotation = DQuat::from_rotation_x(4e-8);
        assert!(seated(&b, DVec3::Z).is_err());
        b.pose.translation.z = 0.5;
        assert!(seated(&b, DVec3::Z).is_err());
    }

    #[test]
    fn audit_rejects_phantom_pressure_and_uncorrected_overlap() {
        let mut bodies = [
            cube(1, 1., DVec3::ZERO, DVec3::ZERO),
            cube(2, 1., DVec3::Z, DVec3::ZERO),
        ];
        bodies[0].prescribed = true;
        bodies[1].gravity = -9.81 * DVec3::Z;
        let mut c = Checks::default();
        let mut frame = crate::world::World::default().step(&mut c, &mut bodies);
        check_frame(&mut c, &frame);
        assert!(!c.failed());
        let p = frame.contacts[0].point;
        frame.contacts[0].point.z += 1e-5;
        check_frame(&mut c, &frame);
        assert_eq!(c.first_rule, Some("loaded-surface[m]"));
        frame.contacts[0].point = p;
        frame.after[1].pose.translation.z -= 1e-6;
        let mut c = Checks::default();
        check_frame(&mut c, &frame);
        assert_eq!(c.first_rule, Some("final-penetration[m]"));
    }

    #[test]
    fn clipped_face_retains_all_extreme_moment_arms() {
        let a = cube(1, 1., DVec3::NEG_Z * 0.5, DVec3::ZERO);
        let mut b = cube(2, 1., DVec3::Z * 0.5, DVec3::ZERO);
        b.pose.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
        let sites = contacts(&[a, b]).unwrap();
        assert_eq!(sites.len(), 8);
        for s in sites {
            assert!(s.n.distance(DVec3::Z) < 1e-12 && s.dims == [2, 2]);
            let p = s.p.abs();
            assert!((p.max_element() - 0.5).abs() <= 1e-12 && p.z.abs() < 1e-12);
            assert!((p.x + p.y - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        }
    }

    #[test]
    fn gap_band_and_penetration_are_distinct() {
        let check = |gap| {
            contacts(&[
                cube(1, 1., DVec3::ZERO, DVec3::ZERO),
                cube(2, 1., DVec3::Z * (1. + gap), DVec3::ZERO),
            ])
        };
        assert!(check(2e-8).unwrap().is_empty());
        assert!(check(2e-9).is_err());
        assert!(check(-2e-9).is_err());
        let sites = check(0.).unwrap();
        assert_eq!(sites.len(), 4);
        assert!(sites.iter().all(|s| s.p.z == 0.5));
    }
}
