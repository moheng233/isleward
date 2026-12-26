use super::{HEIGHT, RADIUS};
use crate::{
    Collider, Pose,
    broad_phase::{Aabb, LocalTree},
};
use glam::DVec3;

const FACE_ROUNDOFF_M: f64 = 1e-10;

#[derive(Clone, Copy)]
pub(super) struct Contact {
    pub normal: DVec3,
    pub depth: f64,
    pub point: DVec3,
}

impl Contact {
    fn world(self, pose: Pose) -> Self {
        Self {
            normal: pose.rotation * self.normal,
            point: pose.point(self.point),
            ..self
        }
    }
}

pub(super) fn surface_contact(
    feet: DVec3,
    pose: Pose,
    tree: &LocalTree,
    index: usize,
    margin: f64,
) -> Option<Contact> {
    let leaves = tree.colliders();
    let hit = local_contact(feet, pose, &leaves[index], margin)?;
    if leaves.len() > 1 && hit.depth < RADIUS {
        let p = hit.point;
        let query = Aabb { min: p, max: p }.expanded(FACE_ROUNDOFF_M);
        // 若同点邻片存在正向支撑，沿凸片内线段就能缩短轴距；该棱不是并集的局部最近点。
        if tree.any(query, |j| j != index && occludes(&leaves[j], p, hit.normal)) {
            return None;
        }
    }
    Some(hit.world(pose))
}

fn occludes(c: &Collider, p: DVec3, n: DVec3) -> bool {
    if let Some(h) = &c.hull {
        return h.vertices.iter().any(|v| (*v - p).dot(n) > FACE_ROUNDOFF_M)
            && h.normals.iter().all(|&axis| {
                h.vertices
                    .iter()
                    .any(|v| (p - *v).dot(axis) <= FACE_ROUNDOFF_M)
            });
    }
    let far = DVec3::select(n.cmpgt(DVec3::ZERO), c.max, c.min);
    (p - p.clamp(c.min, c.max)).abs().max_element() <= FACE_ROUNDOFF_M
        && (far - p).dot(n) > FACE_ROUNDOFF_M
}

pub(super) fn contact(
    feet: DVec3,
    pose: Pose,
    collider: &Collider,
    margin: f64,
) -> Option<Contact> {
    local_contact(feet, pose, collider, margin).map(|hit| hit.world(pose))
}

fn local_contact(feet: DVec3, pose: Pose, collider: &Collider, margin: f64) -> Option<Contact> {
    let foot = pose.local(feet);
    let up = pose.rotation.conjugate() * DVec3::Z;
    let a = foot + up * RADIUS;
    let b = foot + up * (HEIGHT - RADIUS);
    let reach = RADIUS + margin;
    if (a.min(b) - reach).cmpgt(collider.max).any() || (a.max(b) + reach).cmplt(collider.min).any()
    {
        return None;
    }
    let local = if let Some(hull) = &collider.hull {
        convex(a, b, &hull.vertices, &hull.normals, &hull.edges)
    } else {
        let lo = collider.min;
        let hi = collider.max;
        if up == DVec3::Z {
            let p = a.with_z(a.z.max(lo.z).min(b.z));
            let q = p.clamp(lo, hi);
            if p != q {
                return from_points(p, q, reach);
            }
        }
        let vertices = std::array::from_fn::<_, 8, _>(|i| {
            DVec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        });
        convex(
            a,
            b,
            &vertices,
            &[
                DVec3::X,
                -DVec3::X,
                DVec3::Y,
                -DVec3::Y,
                DVec3::Z,
                -DVec3::Z,
            ],
            &[
                (0, 1),
                (0, 2),
                (0, 4),
                (1, 3),
                (1, 5),
                (2, 3),
                (2, 6),
                (3, 7),
                (4, 5),
                (4, 6),
                (5, 7),
                (6, 7),
            ],
        )
    };
    match local {
        Nearest::Exterior(p, q) => from_points(p, q, reach),
        Nearest::Interior {
            normal,
            point,
            depth,
        } => Some(Contact {
            normal,
            point,
            depth: RADIUS + depth,
        }),
    }
}

fn from_points(p: DVec3, q: DVec3, reach: f64) -> Option<Contact> {
    let v = p - q;
    let distance = v.length();
    if distance > reach || distance == 0. {
        return None;
    }
    Some(Contact {
        normal: v / distance,
        point: q,
        depth: RADIUS - distance,
    })
}

enum Nearest {
    Exterior(DVec3, DVec3),
    Interior {
        normal: DVec3,
        point: DVec3,
        depth: f64,
    },
}

fn convex(
    a: DVec3,
    b: DVec3,
    vertices: &[DVec3],
    normals: &[DVec3],
    edges: &[(usize, usize)],
) -> Nearest {
    let plane = |n: DVec3| {
        vertices
            .iter()
            .map(|v| v.dot(n))
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut enter = 0_f64;
    let mut leave = 1_f64;
    let mut exit = (f64::INFINITY, DVec3::ZERO, a);
    let mut closest = (f64::INFINITY, a, a);
    for &n in normals {
        let offset = plane(n);
        let da = offset - a.dot(n);
        let db = offset - b.dot(n);
        if da.max(db) < exit.0 {
            exit = (da.max(db), n, if da > db { a } else { b });
        }
        if da < 0. && db < 0. {
            enter = f64::INFINITY;
        } else if da < 0. {
            enter = enter.max(da / (da - db));
        } else if db < 0. {
            leave = leave.min(da / (da - db));
        }
        for (p, d) in [(a, da), (b, db)] {
            if d > 0. || d * d >= closest.0 {
                continue;
            }
            let q = p + n * d;
            if normals
                .iter()
                .all(|&m| q.dot(m) <= plane(m) + FACE_ROUNDOFF_M)
            {
                closest = (d * d, p, q);
            }
        }
    }
    if enter <= leave {
        let (depth, normal, p) = exit;
        return Nearest::Interior {
            normal,
            point: p + normal * depth,
            depth,
        };
    }
    for &(i, j) in edges {
        let (s, t) = closest_segments(a, b, vertices[i], vertices[j]);
        let p = a.lerp(b, s);
        let q = vertices[i].lerp(vertices[j], t);
        let d2 = p.distance_squared(q);
        if d2 < closest.0 {
            closest = (d2, p, q);
        }
    }
    Nearest::Exterior(closest.1, closest.2)
}

fn closest_segments(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (f64, f64) {
    const SEGMENT_MIN_M2: f64 = 1.0e-30;
    const GRAM_DET_MIN_M4: f64 = 1.0e-30;
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (mut s, mut t);
    if a <= SEGMENT_MIN_M2 && e <= SEGMENT_MIN_M2 {
        return (0.0, 0.0);
    }
    if a <= SEGMENT_MIN_M2 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= SEGMENT_MIN_M2 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            s = if denom.abs() > GRAM_DET_MIN_M4 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (s, t)
}
