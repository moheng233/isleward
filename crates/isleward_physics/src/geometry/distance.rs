use crate::{Collider, Hull};
use glam::DVec3;

pub(crate) const FACE_ROUNDOFF_M: f64 = 1e-10;

const NORMALS: [DVec3; 6] = [
    DVec3::X,
    DVec3::NEG_X,
    DVec3::Y,
    DVec3::NEG_Y,
    DVec3::Z,
    DVec3::NEG_Z,
];
const EDGES: [(usize, usize); 12] = [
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
];

pub(crate) enum Nearest {
    Exterior(DVec3, DVec3),
    Interior {
        normal: DVec3,
        point: DVec3,
        depth: f64,
    },
}

pub(crate) enum Convex<'a> {
    Cuboid([DVec3; 8]),
    Hull(&'a Hull),
}

impl<'a> Convex<'a> {
    pub(crate) fn new(collider: &'a Collider) -> Self {
        if let Some(h) = &collider.hull {
            return Self::Hull(h);
        }
        let (lo, hi) = (collider.min, collider.max);
        Self::Cuboid(std::array::from_fn(|i| {
            DVec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        }))
    }

    pub(crate) fn edges(&self) -> impl Iterator<Item = (DVec3, DVec3)> {
        let (vertices, edges): (&[_], &[_]) = match self {
            Self::Cuboid(v) => (v, &EDGES),
            Self::Hull(h) => (&h.vertices, &h.edges),
        };
        edges.iter().map(|&(i, j)| (vertices[i], vertices[j]))
    }

    pub(crate) fn nearest(&self, a: DVec3, b: DVec3) -> Nearest {
        let (vertices, normals): (&[_], &[_]) = match self {
            Self::Cuboid(v) => (v, &NORMALS),
            Self::Hull(h) => (&h.vertices, &h.normals),
        };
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
        for (v, w) in self.edges() {
            let (s, t) = closest_segments(a, b, v, w);
            let p = a.lerp(b, s);
            let q = v.lerp(w, t);
            let d2 = p.distance_squared(q);
            if d2 < closest.0 {
                closest = (d2, p, q);
            }
        }
        Nearest::Exterior(closest.1, closest.2)
    }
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
