//! Independent f64 proof for discrepancies just outside the coarse contour mask.
use crate::{Camera, truth};
use bootstarp_render::scene::RigidPose;
use glam::DVec3;
use voxel_render::gpu::e2_resolve::Primitive;
use voxel_render::scene::METERS_PER_VOXEL as M;

#[derive(Clone, Copy)]
pub struct Plane {
    pub normal: DVec3,
    pub offset: f64,
}
impl Plane {
    fn new(normal: DVec3, point: DVec3) -> Self {
        let normal = normal.normalize();
        Self {
            normal,
            offset: normal.dot(point),
        }
    }

    pub fn candidate(p: Primitive, poses: &[RigidPose; 2]) -> Option<Self> {
        let pose = poses[p.entity as usize];
        let (n, a) = if let Some(q) = p.quad() {
            (p.normal()?.as_dvec3(), q.corners()[0].as_dvec3())
        } else {
            let [a, b, c] = p.triangle()?.map(|v| v.as_dvec3());
            ((b - a).cross(c - a), a)
        };
        Some(Self::new(pose.rotation() * n, pose.transform_point(a * M)))
    }

    pub fn reference(h: truth::Hit, poses: &[RigidPose; 2], c: Camera, ray: DVec3) -> Self {
        Self::new(
            poses[h.entity as usize].rotation() * glam::IVec3::from_array(h.normal).as_dvec3(),
            c.eye + ray * h.meters,
        )
    }

    pub fn distance(self, c: Camera, ray: DVec3) -> f64 {
        (self.offset - self.normal.dot(c.eye)) / self.normal.dot(ray)
    }

    pub fn same(self, b: Self) -> bool {
        (self.normal - b.normal).length_squared() <= 1e-18 && (self.offset - b.offset).abs() <= 1e-8
    }
}

fn same(x: Option<Plane>, y: Option<Plane>) -> bool {
    match (x, y) {
        (None, None) => true,
        (Some(x), Some(y)) => x.same(y),
        _ => false,
    }
}

pub fn ray(c: Camera, x: f64, y: f64) -> DVec3 {
    let [r, u, f] = c.basis();
    let [a, b] = c.inv_focal();
    f + r * ((2. * (x + 0.5) / f64::from(c.width) - 1.) * a)
        + u * ((1. - 2. * (y + 0.5) / f64::from(c.height)) * b)
}

pub struct Witness {
    pub direction: [i32; 2],
    pub bracket: [f64; 2],
    pub jump_m: Option<f64>, // None means a coverage edge, not a depth jump.
}
pub struct View<'a, 'm> {
    pub c: Camera,
    pub poses: &'a [RigidPose; 2],
    pub oracle: &'a truth::Scene<'m>,
}
impl View<'_, '_> {
    pub fn witness(
        &self,
        xy: [u32; 2],
        reference: Option<Plane>,
        candidate: Option<Plane>,
    ) -> Option<Witness> {
        let [x, y] = xy.map(f64::from);
        for direction in [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
            [-1, -1],
            [-1, 1],
            [1, -1],
            [1, 1],
        ] {
            let r = |t: f64| {
                ray(
                    self.c,
                    x + f64::from(direction[0]) * t,
                    y + f64::from(direction[1]) * t,
                )
            };
            let s = |t| {
                let ray = r(t);
                self.oracle
                    .trace(self.c.eye, ray, self.c.near, self.c.far)
                    .map(|h| Plane::reference(h, self.poses, self.c, ray))
            };
            let mut previous = Some(0.0);
            for t in [0.25, 0.5, 0.75, 1.] {
                let q = s(t);
                if same(q, reference) {
                    previous = Some(t);
                    continue;
                }
                if let Some(lo) = previous
                    && same(q, candidate)
                {
                    let [mut lo, mut hi] = [lo, t];
                    let mut observed_third = false;
                    for _ in 0..12 {
                        let mid = (lo + hi) * 0.5;
                        let q = s(mid);
                        if same(q, reference) {
                            lo = mid;
                        } else if same(q, candidate) {
                            hi = mid;
                        } else {
                            observed_third = true;
                            break;
                        }
                    }
                    if !observed_third {
                        let jump = if let (Some(a), Some(b)) = (reference, candidate) {
                            let ray = r((lo + hi) * 0.5);
                            let za = a.distance(self.c, ray);
                            let zb = b.distance(self.c, ray);
                            let e = 0.001 * M + 1e-6 * za;
                            if !za.is_finite()
                                || !zb.is_finite()
                                || za <= 0.
                                || zb <= 0.
                                || (za - zb).abs() <= e
                            {
                                previous = None;
                                continue;
                            }
                            Some((za - zb).abs())
                        } else {
                            None
                        };
                        return Some(Witness {
                            direction,
                            bracket: [lo, hi],
                            jump_m: jump,
                        });
                    }
                }
                previous = None;
            }
        }
        None
    }
}
