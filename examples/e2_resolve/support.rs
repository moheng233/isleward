//! Finite support check independent of D32 and of the Resolve locator.
use bootstarp_render::scene::RigidPose;
use glam::{DVec2, DVec3};
use voxel_render::{
    gpu::e2_resolve::{Camera, Primitive},
    scene::METERS_PER_VOXEL as M,
};

// Diagnostic bound for subpixel snapping/projection, not a contour exemption.
pub const MAX_RASTER_GAP_PX: f64 = 0.125;
const SKIRT: f64 = 0.001;

fn clip(poly: Vec<DVec3>, limit: f64, near: bool) -> Vec<DVec3> {
    let mut out = Vec::new();
    let keep = |p: DVec3| if near { p.z >= limit } else { p.z <= limit };
    if let Some(&last) = poly.last() {
        let mut a = last;
        for b in poly {
            if keep(a) != keep(b) {
                let mut q = a + (b - a) * ((limit - a.z) / (b.z - a.z));
                q.z = limit;
                out.push(q);
            }
            if keep(b) {
                out.push(b);
            }
            a = b;
        }
    }
    out
}

fn distance(c: Camera, pose: RigidPose, xy: DVec2, corners: &[DVec3]) -> f64 {
    let [r, u, f] = c.basis();
    let [a, b] = c.inv_focal();
    let in_camera = corners
        .iter()
        .map(|&corner| {
            let d = pose.transform_point(corner * M) - c.eye;
            DVec3::new(r.dot(d), u.dot(d), f.dot(d))
        })
        .collect();
    let polygon = clip(clip(in_camera, c.near, true), c.far, false)
        .into_iter()
        .map(|p| {
            DVec2::new(
                (1.0 + p.x / (a * p.z)) * f64::from(c.width) * 0.5 - 0.5,
                (1.0 - p.y / (b * p.z)) * f64::from(c.height) * 0.5 - 0.5,
            )
        })
        .collect::<Vec<_>>();
    if polygon.len() < 3 {
        return f64::INFINITY;
    }
    let mut side = [false; 2];
    let mut d2 = f64::INFINITY;
    for (&p, &q) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
        let edge = q - p;
        let len = edge.length_squared();
        if len == 0.0 {
            continue;
        }
        let s = edge.perp_dot(xy - p);
        side[0] |= s < -1e-9;
        side[1] |= s > 1e-9;
        let t = (xy - p).dot(edge) / len;
        d2 = d2.min((xy - p - edge * t.clamp(0.0, 1.0)).length_squared());
    }
    if side[0] && side[1] {
        d2.sqrt()
    } else if d2.is_finite() {
        0.0
    } else {
        f64::INFINITY
    }
}

pub fn gap(
    c: Camera,
    pose: RigidPose,
    p: Primitive,
    at: DVec3,
    t: f64,
    [x, y]: [u32; 2],
    flags: impl FnOnce() -> u8,
) -> f64 {
    let xy = DVec2::new(f64::from(x), f64::from(y));
    if let Some(q) = p.quad() {
        let [_, u, v] = q.axes();
        let (u0, v0) = (f64::from(q.source[u]), f64::from(q.source[v]));
        let (u1, v1) = (u0 + f64::from(q.width), v0 + f64::from(q.height));
        if (c.near..=c.far).contains(&t) && (u0..=u1).contains(&at[u]) && (v0..=v1).contains(&at[v])
        {
            return 0.0;
        }
        let flags = flags();
        let base = q.corners().map(|v| v.as_dvec3());
        let mut best = distance(c, pose, xy, &base);
        for (k, (axis, [a, b])) in [(u, [0, 3]), (u, [1, 2]), (v, [0, 1]), (v, [3, 2])]
            .into_iter()
            .enumerate()
        {
            if (flags & (1 << k)) == 0 {
                continue;
            }
            let mut offset = DVec3::ZERO;
            offset[axis] = if k % 2 == 0 { -SKIRT } else { SKIRT };
            let a = base[a];
            let b = base[b];
            best = best.min(distance(c, pose, xy, &[a, b, b + offset, a + offset]));
        }
        best
    } else if let Some([a, b, d]) = p.triangle().map(|v| v.map(|v| v.as_dvec3())) {
        let normal = (b - a).cross(d - a);
        if (c.near..=c.far).contains(&t)
            && [(a, b), (b, d), (d, a)]
                .into_iter()
                .all(|(x, y)| normal.dot((y - x).cross(at - x)) >= 0.0)
        {
            return 0.0;
        }
        distance(c, pose, xy, &[a, b, d])
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;
    #[test]
    fn valid_plane_cannot_authorize_remote_quad() {
        let c = Camera {
            eye: DVec3::new(0.5, -5.0, 0.5) * M,
            forward: DVec3::Y,
            up: DVec3::Z,
            fov_y: 1.0,
            near: 0.01,
            far: 20.0,
            width: 101,
            height: 101,
        };
        let p = Primitive {
            entity: 0,
            node_cell: IVec3::ZERO,
            word: 2 << 18,
            slope: false,
            address: 0,
            physical: 0,
        };
        let pose = RigidPose::default();
        let at = DVec3::new(0.5, 0.0, 0.5);
        assert_eq!(gap(c, pose, p, at, 5.0 * M, [50, 50], || 0), 0.0);
        let q = Primitive {
            node_cell: IVec3::new(16, 0, 0),
            ..p
        };
        assert!(gap(c, pose, q, at, 5.0 * M, [50, 50], || 15) > 100.0);
    }
}
