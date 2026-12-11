//! Shared by the two E1 columns. This is an entity/whole-view reject, not a pixel hit test.
use crate::View;
use bootstarp_render::scene::RigidPose;
use glam::{DVec3, IVec3};
use voxel_render::scene::METERS_PER_VOXEL as M;

/// Integer voxel bounds [lo, hi]; hi is the geometrical plane *after* the last cell.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub lo: IVec3,
    pub hi: IVec3,
}

pub struct Projection {
    pub visible: bool,
    pub rect: [i32; 4],
}

pub fn project(b: Bounds, pose: RigidPose, v: &View) -> Projection {
    let a = b.lo.as_dvec3();
    let b = b.hi.as_dvec3();
    let corners: [_; 8] = std::array::from_fn(|i| {
        let p = DVec3::new(
            if i & 1 == 0 { a.x } else { b.x },
            if i & 2 == 0 { a.y } else { b.y },
            if i & 4 == 0 { a.z } else { b.z },
        );
        v.vp * pose.transform_point(p * M).extend(1.)
    });
    // Uncertain plane classifications are included (GPU rays use f32). Reverse-Z clip box:
    // far=z>=0, near=w-z>=0, regardless of perspective/orthographic projection.
    let magnitude = corners
        .iter()
        .map(|c| c.abs().max_element())
        .fold(1., f64::max);
    let guard = 64. * f64::from(f32::EPSILON) * magnitude;
    let visible = !(0..6).any(|p| {
        corners
            .iter()
            .all(|c| [c.w + c.x, c.w - c.x, c.w + c.y, c.w - c.y, c.z, c.w - c.z][p] < -guard)
    });
    let (w, h) = (i64::from(v.width), i64::from(v.height));
    let full = [0, 0, w as i32, h as i32];
    // Pixel broad phase is independent of whole-view culling. If w can cross zero, the
    // projected corner hull is NOT bounded: use the full viewport, including eye-inside.
    if corners.iter().any(|c| c.w <= guard) {
        return Projection {
            visible,
            rect: full,
        };
    }
    let mut lo = [w, h];
    let mut hi = [0i64; 2];
    for c in corners {
        // Bound the divided f32 coordinates outward, then expand to integer pixel centers.
        for (k, a, extent) in [(0, c.x, w), (1, -c.y, h)] {
            let q = a / c.w;
            let error = guard * (1. + q.abs()) / (c.w - guard);
            let l = ((1. + q - error) * 0.5 * extent as f64).floor() as i64;
            let u = ((1. + q + error) * 0.5 * extent as f64).ceil() as i64;
            lo[k] = lo[k].min(l.saturating_sub(1));
            hi[k] = hi[k].max(u.saturating_add(1));
        }
    }
    Projection {
        visible,
        rect: [
            lo[0].clamp(0, w) as i32,
            lo[1].clamp(0, h) as i32,
            hi[0].clamp(0, w) as i32,
            hi[1].clamp(0, h) as i32,
        ],
    }
}
