//! Conservative page test in the exact grid used by `clip_for_grid_point`.
use glam::{DMat4, DVec3, DVec4, Mat4};

use super::{super::build::PAGE_SLOTS, FrameTransform, METERS_PER_VOXEL};

// Signed page keys can touch either i32 extreme. Never build the upper
// endpoint in i32, or convert absolute grid coordinates to f32.
pub(super) struct Frustum {
    center_offset: DVec3,
    size: DVec3,
    planes: [DVec4; 6],
    error_scale: DVec4,
}

impl Frustum {
    pub(super) fn new(frame: &FrameTransform) -> Self {
        let size = DVec3::from_array(PAGE_SLOTS.map(|s| (s as f64) * voxel::BLOCK_SIZE as f64));
        Self::with_fixed_extent(frame, size)
    }

    fn with_fixed_extent(frame: &FrameTransform, size: DVec3) -> Self {
        let half = size * 0.5;
        let grid = DVec4::from_array(frame.camera_grid.map(f64::from)).truncate();
        let residual = DVec4::from_array(frame.camera_residual.map(f64::from)).truncate();
        let m: DMat4 = Mat4::from_cols_array_2d(&frame.relative_voxel_to_clip).as_dmat4();
        let [x, y, z, w] = std::array::from_fn(|i| m.row(i));
        // WebGPU clip volume: -w <= x,y <= w and 0 <= z <= w, including
        // reverse-Z infinite projections (the constant plane needs no division).
        let planes = [w + x, w - x, w + y, w - y, z, w - z].map(|p| {
            let support = p.truncate().abs().dot(half + DVec3::ONE);
            p.with_w(p.w + support)
        });
        // Bound roundoff using magnitudes *before* cancellation (not |clip|).
        // Allow for int conversion, opposite-extreme correction, residual
        // subtraction and the matrix dot products, in addition to one voxel.
        let weight = (w.abs() + x.abs().max(y.abs()).max(z.abs())) * (32.0 * f32::EPSILON as f64);
        Self {
            size,
            center_offset: half - grid - residual,
            planes,
            error_scale: weight.with_w(weight.w + weight.truncate().dot(half + residual.abs())),
        }
    }

    pub(super) fn intersects(&self, key: [i32; 3]) -> bool {
        let center =
            (DVec3::from_array(key.map(f64::from)) * self.size + self.center_offset).extend(1.0);
        let error = self.error_scale.dot(center.abs());
        // Don't rely on overflow/denormal behavior of an extreme projection.
        if error >= f32::MAX as f64 * f32::EPSILON as f64 {
            return true;
        }
        !self
            .planes
            .iter()
            .any(|p| p.dot(center) < -error - f32::MIN_POSITIVE as f64 * 16.0)
    }

    pub(super) fn bounds_test(frame: &FrameTransform) -> impl Fn(DVec3, DVec3) -> bool + use<> {
        let f = Self::with_fixed_extent(frame, DVec3::ZERO);
        move |min, max| {
            let half = (max - min) * (0.5 / METERS_PER_VOXEL);
            let center = ((min + max) * (0.5 / METERS_PER_VOXEL) + f.center_offset).extend(1.);
            let error = f.error_scale.dot(center.abs() + half.extend(0.));
            if error >= f32::MAX as f64 * f32::EPSILON as f64 {
                return true;
            }
            !f.planes.iter().any(|p| {
                p.dot(center) + p.truncate().abs().dot(half)
                    < -error - f32::MIN_POSITIVE as f64 * 16.
            })
        }
    }
}
