use crate::{Result, workload::Motion};
use glam::{DMat4, DVec3, DVec4};
use voxel::VoxelModel;
use voxel_render::scene::METERS_PER_VOXEL;

pub const NEAR: f64 = 0.025;
pub const FAR: f64 = 512.;
pub const FOV: f64 = crate::workload::FOV_Y_DEG.to_radians();
pub fn to_sun() -> DVec3 {
    DVec3::new(-0.43, -0.64, 0.72).normalize()
}

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub eye: DVec3,
    pub forward: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub vp: DMat4,
    pub near: f64,
    pub far: f64,
    pub fov_y: f64,
    pub ortho_height: Option<f64>,
    pub width: u32,
    pub height: u32,
}

fn camera(
    eye: DVec3,
    dir: DVec3,
    up: DVec3,
    near: f64,
    far: f64,
    extent: (u32, u32),
    ortho: Option<f64>,
) -> View {
    let (width, height) = extent;
    let f = dir.normalize();
    let r = f.cross(up).normalize();
    let u = r.cross(f);
    let aspect = f64::from(width) / f64::from(height);
    let n = near;
    let z = far;
    let proj = if let Some(h) = ortho {
        DMat4::from_cols(
            DVec4::X * (2. / (h * aspect)),
            DVec4::Y * (2. / h),
            DVec4::Z / (z - n),
            DVec4::new(0., 0., z / (z - n), 1.),
        )
    } else {
        let k = 1. / (0.5 * FOV).tan();
        DMat4::from_cols(
            DVec4::X * (k / aspect),
            DVec4::Y * k,
            DVec4::new(0., 0., n / (z - n), -1.),
            DVec4::Z * (n * z / (z - n)),
        )
    };
    View {
        eye,
        forward: f,
        right: r,
        up: u,
        vp: proj * glam::dcamera::rh::view::look_at_mat4(eye, eye + f, u),
        near: n,
        far: z,
        fov_y: FOV,
        ortho_height: ortho,
        width,
        height,
    }
}
fn corners(lo: DVec3, hi: DVec3) -> [DVec3; 8] {
    std::array::from_fn(|i| {
        DVec3::new(
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        )
    })
}

/// 所有候选共同的当前帧场景界。局部含末格，变换前转为半开格上界。
pub fn scene_bounds(m: &Motion, models: &[VoxelModel]) -> Result<(DVec3, DVec3)> {
    if models.len() != m.poses.len() || models.len() != 31 {
        return Err("须有31个一致的刚体和模型".into());
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for (pose, model) in m.poses.iter().zip(models) {
        let bb = model.snapshot().aabb().ok_or("空刚体")?;
        for p in corners(
            bb.min.as_dvec3() * METERS_PER_VOXEL,
            (bb.max.as_dvec3() + DVec3::ONE) * METERS_PER_VOXEL,
        ) {
            let q = pose.transform_point(p);
            lo = lo.min(q);
            hi = hi.max(q);
        }
    }
    Ok((lo, hi))
}

/// Practical splits（λ=.55），按各切片的外接球拟合，投影中心按 shadow texel 对齐。
/// 灯光的深度范围涵盖实际场景的全部投影体，不限于相机视锥中的接收面。
pub fn views(
    m: &Motion,
    bounds: (DVec3, DVec3),
    w: u32,
    h: u32,
    shadow: u32,
) -> ([View; 4], [f32; 3]) {
    let main = camera(m.eye, m.forward, m.up, NEAR, FAR, (w, h), None);
    let bound = corners(bounds.0, bounds.1);
    let last = (bound
        .iter()
        .map(|p| (*p - main.eye).dot(main.forward))
        .fold(0., f64::max)
        + 1.)
        .clamp(3., FAR);
    let splits: [f64; 3] = std::array::from_fn(|i| {
        let a = (i + 1) as f64 / 3.;
        0.55 * NEAR * (last / NEAR).powf(a) + 0.45 * (NEAR + (last - NEAR) * a)
    });
    let light = -to_sun();
    let r = light.cross(DVec3::Z).normalize();
    let u = r.cross(light);
    let loz = bound
        .iter()
        .map(|p| p.dot(light))
        .fold(f64::INFINITY, f64::min)
        - 2.;
    let hiz = bound
        .iter()
        .map(|p| p.dot(light))
        .fold(f64::NEG_INFINITY, f64::max)
        + 2.;
    let mut out = [main; 4];
    for i in 0..3 {
        let a = if i == 0 { NEAR } else { splits[i - 1] };
        let b = splits[i];
        let center = main.eye + main.forward * ((a + b) * 0.5);
        let y = b * (FOV * 0.5).tan();
        let x = y * f64::from(w) / f64::from(h);
        // 保守地覆盖整段视锥，额外两个纹素给 snap 和 PCF 边界。量化半径抑制漂移。
        let radius = ((x * x + y * y + ((b - a) * 0.5).powi(2)).sqrt() * 16.).ceil() / 16.;
        // 远景接收面集中在小小的主体上：以完整场景在光空间的投影保守裁紧，
        // 不拿整个几百米长的空气视锥稀释有效 shadow texel。
        let fit = |axis: DVec3| {
            let c = axis.dot(center);
            let a = (c - radius).max(
                bound
                    .iter()
                    .map(|p| p.dot(axis))
                    .fold(f64::INFINITY, f64::min),
            );
            let b = (c + radius).min(
                bound
                    .iter()
                    .map(|p| p.dot(axis))
                    .fold(f64::NEG_INFINITY, f64::max),
            );
            if a < b {
                ((a + b) * 0.5, b - a)
            } else {
                (c, 2. * radius)
            }
        };
        let ((cx, dx), (cy, dy)) = (fit(r), fit(u));
        let extent =
            (dx.max(dy) * 16.).ceil().max(1.) / 16. * f64::from(shadow) / f64::from(shadow - 4);
        let texel = extent / f64::from(shadow);
        let cx = (cx / texel).round() * texel;
        let cy = (cy / texel).round() * texel;
        let eye = r * cx + u * cy + light * loz;
        out[i + 1] = camera(
            eye,
            light,
            DVec3::Z,
            0.01,
            hiz - loz,
            (shadow, shadow),
            Some(extent),
        );
    }
    (out, splits.map(|v| v as f32))
}

pub fn mix(mut h: u64, b: &[u8]) -> u64 {
    for &v in b {
        h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
    }
    h
}
pub const OFFSET: u64 = 0xcbf29ce484222325;
pub fn hash_views(v: &[View; 4], splits: [f32; 3]) -> u64 {
    let mut h = OFFSET;
    for view in v {
        for x in view.vp.to_cols_array() {
            h = mix(h, &x.to_bits().to_le_bytes());
        }
    }
    for x in splits {
        h = mix(h, &x.to_bits().to_le_bytes());
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversed_perspective_and_parallel_light() {
        for ortho in [None, Some(10.)] {
            let v = camera(
                DVec3::new(1., 2., 3.),
                DVec3::Y,
                DVec3::Z,
                0.025,
                90.,
                (256, 144),
                ortho,
            );
            let z = |d: f64| {
                let q = v.vp * (v.eye + v.forward * d).extend(1.);
                q.z / q.w
            };
            assert!((z(v.near) - 1.).abs() < 1e-10 && z(v.far).abs() < 1e-10 && z(1.) > z(2.));
        }
    }
}
