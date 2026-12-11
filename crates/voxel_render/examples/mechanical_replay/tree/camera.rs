use super::storage::Geometry;
use crate::{Result, View};
use bootstarp_render::scene::RigidPose;
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use voxel_render::scene::METERS_PER_VOXEL;

/// WGSL Frame；每个 (view, entity) 具有独立对齐的动态偏移。
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Frame {
    pub clip: [[f32; 4]; 4],
    pub forward: [f32; 4],
    pub right: [f32; 4],
    pub down: [f32; 4],
    pub anchor: [i32; 4],
    pub eye_frac: [f32; 4],
    pub screen: [u32; 4],
    pub bases: [u32; 4],
    pub rotation: [f32; 4],
}

pub(super) fn frame(
    view: &View,
    pose: RigidPose,
    entity: u32,
    geometry: &Geometry,
) -> Result<Frame> {
    if view.width == 0
        || view.height == 0
        || !view.eye.is_finite()
        || !view.vp.is_finite()
        || !view.near.is_finite()
        || !view.far.is_finite()
        || view.near >= view.far
        || !(view.forward.is_normalized() && view.right.is_normalized() && view.up.is_normalized())
        || (view.forward.cross(view.up) - view.right).length_squared() > 1e-12
    {
        return Err("tree: invalid view or right/up/forward basis".into());
    }
    let eye = pose.inverse_point(view.eye) / METERS_PER_VOXEL;
    let anchor = eye.floor();
    // 与冻结 kernel 一致：整数相减后才转 f32，保证相机相对 sector 坐标可精确表示。
    if !eye.is_finite()
        || anchor.min_element() < i32::MIN as f64
        || anchor.max_element() > i32::MAX as f64
        || geometry.sector_bounds.is_some_and(|(lo, hi)| {
            (lo - anchor).abs().max((hi - anchor).abs()).max_element() >= (1 << 23) as f64
        })
    {
        return Err("tree: model-local eye or sector outside the frozen integer-grid range".into());
    }

    // clip 的输入是相对 view.eye 的模型坐标差（单位 voxel），不是绝对世界坐标。
    let clip = view.vp
        * DMat4::from_translation(view.eye)
        * DMat4::from_quat(pose.rotation())
        * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL));
    let inv = pose.rotation().conjugate();
    let near_grid = view.near / METERS_PER_VOXEL;
    let (focal, step, ortho) = if let Some(height_m) = view.ortho_height {
        if !height_m.is_finite() || height_m <= 0. {
            return Err("tree: invalid orthographic extent".into());
        }
        (
            1.,
            height_m / (f64::from(view.height) * METERS_PER_VOXEL),
            1.,
        )
    } else {
        if !(view.near > 0. && view.fov_y > 0. && view.fov_y < std::f64::consts::PI) {
            return Err("tree: invalid perspective projection".into());
        }
        (
            0.5 * f64::from(view.height) / (0.5 * view.fov_y).tan(),
            1.,
            0.,
        )
    };
    if !(step as f32).is_normal() || !(focal as f32).is_normal() || !clip.as_mat4().is_finite() {
        return Err("tree: camera mapping outside f32 range".into());
    }
    Ok(Frame {
        clip: clip.as_mat4().to_cols_array_2d(),
        forward: (inv * view.forward)
            .as_vec3()
            .extend(focal as f32)
            .to_array(),
        right: (inv * view.right * step)
            .as_vec3()
            .extend((near_grid / focal) as f32)
            .to_array(),
        down: (inv * -view.up * step).as_vec3().extend(ortho).to_array(),
        anchor: anchor.as_ivec3().extend(0).to_array(),
        eye_frac: (eye - anchor).as_vec3().extend(near_grid as f32).to_array(),
        screen: [view.width, view.height, geometry.roots, entity + 1],
        // 分实体独立缓冲；有符号 root 目录和 nodes 同属一个 vec4u 缓冲。
        bases: [0, geometry.roots, 0, 0],
        rotation: pose.rotation().as_quat().to_array(),
    })
}
