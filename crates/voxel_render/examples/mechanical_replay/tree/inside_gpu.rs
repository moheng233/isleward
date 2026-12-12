//! 显式上机的反例，不是性能样本。冻结整盒和 tight 盒的眼都在内部：出口在
//! far 之后，斜坡表面却在 near..far 内；用代理面深度或未经修正的背面覆盖都会失败。
use crate::{
    Result, View,
    cli::Options,
    targets::{Lighting, Targets},
    timing,
};
use bootstarp_render::{GraphicsOptions, OffscreenDevice, scene::RigidPose};
use glam::{DMat4, DQuat, DVec3, DVec4, IVec3};
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::METERS_PER_VOXEL as M;

const N: u32 = 9;
const PITCH: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
const PLANE: u64 = PITCH as u64 * N as u64;

fn view(pose: RigidPose, height: Option<f64>) -> View {
    let eye = pose.transform_point(DVec3::new(0.5, 0.5, 0.9) * M);
    let forward = pose.transform_normal(-DVec3::Z);
    let right = pose.transform_normal(DVec3::X);
    let up = pose.transform_normal(DVec3::Y);
    let (near, far) = (0.1 * M, 0.6 * M);
    let fov_y: f64 = 0.8;
    let k = 1. / (0.5 * fov_y).tan();
    let p = if let Some(h) = height {
        DMat4::from_cols(
            DVec4::X * (2. / h),
            DVec4::Y * (2. / h),
            DVec4::Z / (far - near),
            DVec4::new(0., 0., far / (far - near), 1.),
        )
    } else {
        DMat4::from_cols(
            DVec4::X * k,
            DVec4::Y * k,
            DVec4::new(0., 0., near / (far - near), -1.),
            DVec4::Z * (near * far / (far - near)),
        )
    };
    View {
        eye,
        forward,
        right,
        up,
        vp: p * glam::dcamera::rh::view::look_at_mat4(eye, eye + forward, up),
        near,
        far,
        fov_y,
        ortho_height: height,
        width: N,
        height: N,
    }
}

// 独立解析 oracle。s=+1 是 z=1-x，s=-1 是 z=x。两者的中心光线在前进
// 0.4 voxel 后撞到坡；左右邻像素的深度导数变号。盒出口则需至少前进 0.9 voxel。
fn expected(v: &View, dx: f64, s: f64) -> f64 {
    let t = if let Some(h) = v.ortho_height {
        0.4 * M + s * dx * h / f64::from(N)
    } else {
        0.4 * M / (1. - s * 2. * dx * (0.5 * v.fov_y).tan() / f64::from(N))
    };
    assert!(v.near < t && t < v.far);
    if v.ortho_height.is_some() {
        (v.far - t) / (v.far - v.near)
    } else {
        v.near * (v.far - t) / (t * (v.far - v.near))
    }
}

fn put(m: &mut VoxelModel, slope: Shape, material: u8) -> Result<()> {
    let mut edit = m.begin_edit();
    edit.set(IVec3::ZERO, Symbol::new(slope as u8, material))
        .map_err(|e| format!("probe voxel: {e:?}"))?;
    edit.publish();
    Ok(())
}

#[test]
#[ignore = "需要显式的 Vulkan 上机回归；不运行在 CPU 单测或性能窗口内"]
fn near_inside_exit_beyond_far_two_generations_gpu() -> Result<()> {
    let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
    let pose = RigidPose::new(
        DVec3::new(8., -2., 4.),
        DQuat::from_rotation_z(0.37) * DQuat::from_rotation_y(-0.28),
    )
    .unwrap();
    let views = [None, Some(0.18 * M), Some(0.36 * M), Some(0.54 * M)].map(|h| view(pose, h));
    let mut o = Options::parse(std::iter::once("tree".to_owned()))?.unwrap();
    o.w = N;
    o.h = N;
    o.shadow = N;
    let light = Lighting::new(&g.device, None);
    let target = Targets::new(&g.device, &o, &light);
    for tight in [false, true] {
        let mut models = [VoxelModel::empty()];
        put(&mut models[0], Shape::RampUpXPos, 3)?;
        let mut tree = super::super::create(&g, &models, tight)?;
        let mut submissions = Vec::new();
        for generation in 0..2 {
            if generation == 1 {
                put(&mut models[0], Shape::RampUpXNeg, 7)?;
                let up = tree.update(&g, &models, &[0])?;
                // 四个 16B 节点、16B 目录、4B 斜坡、8B 路径；tight 另有 7 个 mask words。
                assert_eq!((up.units, up.bytes), (1, if tight { 120 } else { 92 }));
            }
            assert_eq!(tree.revisions(), &[models[0].version()]);
            tree.prepare(&g, &[pose], &views)?;
            let readback = g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inside tree: two-generation probe"),
                size: 6 * PLANE,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut e = g.device.create_command_encoder(&Default::default());
            for v in [1, 2, 3, 0] {
                assert_eq!(target.geometry(&mut e, tree.as_ref(), v), 1);
            }
            for (texture, plane) in [
                (&target.z.tex, 0),
                (&target.shadows.tex, 1),
                (&target.a.tex, 4),
                (&target.n.tex, 5),
            ] {
                let mut src = texture.as_image_copy();
                if texture.format() == wgpu::TextureFormat::Depth32Float {
                    src.aspect = wgpu::TextureAspect::DepthOnly;
                }
                e.copy_texture_to_buffer(
                    src,
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: plane * PLANE,
                            bytes_per_row: Some(PITCH),
                            rows_per_image: Some(N),
                        },
                    },
                    texture.size(),
                );
            }
            let sub = g
                .queue
                .submit([e.finish()])
                .ok_or("inside GPU test submission failed")?;
            submissions.push((readback, sub));
            // 故意不等 fence：先排队旧版绘制与读回，再原位更新为下一版，最多两帧在途。
        }
        for (generation, (buffer, sub)) in submissions.into_iter().enumerate() {
            let data = timing::read_buffer(&g, &buffer, sub)?;
            let at = |plane: usize, x: usize, bpp: usize| {
                plane * PLANE as usize + 4 * PITCH as usize + x * bpp
            };
            let s = if generation == 0 { 1. } else { -1. };
            for (idx, v) in views.iter().enumerate() {
                for x in 3..=5 {
                    let j = at(idx, x, 4);
                    let actual = f32::from_le_bytes(data[j..j + 4].try_into()?);
                    let z = expected(v, x as f64 - 4., s);
                    assert!(
                        (f64::from(actual) - z).abs() < 2e-5,
                        "tight={tight} gen={generation} view={idx} x={x} got {actual}, wanted slope depth {z}"
                    );
                }
            }
            assert_eq!(data[at(4, 4, 4) + 3], if generation == 0 { 3 } else { 7 });
            let normal = pose.transform_normal(DVec3::new(s, 0., 1.).normalize());
            let j = at(5, 4, 8);
            for (i, n) in normal.to_array().into_iter().enumerate() {
                let h = u16::from_le_bytes(data[j + 2 * i..j + 2 * i + 2].try_into()?);
                let exp = (h >> 10) & 31;
                let frac = f64::from(h & 1023);
                assert_ne!(exp, 31, "nonfinite half normal {h:#06x}");
                let magnitude = if exp == 0 {
                    frac * 2f64.powi(-24)
                } else {
                    (1. + frac / 1024.) * 2f64.powi(i32::from(exp) - 15)
                };
                let decoded = if h & 0x8000 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                assert!(
                    (decoded - n).abs() < 0.001,
                    "world normal {i}: {decoded} != {n}"
                );
            }
            assert_eq!(u16::from_le_bytes(data[j + 6..j + 8].try_into()?), 0x3c00); // entity+1 = 1.0h
        }
    }
    Ok(())
}
