use super::*;
use crate::gpu::test_support::headless::HeadlessContext;
use glam::{DVec2, Mat4, Vec4};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

// Keep all nine phases away from half-pixel rounding ties in the analytic reference.
const SIDE: u32 = 33;
const EYE: f64 = 1. / 3.;

fn plane_occlusion(x: u32, y: u32, normal: DVec2) -> f32 {
    let meters_per_pixel = 2. * EYE / f64::from(SIDE);
    let radius = 0.375 / meters_per_pixel;
    let phase = ((x + y) % 3) * 3 + x % 3;
    let jitter = f64::from((phase * 4) % 9) / 9.;
    let center = DVec2::new(f64::from(2 * x), f64::from(2 * y));
    let mut sum = 0.;
    for i in 0..8 {
        let angle = (f64::from(i) + f64::from(phase) / 9.) * std::f64::consts::FRAC_PI_4;
        let direction = DVec2::from_angle(angle);
        let sample = |distance: f64| {
            let delta = (direction * distance).round();
            let q = center + delta;
            if q.min_element() < 0. || q.max_element() >= f64::from(SIDE) {
                return 0.;
            }
            let ray = DVec2::new(delta.x, -delta.y).normalize();
            (ray.dot(normal) - 0.04).max(0.)
                * (1. - delta.length_squared() / radius.powi(2)).max(0.)
        };
        let r = (jitter + f64::from(i) * 0.618034).fract();
        let near = sample((radius * (0.03 + 0.22 * r)).max(1.));
        let far = sample((radius * (0.25 + 0.54 * r)).max(2.));
        sum += near.max(far);
    }
    (sum / 8.) as f32
}

#[test]
fn ssao_matches_all_phases_at_edges_and_rejects_empty_centers() {
    let gpu = HeadlessContext::create().unwrap();
    let d = &gpu.device;
    let target = GBuffer::with_sampled_depth(d, SIDE, SIDE);
    let inverse = Mat4::from_cols(Vec4::X, Vec4::Y, 4. * Vec4::W, -Vec4::Z);
    let camera = d.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&inverse.to_cols_array()),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let format = wgpu::TextureFormat::Rgba32Float;
    let pipeline = Resolve::fullscreen(d, format, "SSAO reference", include_str!("../ssao.wgsl"));
    let (half, bind) = attachments(d, &target, &camera, &pipeline);
    let pass = Resolve { pipeline, bind };
    let size = half.texture().size();
    assert_eq!(
        (size.width, size.height),
        (SIDE.div_ceil(2), SIDE.div_ceil(2))
    );
    let output = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let view = output.create_view(&Default::default());
    for (z, n) in [
        (0.75, DVec2::X),
        (0.75, DVec2::NEG_X),
        (0.75, DVec2::Y),
        (0.75, DVec2::NEG_Y),
        (0., DVec2::X),
        (0.75, DVec2::ZERO),
    ] {
        let mut enc = d.create_command_encoder(&Default::default());
        let normal = wgpu::Color {
            r: n.x,
            g: n.y,
            ..wgpu::Color::BLACK
        };
        let mut depth = target.depth_attachment();
        depth.depth_ops.as_mut().unwrap().load = wgpu::LoadOp::Clear(z);
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &target.color_attachments(normal),
            depth_stencil_attachment: Some(depth),
            ..Default::default()
        });
        pass.draw_with_timestamp_writes(&mut enc, &view, None);
        gpu.submit([enc.finish()]);
        let data = gpu.read_back_texture(&output, size, 16).unwrap();
        assert_eq!(data.len(), (size.width * size.height * 16) as usize);
        for (i, bytes) in data.as_chunks::<16>().0.iter().enumerate() {
            let (x, y) = (i as u32 % size.width, i as u32 / size.width);
            let actual = Vec4::from_array(bytemuck::pod_read_unaligned(bytes));
            if z == 0. || n == DVec2::ZERO {
                assert_eq!(actual, Vec4::ZERO);
                continue;
            }
            let guide = (n * EYE).as_vec2();
            let expected = Vec4::new(plane_occlusion(x, y, n), guide.x, guide.y, 0.);
            assert!(
                actual.abs_diff_eq(expected, 1e-5),
                "({x}, {y}) normal={n}: {actual} != {expected}"
            );
        }
    }
}
