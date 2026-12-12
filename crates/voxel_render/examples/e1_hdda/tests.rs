use super::*;
use crate::{
    cli::Options,
    targets::{Lighting, Targets},
};
use bootstarp_render::GraphicsOptions;
use glam::{DMat4, DQuat, DVec3, DVec4, IVec3};
use voxel::{Shape, Symbol};
use voxel_render::scene::METERS_PER_VOXEL as M;

#[test]
fn validate_wgsl_and_layout() {
    for probe in [false, true] {
        let s = shader::source(probe);
        let ir =
            naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&ir)
        .unwrap();
        for (name, size) in [
            ("Scene", size_of::<Scene>()),
            ("Frame", size_of::<camera::Frame>()),
        ] {
            let (_, t) = ir
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap();
            let naga::TypeInner::Struct { span, .. } = t.inner else {
                panic!()
            };
            assert_eq!(span as usize, size);
        }
    }
}
fn pose() -> RigidPose {
    RigidPose::new(DVec3::ZERO, DQuat::IDENTITY).unwrap()
}
const N: u32 = 9;
fn views(eye: DVec3, dir: DVec3, near: f64) -> [View; 4] {
    let f = dir.normalize();
    let up0 = if f.z.abs() > 0.9 { DVec3::Y } else { DVec3::Z };
    let right = f.cross(up0).normalize();
    let up = right.cross(f);
    let eye = eye * M;
    let near = near * M;
    let far = 128. * M;
    let fov_y = 0.8f64;
    let k = 1. / (fov_y * 0.5).tan();
    let view = glam::dcamera::rh::view::look_at_mat4(eye, eye + f, up);
    std::array::from_fn(|v| {
        let oh = (v != 0).then_some((v as f64 + 1.) * M);
        let proj = if let Some(h) = oh {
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
            forward: f,
            right,
            up,
            vp: proj * view,
            near,
            far,
            fov_y,
            ortho_height: oh,
            width: N,
            height: N,
        }
    })
}
#[test]
fn conservative_view_reject() {
    let bx = |a: IVec3, b: IVec3| cull::Bounds { lo: a, hi: b };
    let vs = views(DVec3::ZERO, DVec3::X, 0.5);
    let check = |b, v| cull::project(b, pose(), &vs[v]).visible;
    assert!(check(bx(IVec3::splat(-2), IVec3::splat(2)), 0));
    assert!(check(bx(IVec3::new(0, -1, -1), IVec3::new(1, 1, 1)), 0));
    assert!(!check(bx(IVec3::new(-5, -1, -1), IVec3::new(-2, 1, 1)), 0));
    assert!(check(bx(IVec3::new(2, 1, -1), IVec3::new(3, 2, 0)), 1));
    assert!(!check(bx(IVec3::new(2, 2, 0), IVec3::new(3, 3, 1)), 1));
    assert!(!check(bx(IVec3::new(130, 0, 0), IVec3::new(131, 1, 1)), 1));
}

#[test]
fn reject_non_full_uniform_before_upload() {
    let n = |symbol: u32| image::Node {
        lo: u32::MAX,
        hi: u32::MAX,
        base: symbol,
        kind: image::UNIFORM,
    };
    let good = n(u32::from(Symbol::new(Shape::Full as u8, 7).0));
    storage::admit_uniforms(&[good], 42).unwrap();
    for bad in [
        n(u32::from(Symbol::new(Shape::RampUpYPos as u8, 7).0)),
        n(0),
        n(0x10001),
    ] {
        let error = storage::admit_uniforms(&[good, bad], 42)
            .unwrap_err()
            .to_string();
        assert!(error.contains("rev=42 node=1 symbol="), "{error}");
    }
}
fn model(parts: impl IntoIterator<Item = (IVec3, Shape, u8)>) -> Result<VoxelModel> {
    let mut m = VoxelModel::empty();
    let mut edit = m.begin_edit();
    for (p, s, mat) in parts {
        edit.set(p, Symbol::new(s as u8, mat))
            .map_err(|e| format!("{e:?}"))?;
    }
    edit.publish();
    Ok(m)
}
type Expect = (IVec3, u32, u32, u8); // local owner, face_code, zero-based entity, material
struct Rig {
    g: OffscreenDevice,
    l: Lighting,
    t: Targets,
}
impl Rig {
    fn new() -> Result<Self> {
        let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
        let mut o = Options::parse(std::iter::once("tree".to_owned()))?.unwrap();
        o.w = N;
        o.h = N;
        o.shadow = N;
        let l = Lighting::new(&g.device, None);
        let t = Targets::new(&g.device, &o, &l);
        Ok(Self { g, l, t })
    }
    fn check(
        &self,
        h: &mut Hdda,
        vs: [View; 4],
        x: usize,
        want: Option<Expect>,
        center_pos: Option<DVec3>,
    ) -> Result<[u32; 4]> {
        h.prepare(&self.g, &vec![pose(); h.versions.len()], &vs)?;
        self.t.write(&self.g, &vs, [0.1, 0.2, 0.3]);
        let mut e = self.g.device.create_command_encoder(&Default::default());
        for v in [1, 2, 3, 0] {
            self.t.geometry(&mut e, h, v);
        }
        self.t.resolve(&mut e, &self.l);
        self.g
            .queue
            .submit([e.finish()])
            .ok_or("HDDA test draw submission failed")?;
        let mut work = [0; 4];
        for (v, view) in vs.iter().enumerate() {
            let pix = probe::read(&self.g, h, &self.t, v)?;
            work[v] = pix.word(0, x, 4, 3);
            let tag = pix.word(1, x, 4, 3);
            let d = f32::from_bits(pix.word(2, x, 4, 0));
            let actual = (tag != 0).then(|| {
                (
                    IVec3::new(
                        pix.word(1, x, 4, 0) as i32,
                        pix.word(1, x, 4, 1) as i32,
                        pix.word(1, x, 4, 2) as i32,
                    ),
                    (tag >> 16) & 15,
                    (tag >> 20) & 31,
                    ((tag & 65535) >> 5) as u8,
                )
            });
            assert_eq!(
                actual,
                want,
                "view={v} x={x} eye={:?} D32={d}",
                view.eye / M
            );
            assert_eq!(d > 0., want.is_some());
            if let Some(pos) = center_pos {
                let clip = view.vp * (pos * M).extend(1.);
                assert!(
                    (f64::from(d) - clip.z / clip.w).abs() <= 2e-5,
                    "view={v} D32={d}, fixed witness at {pos:?}"
                );
            }
        }
        Ok(work)
    }
}

// This tests only the finite-f32 arithmetic primitive, not any scene/ray/geometry
// oracle. Feed raw bits through a storage buffer so the WGSL compiler cannot fold
// the witnesses or assume a non-degenerate sign. No host geometry intersection.
#[test]
#[ignore = "explicit Vulkan arithmetic"]
fn product_sign_gpu() -> Result<()> {
    use wgpu::util::DeviceExt;
    let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
    const ONE: u32 = 0x3f800000;
    let pairs = [
        ([0x3f800001, 0x3f7ffffe, ONE, ONE], -1), // (1+2^-23)(1-2^-23) = 1-2^-46
        ([ONE, ONE, 0x3f800001, 0x3f7ffffe], 1),
        ([0xbf800001, 0x3f7ffffe, 0xbf800000, ONE], 1),
        ([0x3fc00000, 0x40f0d5be, 0x40f0d5be, 0x3fc00000], 0),
        ([0x3fc00000, 0x40000000, 0x40400000, ONE], 0),
        ([0x7f7fffff, 0x40000000, 0x7f7ffffe, 0x40000000], 1), // two rounded infinities
        ([1, 1, 1, 2], -1),                                    // both products underflow
        ([1, 0x7f000000, 0x33800000, ONE], 1), // 2^-149 * 2^127 > 2^-24, even with DAZ
        ([0x80000000, ONE, 0, 0xbf800000], 0),
        ([0x80000000, ONE, 0xbf800000, ONE], 1),
    ];
    let n = pairs.len();
    let input: Vec<[u32; 4]> = pairs.iter().map(|p| p.0).collect();
    let d = &g.device;
    let make = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: n as u64 * 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let params = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let src = format!(
        "{}\n{}",
        include_str!("predicates.wgsl"),
        r#"
    @group(0) @binding(0) var<storage,read> pairs:array<vec4u>;
    @group(0) @binding(1) var<storage,read_write> results:array<i32>;
    @compute @workgroup_size(1) fn cs(@builtin(global_invocation_id)i:vec3u){
        let v=bitcast<vec4f>(pairs[i.x]);results[i.x]=product_sign(v.x,v.y,v.z,v.w);
    }"#
    );
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("cs"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipeline);
        p.set_bind_group(0, &bind, &[]);
        p.dispatch_workgroups(n as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&output, 0, &read, 0, Some(n as u64 * 4));
    let sub = g
        .queue
        .submit([enc.finish()])
        .ok_or("HDDA test readback submission failed")?;
    let bytes = crate::timing::read_buffer(&g, &read, sub)?;
    for ((args, want), word) in pairs.iter().zip(bytes.chunks_exact(4)) {
        assert_eq!(
            i32::from_le_bytes(word.try_into().unwrap()),
            *want,
            "operands={args:08x?}"
        );
    }
    Ok(())
}
#[test]
#[ignore = "explicit Vulkan hardware; fixed analytic witnesses, not independent oracle"]
fn mandatory_gpu_witnesses() -> Result<()> {
    use Shape::*;
    let rig = Rig::new()?;
    let make = |m: &[VoxelModel]| Hdda::new(&rig.g, m, true, true);
    let o = IVec3::ZERO;
    // Start in or before a full 4³ Uniform. Its back face and the near plane are never surfaces.
    let mut box4 = vec![];
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                box4.push((IVec3::new(x, y, z), Full, 1));
            }
        }
    }
    box4.push((IVec3::new(5, 0, 0), Full, 7));
    let mut h = make(&[model(box4)?])?;
    for (x, n) in [(-1., 1.5), (1.5, 0.0625)] {
        let work = rig.check(
            &mut h,
            views(DVec3::new(x, 0.5, 0.5), DVec3::X, n),
            4,
            Some((IVec3::new(5, 0, 0), 0, 0, 7)),
            Some(DVec3::new(5., 0.5, 0.5)),
        )?;
        assert!(
            work.iter()
                .all(|&w| w != u32::MAX && w >> 16 == 1 && w & 65535 == 1),
            "one Uniform then one mixed Brick4 in each view: {work:?}"
        );
    }
    // Same previous non-Full symbol; two sample heights select uncovered/covered half-face.
    let mut h = make(&[model([
        (o, RampUpYPos, 3),
        (IVec3::X, Full, 4),
        (3 * IVec3::X, Full, 5),
    ])?])?;
    for (z, x, m) in [(0.75, 1, 4), (0.25, 3, 5)] {
        rig.check(
            &mut h,
            views(DVec3::new(0.5, 0.5, z), DVec3::X, 0.0625),
            4,
            Some((x * IVec3::X, 0, 0, m)),
            Some(DVec3::new(x as f64, 0.5, z)),
        )?;
    }
    let mut h = make(&[model([(o, InnerCornerUpXNegYNeg, 6)])?])?;
    rig.check(
        &mut h,
        views(DVec3::new(1., 0., 0.75), DVec3::new(-1., 1., 0.), 0.0625),
        4,
        Some((o, 9, 0, 6)),
        Some(DVec3::new(0.25, 0.75, 0.75)),
    )?;
    // Negative brick boundary; at x=y=-4 right/down tie ownership selects the -Y face.
    let owner = IVec3::new(-4, -4, 0);
    let mut h = make(&[model([(IVec3::new(-6, -6, 1), Full, 1), (owner, Full, 2)])?])?;
    rig.check(
        &mut h,
        views(DVec3::new(-5.5, -5.5, 0.5), DVec3::new(1., 1., 0.), 0.0625),
        4,
        Some((owner, 2, 0, 2)),
        Some(DVec3::new(-4., -4., 0.5)),
    )?;
    // Same ray family rotated 180° around Z. (4,4) is the *upper* edge, so
    // ownership must switch from -Y to +Y; asymmetric contraction cannot pass both.
    let owner = IVec3::new(3, 3, 0);
    let mut h = make(&[model([(IVec3::new(5, 5, 1), Full, 1), (owner, Full, 2)])?])?;
    rig.check(
        &mut h,
        views(DVec3::new(5.5, 5.5, 0.5), DVec3::new(-1., -1., 0.), 0.0625),
        4,
        Some((owner, 3, 0, 2)),
        Some(DVec3::new(4., 4., 0.5)),
    )?;
    // Neighbor pixels straddle a local direction sign plane; orthographic has exact zero XY.
    let a = IVec3::new(-5, -5, 0);
    let b = IVec3::new(-4, -5, 0);
    let mut h = make(&[model([(a, Full, 1), (b, Full, 2)])?])?;
    let vs = views(DVec3::new(-4., -4.5, 3.), -DVec3::Z, 0.0625);
    rig.check(&mut h, vs, 3, Some((a, 5, 0, 1)), None)?;
    rig.check(&mut h, vs, 5, Some((b, 5, 0, 2)), None)?;
    // Equal t, different entity/material. Then publish a new first entity, lifting the nearer surface.
    let mut models = [model([(o, Full, 9)])?, model([(o, Full, 10)])?];
    let mut h = make(&models)?;
    let vs = views(DVec3::new(0.5, 0.5, 4.), -DVec3::Z, 0.0625);
    rig.check(
        &mut h,
        vs,
        4,
        Some((o, 5, 0, 9)),
        Some(DVec3::new(0.5, 0.5, 1.)),
    )?;
    {
        let mut e = models[1].begin_edit();
        e.set(2 * IVec3::Z, Symbol::new(Full as u8, 11))
            .map_err(|e| format!("{e:?}"))?;
        e.publish();
    }
    assert_eq!(h.update(&rig.g, &models, &[1])?.units, 1);
    rig.check(
        &mut h,
        vs,
        4,
        Some((2 * IVec3::Z, 5, 1, 11)),
        Some(DVec3::new(0.5, 0.5, 3.)),
    )?;
    Ok(())
}
