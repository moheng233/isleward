use glam::{DVec3, IVec3};
use isleward_logic::{
    logic::{LogicWorld, Pose, StructureCommand},
    placement::{Action, Change},
};
use isleward_render::{
    AntiAliasing, Camera, Material, Publication, RenderScene, RenderView, Surface,
};
use render_view::test_support::headless::HeadlessContext;
use voxel::{Shape, Symbol, VoxelModel};

const SIDE: u32 = 128;
const GLASS: u8 = 7;
const RED: Symbol = Symbol::cube(31);
const GREEN: Symbol = Symbol::cube(32);
const BLUE: Symbol = Symbol::cube(36);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pixel {
    rgba: [u8; 4],
    depth: f32,
}

fn probe(aa: AntiAliasing) -> impl FnMut(DVec3, DVec3, &[(IVec3, Symbol)]) -> [Pixel; 2] {
    let gpu = HeadlessContext::create().unwrap();
    let mut scene = RenderScene::with_materials(
        &gpu.device,
        &gpu.queue,
        &[
            Material::solid(RED.material(), [1., 0., 0.]),
            Material::solid(GREEN.material(), [0., 1., 0.]),
            Material::solid(BLUE.material(), [0., 0., 1.]),
            Material {
                slot: GLASS,
                color: [0.18, 0.58, 0.74],
                surface: Surface::Glass,
            },
        ],
    )
    .unwrap();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut view = RenderView::new(&gpu.device, format, SIDE, SIDE, aa);
    let size = view.view.gbuffer().size();
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("window readback"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = output.create_view(&Default::default());
    let mut world = LogicWorld::default();
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let mut camera = Camera::new(DVec3::ZERO);
    camera.resize(SIDE, SIDE);

    move |eye, focus, edits| {
        camera.position = eye;
        camera.look_at(focus);
        let base = world.snapshot(id).unwrap().voxels;
        let voxels: Vec<_> = edits
            .iter()
            .filter_map(|&(cell, after)| {
                let before = base.symbol_at(cell);
                (before != after).then_some(Change {
                    cell,
                    before,
                    after,
                })
            })
            .collect();
        let changed = !voxels.is_empty();
        if changed {
            let edit = StructureCommand {
                target: id,
                action: Action::Place,
                voxels,
                install: vec![],
                remove: vec![],
            };
            let report = world.step_commands([edit.into()]).unwrap();
            report.accepted.into_iter().next().unwrap().unwrap();
            world
                .advance_before(world.next_tick() + Action::Place.duration())
                .unwrap();
        } else {
            world.step_commands([]).unwrap();
        }
        let state = world.snapshot(id).unwrap();
        if changed {
            assert!(state.voxels.follows(&base));
        } else {
            assert_eq!(state.voxels.version(), base.version());
        }
        assert_eq!(
            scene.prepare(state.tick, &[&state], &camera).unwrap(),
            Publication::Current
        );
        view.submit(
            &scene,
            &camera,
            &target,
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let [color, depth] = [&output, view.view.gbuffer().depth_view().texture()]
            .map(|texture| gpu.read_back_texture(texture, size, 4).unwrap());
        [SIDE / 2 - 4, SIDE / 2 + 4].map(|y| {
            let i = ((y * SIDE + SIDE / 2) * 4) as usize;
            Pixel {
                rgba: color[i..i + 4].try_into().unwrap(),
                depth: f32::from_ne_bytes(depth[i..i + 4].try_into().unwrap()),
            }
        })
    }
}

fn window(aa: AntiAliasing) -> impl FnMut(IVec3, [Symbol; 3]) -> [Pixel; 2] {
    let mut draw = probe(aa);
    let center = DVec3::splat(0.0625);
    // 两条射线均穿过后壁，只有下方的射线穿过斜坡和外角。
    move |direction, [front, pane, back]| {
        draw(
            center - direction.as_dvec3() * 0.5625,
            center,
            &[(-direction, front), (IVec3::ZERO, pane), (direction, back)],
        )
    }
}

#[test]
fn window_trim_follows_the_frame_across_a_chunk_boundary() {
    let mut draw = probe(AntiAliasing::Off);
    let center = DVec3::new(0.0625, 0., 0.0625);
    let eye = center - DVec3::Y;
    let pane = Symbol::cube(GLASS);
    let bare = draw(eye, center, &[(IVec3::ZERO, pane)]);
    let framed = draw(eye, center, &[(IVec3::NEG_Z, BLUE)]);
    assert_eq!(framed[0], bare[0]);
    assert_eq!(framed[1].depth, bare[1].depth);
    assert_ne!(framed[1].rgba, bare[1].rgba);
    assert_eq!(draw(eye, center, &[(IVec3::NEG_Z, pane)]), bare);
    assert_eq!(draw(eye, center, &[(IVec3::NEG_Z, Symbol::AIR)]), bare);
}

#[test]
fn reflection_fades_in_with_eye_distance_at_a_fixed_angle() {
    let mut draw = probe(AntiAliasing::Off);
    let pane: Vec<_> = (-8..8)
        .flat_map(|x| (-8..8).map(move |z| (IVec3::new(x, 0, z), Symbol::cube(GLASS))))
        .collect();
    let ray = DVec3::new(0.46, 0.888, 0.).normalize();
    let mut sample = |meters: f64| draw(-ray * meters, DVec3::ZERO, &pane)[0];
    let near = sample(2.);
    assert_eq!(sample(4.), near);
    let far = sample(12.);
    assert_eq!(sample(10.5), far);
    let mut red = near.rgba[0];
    for d in [6., 7.5, 9., 12.] {
        let pixel = sample(d);
        assert_eq!(pixel.depth, near.depth);
        assert!(pixel.rgba[0] > red, "{d} m: {pixel:?}, previous {red}");
        red = pixel.rgba[0];
    }
    assert_eq!(sample(2.), near);
}

#[test]
fn glass_preserves_touching_faces_and_occlusion_across_material_and_shape_edits() {
    let mut draw = window(AntiAliasing::Off);
    let air = Symbol::AIR;
    let glass = Symbol::cube(GLASS);
    // y = 0 的玻璃与后壁分别在同一区块和相邻区块中相接。
    for direction in [IVec3::Y, IVec3::NEG_Y] {
        let clear = draw(direction, [air, air, RED]);
        let red = draw(direction, [air, glass, RED]);
        let green = draw(direction, [air, glass, GREEN]);
        for ((bare, r), g) in clear.into_iter().zip(red).zip(green) {
            assert!(bare.depth > 0. && bare.rgba[0] > bare.rgba[1], "{bare:?}");
            assert_eq!(r.depth, bare.depth);
            assert_eq!(g.depth, bare.depth);
            assert!(r.rgba[2] > bare.rgba[2], "missing tint: {bare:?} -> {r:?}");
            assert!(
                r.rgba[0] > r.rgba[1] && g.rgba[1] > g.rgba[0],
                "{r:?} {g:?}"
            );
        }
        let opaque = draw(direction, [air, BLUE, GREEN]);
        assert!(opaque[0].depth > green[0].depth && opaque[0].rgba[2] > opaque[0].rgba[1]);
        assert_eq!(draw(direction, [air, glass, GREEN]), green);

        let foreground = draw(direction, [BLUE, air, RED]);
        assert!(foreground[0].depth > opaque[0].depth);
        assert_eq!(draw(direction, [BLUE, glass, RED]), foreground);

        for shape in [Shape::RampUpXPos, Shape::OuterCornerUpXPosYPos] {
            let pane = Symbol::from_geometry(shape.as_u8(), GLASS);
            let [above, below] = draw(direction, [air, pane, RED]);
            assert_eq!(above, clear[0], "{direction} {shape:?}");
            assert_eq!(below.depth, clear[1].depth);
            assert!(
                below.rgba[0] > below.rgba[1] && below.rgba[2] > clear[1].rgba[2],
                "{direction} {shape:?}: {below:?}"
            );
        }
    }
}

#[test]
fn contiguous_glass_has_no_internal_tint_and_survives_camera_reversal() {
    let mut draw = window(AntiAliasing::default());
    let air = Symbol::AIR;
    let glass = Symbol::cube(GLASS);
    let front = IVec3::Y;
    let bare = draw(front, [air, air, RED]);
    let back = draw(-front, [RED, air, air]);
    let thin = draw(front, [glass, air, RED]);
    for (r, g) in bare.into_iter().zip(thin) {
        assert!(r.depth > 0. && g.depth == r.depth, "{r:?} {g:?}");
        assert!(
            g.rgba[0] > g.rgba[1] && g.rgba[2] > r.rgba[2],
            "{r:?} {g:?}"
        );
    }

    // 固定迎光面和后壁，填满 y = -1 与 0 之间跨区块的厚窗。
    assert_eq!(draw(front, [glass, glass, RED]), thin);
    assert_eq!(draw(-front, [RED, glass, glass]), back);
    assert_eq!(draw(front, [glass, glass, RED]), thin);
    assert_eq!(draw(front, [glass, air, RED]), thin);
}
