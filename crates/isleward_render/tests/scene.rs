use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Command, EditCommand, LogicWorld, Pose, SpatialId, SpatialSnapshot, StructureCommand,
        TransactionId,
    },
    part::{CellBox, PartConfig, PartDefinition, PartDefinitions, PartType, Placement, TreeConfig},
    placement::{Action, Animation, Change},
};
use isleward_render::{
    AntiAliasing, Camera, Material, MeshLod, OverlayFrame, PartIntent, PartPreview, PreviewModel,
    Publication, RenderScene, RenderView, SceneView, Vertex,
    hud::{Hud, Item, Kind},
    preview::{Ghost, PlacementGrid, VoxelPreview},
};
use render_view::{GBuffer, GeometryPass, test_support::headless::HeadlessContext};
use std::sync::LazyLock;
use voxel::{Face, Orientation, Shape, Symbol, VoxelModel};

const RED: [u8; 4] = [255, 0, 0, 0];
const GREEN: [u8; 4] = [0, 255, 0, 31];
const SIDE: u32 = 64;
const OAK_CONFIG: TreeConfig = TreeConfig {
    seed: 73,
    height_mm: 5400,
    crown_width_mm: 4800,
    trunk_diameter_mm: 460,
    yaw_deg: 12,
    foliage: [255, 0, 0],
    bark: [255, 0, 0],
};
const CANOPY_CONFIG: TreeConfig = TreeConfig {
    yaw_deg: 197,
    foliage: [0, 255, 0],
    ..OAK_CONFIG
};

static DEFS: LazyLock<PartDefinitions> = LazyLock::new(|| {
    PartDefinitions::fixture([
        ("test:panel", panel_definition()),
        ("test:oak", PartDefinition::tree(OAK_CONFIG).unwrap()),
        ("test:canopy", PartDefinition::tree(CANOPY_CONFIG).unwrap()),
        (
            "test:preview_oak",
            PartDefinition::tree(OAK_CONFIG).unwrap(),
        ),
    ])
    .unwrap()
});

struct Fixture {
    gpu: HeadlessContext,
    world: LogicWorld,
    scene: RenderScene,
    id: SpatialId,
    kind: PartType,
    camera: Camera,
    target: GBuffer,
}

fn panel_definition() -> PartDefinition {
    PartDefinition::new(IVec3::ONE, IVec3::ZERO, vec![], vec![], None).unwrap()
}

fn mesh() -> [Vertex; 4] {
    [
        [0., 0., 0.],
        [0.125, 0., 0.],
        [0.125, 0., 0.125],
        [0., 0., 0.125],
    ]
    .map(|position| Vertex {
        position,
        normal: [0., -1., 0.],
        color: [1., 0., 0.],
    })
}

impl Fixture {
    fn new() -> Self {
        Self::with_kind(&DEFS, "test:panel")
    }

    fn with_kind(definitions: &'static PartDefinitions, name: &str) -> Self {
        let kind = definitions.get(name).unwrap();
        let gpu = HeadlessContext::create().unwrap();
        let mut world = LogicWorld::with_definitions(definitions);
        let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
        let scene = RenderScene::with_materials(
            &gpu.device,
            &gpu.queue,
            &[Material::solid(31, [0., 1., 0.])],
        )
        .unwrap();
        let mut camera = Camera::new(DVec3::ZERO);
        camera.resize(SIDE, SIDE);
        camera.position = DVec3::new(0.0625, -0.5, 0.0625);
        camera.look_at(DVec3::splat(0.0625));
        let target = GBuffer::new(&gpu.device, SIDE, SIDE);
        Self {
            gpu,
            world,
            scene,
            id,
            kind,
            camera,
            target,
        }
    }

    fn bind(&mut self) {
        self.scene
            .register_mesh(&self.kind, &mesh(), &[0, 1, 2, 2, 3, 0])
            .unwrap();
    }

    fn install(&self, positions: &[IVec3]) -> StructureCommand {
        StructureCommand {
            target: self.id,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: positions
                .iter()
                .map(|&target| Placement::new(self.kind, target, Orientation::default()))
                .collect(),
        }
    }

    fn submit(&mut self, command: StructureCommand) -> TransactionId {
        self.world
            .step_commands([command.into()])
            .unwrap()
            .accepted
            .remove(0)
            .unwrap()
            .transaction
            .unwrap()
    }

    fn settle(&mut self) -> SpatialSnapshot {
        self.world
            .advance_before(self.world.next_tick() + Action::Place.duration())
            .unwrap();
        self.world.snapshot(self.id).unwrap()
    }

    fn prepare(&mut self, state: &SpatialSnapshot) -> Result<Publication, String> {
        self.scene.prepare(state.tick, &[state], &self.camera)
    }

    fn current(&mut self, state: &SpatialSnapshot) {
        assert_eq!(self.prepare(state).unwrap(), Publication::Current);
        assert_eq!(
            self.scene.published_structure(self.id),
            Some(state.structure_revision)
        );
        assert_eq!(
            self.scene.published_revision(self.id),
            Some(state.voxels.version())
        );
    }

    fn read(&self) -> [Vec<u8>; 3] {
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.scene.draw_geometry(&mut encoder, &self.target, None);
        self.gpu.submit([encoder.finish()]);
        let [a, b] = self.target.color_textures();
        [(a, 4), (b, 8), (self.target.depth_view().texture(), 4)].map(|(texture, bytes)| {
            self.gpu
                .read_back_texture(texture, self.target.size(), bytes)
                .unwrap()
        })
    }

    fn output(&self) -> wgpu::Texture {
        self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: self.target.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn read_view(&self) -> impl FnMut(&Self, OverlayFrame<'_>) -> [Vec<u8>; 2] + use<> {
        let output = self.output();
        let target = output.create_view(&Default::default());
        let mut view = RenderView::new(
            &self.gpu.device,
            output.format(),
            SIDE,
            SIDE,
            AntiAliasing::Off,
        );
        move |f, overlays| {
            view.submit(&f.scene, &f.camera, &target, Default::default(), overlays)
                .unwrap();
            [&output, view.view.gbuffer().depth_view().texture()]
                .map(|tex| f.gpu.read_back_texture(tex, f.target.size(), 4).unwrap())
        }
    }
}

fn center<const N: usize>(data: &[u8]) -> [u8; N] {
    pixel(data, SIDE / 2, SIDE / 2)
}

fn pixel<const N: usize>(data: &[u8], x: u32, y: u32) -> [u8; N] {
    let offset = (y * SIDE + x) as usize * N;
    data[offset..offset + N].try_into().unwrap()
}

fn block(cell: IVec3) -> Change {
    Change {
        cell,
        before: Symbol::AIR,
        after: Symbol::cube(31),
    }
}

#[test]
fn invalid_levels_or_insufficient_budget_do_not_publish_a_partial_asset() {
    let mut f = Fixture::new();
    let v = mesh();
    let indices = &[0, 1, 2, 2, 3, 0];
    let level = |below_pixels| MeshLod {
        below_pixels,
        vertices: &v,
        indices,
    };
    for bad in [0., -1., f64::NAN, 20., 21., f64::INFINITY] {
        let err = f
            .scene
            .register_mesh_lods(&f.kind, &v, indices, &[level(20.), level(bad)])
            .unwrap_err();
        assert!(err.contains("invalid LOD thresholds"), "{err}");
    }
    let invalid = MeshLod {
        indices: &[0, 1, 4],
        ..level(10.)
    };
    assert!(
        f.scene
            .register_mesh_lods(&f.kind, &v, indices, &[invalid])
            .is_err()
    );
    f.scene.set_budgets(1 << 20, 2 * 168 - 1);
    let err = f
        .scene
        .register_mesh_lods(&f.kind, &v, indices, &[level(20.)])
        .unwrap_err();
    assert!(err.contains("mesh budget"));
    let p = f.scene.part_stats();
    assert_eq!((p.meshes, p.mesh_levels, p.resident_bytes()), (0, 0, 0));
    f.scene.set_budgets(1 << 20, 2 * 168);
    f.scene
        .register_mesh_lods(&f.kind, &v, indices, &[level(20.)])
        .unwrap();
    let p = f.scene.part_stats();
    assert_eq!((p.meshes, p.mesh_levels, p.mesh_bytes), (1, 2, 336));
}

#[test]
fn local_gpu_ids_cannot_cross_worlds_even_after_an_empty_frame() {
    let mut f = Fixture::new();
    let mut foreign = LogicWorld::with_definitions(&DEFS);
    let id = foreign.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    assert_eq!(id.get(), f.id.get());
    assert_ne!(id.world(), f.id.world());
    let local = f.world.snapshot(f.id).unwrap();
    let other = foreign.snapshot(id).unwrap();
    assert_eq!(
        f.scene
            .prepare(0, &[&other, &local], &f.camera)
            .unwrap_err(),
        "foreign simulation world"
    );
    f.current(&local);
    assert_eq!(f.scene.published_revision(id), None);
    assert_eq!(f.scene.published_structure(id), None);
    assert!(!f.scene.awaiting_commit(id));
    let clear = f.read();
    f.bind();
    let mut cmd = f.install(&[IVec3::X * 2]);
    cmd.voxels.push(block(IVec3::ZERO));
    f.submit(cmd);
    let state = f.settle();
    for _ in 0..16 {
        let publication = f.prepare(&state).unwrap();
        if publication == Publication::Current {
            break;
        }
        assert_eq!(publication, Publication::WaitingForVoxels(f.id));
        assert_eq!(
            f.scene.published_structure(f.id),
            Some(local.structure_revision)
        );
        assert_eq!(f.scene.part_stats().instances, 0);
        assert!(f.read() == clear);
    }
    assert_eq!(
        f.scene.published_structure(f.id),
        Some(state.structure_revision)
    );
    let drawn = f.read();
    assert_eq!(center::<4>(&drawn[0]), GREEN);
    assert!(drawn[0].as_chunks::<4>().0.contains(&RED));
    foreign.advance_before(state.tick + 2).unwrap();
    let other = foreign.snapshot(id).unwrap();
    assert_eq!(f.prepare(&other).unwrap_err(), "foreign simulation world");
    f.current(&state);
    assert!(drawn == f.read());
    f.scene.prepare(state.tick, &[], &f.camera).unwrap();
    assert_eq!(f.prepare(&other).unwrap_err(), "foreign simulation world");
}

#[test]
fn foreign_definitions_cannot_use_a_registered_mesh_by_name_or_slot() {
    static LOCAL: LazyLock<PartDefinitions> =
        LazyLock::new(|| PartDefinitions::fixture([("test:panel", panel_definition())]).unwrap());
    static FOREIGN: LazyLock<PartDefinitions> = LazyLock::new(|| {
        PartDefinitions::fixture([
            ("test:other", panel_definition()),
            ("test:panel", panel_definition()),
        ])
        .unwrap()
    });
    let mut f = Fixture::with_kind(&FOREIGN, "test:panel");
    let local = LOCAL.get("test:panel").unwrap();
    let other = FOREIGN.get("test:other").unwrap();
    assert_ne!(local.index(), f.kind.index());
    assert_eq!(local.index(), other.index());

    let v = mesh();
    let indices = &[0, 1, 2, 2, 3, 0];
    f.scene.register_mesh(&local, &v, indices).unwrap();
    assert_eq!(
        f.scene.register_mesh(&f.kind, &v, indices).unwrap_err(),
        "mesh already registered: test:panel"
    );
    assert_eq!(
        f.scene.register_mesh(&other, &v, indices).unwrap_err(),
        "foreign part definition: test:other"
    );
    assert_eq!(f.scene.part_stats().meshes, 1);

    let empty = f.world.snapshot(f.id).unwrap();
    f.current(&empty);
    let mut read = f.read_view();
    let clear = read(&f, OverlayFrame::default());
    for kind in [local, f.kind, other] {
        let placement = Placement::new(kind, IVec3::ZERO, Orientation::default())
            .resolve()
            .unwrap();
        let mut preview = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Place);
        preview.model = Some(PreviewModel {
            parent: f.id,
            placement: &placement,
        });
        let drawn = read(
            &f,
            OverlayFrame {
                part: Some(preview),
                ..Default::default()
            },
        );
        assert_eq!(drawn == clear, !kind.same_definition(&local));
    }

    f.submit(f.install(&[IVec3::ZERO]));
    let settled = f.settle();
    assert_eq!(
        f.prepare(&settled).unwrap_err(),
        "foreign part definition: test:panel"
    );
    assert_eq!(f.scene.published_structure(f.id), Some(0));
}

#[test]
fn rigid_lod_reads_back_hysteresis_and_resolution_without_touching_instances() {
    let mut f = Fixture::new();
    let mut blue = mesh();
    for vertex in &mut blue {
        vertex.color = [0., 0., 1.];
    }
    let indices = &[0, 1, 2, 2, 3, 0];
    let coarse = MeshLod {
        below_pixels: 16.,
        vertices: &blue,
        indices,
    };
    f.scene
        .register_mesh_lods(&f.kind, &mesh(), indices, &[coarse])
        .unwrap();
    f.submit(f.install(&[IVec3::ZERO]));
    let mut state = f.settle();
    let blue = [0, 0, 255, 0];
    let check = |f: &mut Fixture, s: &SpatialSnapshot, distance: f64, color, side: u32| {
        let pose = s.pose;
        let target = pose.translation + pose.rotation * DVec3::new(0.0625, 0., 0.0625);
        f.camera.position = target - pose.rotation * DVec3::Y * distance;
        f.camera.look_at(target);
        if side != f.camera.height {
            f.camera.resize(side, side);
            f.target = GBuffer::new(&f.gpu.device, side, side);
        }
        f.current(s);
        let p = f.scene.part_stats();
        assert_eq!(
            (p.instances, p.triangles, p.uploaded_bytes, p.page_uploads),
            (1, 2, 16, 1)
        );
        assert_eq!(p.lod_pages[usize::from(color == blue)], 1);
        let offset = (side * (side + 1) * 2) as usize;
        assert_eq!(&f.read()[0][offset..offset + 4], &color);
    };
    check(&mut f, &state, 0.4, RED, SIDE);
    check(&mut f, &state, 0.53, RED, SIDE);
    check(&mut f, &state, 0.65, blue, SIDE);
    check(&mut f, &state, 0.53, blue, SIDE);
    state.pose = Pose {
        translation: DVec3::splat(1e9),
        rotation: DQuat::from_rotation_z(0.7),
    };
    check(&mut f, &state, 0.5, blue, SIDE);
    check(&mut f, &state, 0.5, RED, SIDE * 2);
    check(&mut f, &state, 0.53, RED, SIDE);
    check(&mut f, &state, 0.65, blue, SIDE);
    f.scene.set_part_lod(false);
    check(&mut f, &state, 0.65, RED, SIDE);
}

#[test]
fn a_speculative_page_cannot_block_another_parents_confirmed_install() {
    let mut f = Fixture::new();
    f.bind();
    f.scene.set_budgets(1 << 20, 168 + 16);
    let b = f.world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let mut install = f.install(&[IVec3::ZERO]);
    install.target = b;
    f.submit(install);
    f.submit(f.install(&[IVec3::X * 2]));
    let prepare = |f: &mut Fixture| {
        let a = f.world.snapshot(f.id).unwrap();
        let other = f.world.snapshot(b).unwrap();
        assert_eq!(
            f.scene.prepare(a.tick, &[&a, &other], &f.camera).unwrap(),
            Publication::Current
        );
    };
    prepare(&mut f);
    prepare(&mut f);
    assert_eq!(f.scene.part_stats().candidate_bytes, 16);
    f.world
        .advance_before(Action::Place.duration() + 1)
        .unwrap();
    prepare(&mut f);
    assert_eq!(f.scene.published_structure(b), Some(1));
    assert_eq!(f.scene.published_structure(f.id), Some(0));
    assert_eq!(f.scene.part_stats().resident_bytes(), 184);
    assert_eq!(f.scene.part_stats().peak_bytes, 184);
    assert_eq!(center::<4>(&f.read()[0]), RED);
}

#[test]
fn skipping_snapshots_and_removing_first_parent_preserves_other_references() {
    let mut f = Fixture::new();
    f.bind();
    let b = f
        .world
        .spawn(
            VoxelModel::empty(),
            Pose {
                translation: DVec3::X * -0.25,
                rotation: DQuat::IDENTITY,
            },
        )
        .unwrap();
    let mut second = f.install(&[IVec3::X * 2]);
    second.target = b;
    f.submit(f.install(&[IVec3::X * 2]));
    f.submit(second.clone());
    let a = f.settle();
    let other = f.world.snapshot(b).unwrap();
    assert_eq!(
        f.scene.prepare(a.tick, &[&a, &other], &f.camera).unwrap(),
        Publication::Current
    );
    let stats = f.scene.part_stats();
    assert_eq!(
        (
            stats.meshes,
            stats.mesh_bytes,
            stats.instances,
            stats.active_bytes
        ),
        (1, 168, 2, 32)
    );
    assert_eq!(center::<4>(&f.read()[0]), RED);
    assert!(f.world.despawn(f.id));
    for x in [4, -1] {
        second.install[0].target = IVec3::X * x;
        f.submit(second.clone());
        f.world
            .advance_before(f.world.next_tick() + Action::Place.duration())
            .unwrap();
    }
    let changed = f.world.snapshot(b).unwrap();
    assert_eq!(f.prepare(&changed).unwrap(), Publication::Current);
    assert_eq!(f.scene.published_structure(f.id), None);
    assert_eq!(f.scene.published_structure(b), Some(3));
    let after = f.scene.part_stats();
    assert_eq!(
        (
            after.meshes,
            after.instances,
            after.active_bytes,
            after.retired_bytes
        ),
        (1, 3, 48, 32)
    );
    assert_eq!(center::<4>(&f.read()[0]), RED);
    assert_eq!(
        f.scene.prepare(changed.tick, &[], &f.camera).unwrap(),
        Publication::Current
    );
    assert_eq!(f.scene.part_stats().instances, 0);
    assert_eq!(f.scene.part_stats().retired_bytes, 80);
    assert_eq!(center::<4>(&f.read()[0]), [0, 0, 0, 255]);
}

#[test]
fn tree_variants_share_one_page_without_sharing_transforms_or_color() {
    let full = tree_variants(isleward_render::PieceEncoding::Full, 1616);
    let compact = tree_variants(isleward_render::PieceEncoding::Compact, 816);
    assert_eq!(full.len(), compact.len());
    let coverage = |data: &[u8]| {
        let (pixels, remainder) = data.as_chunks::<4>();
        assert!(remainder.is_empty());
        pixels
            .iter()
            .map(|p| (p[0] > 0, p[1] > 0))
            .collect::<Vec<_>>()
    };
    let changed = coverage(&full)
        .iter()
        .zip(coverage(&compact))
        .filter(|(a, b)| **a != *b)
        .count();
    assert!(
        changed <= 2,
        "{changed} pixels changed silhouette or tree identity"
    );
}

fn tree_variants(encoding: isleward_render::PieceEncoding, per_tree: u64) -> Vec<u8> {
    let mut f = Fixture::with_kind(&DEFS, "test:oak");
    let b = TreeConfig {
        seed: 198,
        height_mm: 4300,
        yaw_deg: 130,
        foliage: [0, 255, 0],
        bark: [0, 255, 0],
        ..OAK_CONFIG
    };
    assert!(f.scene.register_mesh(&f.kind, &mesh(), &[0, 1, 2]).is_err());
    f.scene
        .register_tree_with_encoding(&f.kind, encoding)
        .unwrap();
    let focus = DVec3::new(7., 4., 2.6);
    f.camera.position = focus - DVec3::Y * 10.;
    f.camera.look_at(focus);
    let empty = f.world.snapshot(f.id).unwrap();
    f.current(&empty);
    let clear = f.read();
    let roots = [IVec3::new(32, 32, 0), IVec3::new(80, 32, 0)];
    let mut command = f.install(&roots);
    command.install[1].config = PartConfig::Tree(b);
    f.submit(command);
    let mut installed = f.settle();
    let mesh_bytes = f.scene.part_stats().mesh_bytes;
    f.scene.set_budgets(1 << 20, mesh_bytes + 2 * per_tree - 1);
    assert!(
        f.prepare(&installed)
            .unwrap_err()
            .contains("instance budget")
    );
    assert_eq!(f.scene.published_structure(f.id), Some(0));
    assert_eq!(f.scene.part_stats().resident_bytes(), mesh_bytes);
    assert!(f.read() == clear);
    f.scene.set_budgets(1 << 20, mesh_bytes + 2 * per_tree);
    f.current(&installed);
    let stats = f.scene.part_stats();
    assert_eq!(
        (
            stats.meshes,
            stats.instances,
            stats.pages,
            stats.page_uploads
        ),
        (1, 2, 1, 1)
    );
    assert_eq!(
        (stats.active_bytes, stats.uploaded_bytes),
        (2 * per_tree, 2 * per_tree)
    );
    let first = f.read();
    let pixels = |data: &[u8], channel: usize| {
        let (rgba, remaining) = data.as_chunks::<4>();
        assert!(remaining.is_empty());
        assert_eq!(rgba.len(), (SIDE * SIDE) as usize);
        rgba.iter()
            .enumerate()
            .filter(|(_, p)| p[channel] > 0 && p[1 - channel] == 0)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    let red = pixels(&first[0], 0);
    let green = pixels(&first[0], 1);
    assert!(red.len() > 20 && green.len() > 20);
    assert!(red.iter().all(|i| i % (SIDE as usize) < SIDE as usize / 2));
    assert!(
        green
            .iter()
            .all(|i| i % (SIDE as usize) >= SIDE as usize / 2)
    );
    assert!(red[0] / (SIDE as usize) < green[0] / SIDE as usize);
    for i in red.iter().chain(&green) {
        assert_ne!(&first[2][i * 4..i * 4 + 4], &[0; 4]);
    }
    let offset = DVec3::splat(1e6);
    installed.pose.translation = offset;
    f.camera.position += offset;
    f.camera.look_at(focus + offset);
    f.current(&installed);
    assert!(f.read()[0] == first[0]);
    assert_eq!(f.scene.part_stats().page_uploads, 1);
    f.scene.set_budgets(1 << 20, mesh_bytes + 3 * per_tree);
    let mut remove = f.install(&[]);
    remove
        .remove
        .push(installed.parts.occupant(roots[0]).unwrap());
    f.submit(remove);
    let mut next = f.settle();
    next.pose = installed.pose;
    f.current(&next);
    let remaining = f.read();
    assert!(pixels(&remaining[0], 0).is_empty());
    assert_eq!(pixels(&remaining[0], 1), green);
    let after = f.scene.part_stats();
    assert_eq!(
        (after.mesh_bytes, after.active_bytes, after.retired_bytes),
        (mesh_bytes, per_tree, 2 * per_tree)
    );
    let mut last = f.install(&[]);
    last.remove.push(next.parts.occupant(roots[1]).unwrap());
    f.submit(last);
    let mut absent = f.settle();
    absent.pose = installed.pose;
    f.current(&absent);
    assert_eq!(f.scene.part_stats().pages, 0);
    assert_eq!(f.scene.part_stats().visible_pages, 0);
    assert!(f.read() == clear);
    let mut plant = f.install(&roots[1..]);
    plant.install[0].config = PartConfig::Tree(b);
    f.submit(plant);
    let mut replaced = f.settle();
    replaced.pose = installed.pose;
    f.current(&replaced);
    assert!(f.read() == remaining);
    assert_eq!(f.scene.stats().compiled_chunks, 0);
    let [color, ..] = first;
    color
}

#[test]
fn canopy_crossing_the_page_is_not_culled_with_its_root() {
    let mut f = Fixture::with_kind(&DEFS, "test:canopy");
    f.scene.register_tree(&f.kind).unwrap();
    let root = IVec3::new(-96, -64, 120);
    f.submit(f.install(&[root, root + IVec3::X * 512]));
    let mut state = f.settle();
    state.pose.rotation = DQuat::from_rotation_z(1.23);
    state.pose.translation = DVec3::splat(1e9);
    let transform =
        |p: DVec3| state.pose.translation + state.pose.rotation * (root.as_dvec3() / 8. + p);
    for (offset, direction) in [(0., 1.), (2.5, 1.), (4., 1.), (0., -1.)] {
        let local_eye = DVec3::new(offset, -3.5, 4.6);
        f.camera.position = transform(local_eye);
        f.camera
            .look_at(transform(local_eye + DVec3::Y * direction));
        f.scene.set_part_culling(false);
        f.current(&state);
        let reference = f.read();
        assert_eq!(f.scene.part_stats().visible_pages, 2);
        f.scene.set_part_culling(true);
        f.current(&state);
        assert!(
            reference == f.read(),
            "camera {offset}, direction {direction}"
        );
        let stats = f.scene.part_stats();
        assert_eq!(stats.pages, 2);
        assert_eq!(stats.page_uploads, 2);
        assert!(stats.visible_pages < stats.pages);
        if direction < 0. {
            assert_eq!(stats.visible_instances, 0);
        } else if offset == 0. {
            let (pixels, tail) = reference[0].as_chunks::<4>();
            assert!(tail.is_empty() && pixels.iter().any(|p| p[1] > 0));
            assert_eq!(stats.visible_instances, 1);
        }
    }
}

#[test]
fn pages_follow_the_parent_without_uploads_and_keep_the_shared_mesh() {
    let mut f = Fixture::new();
    f.bind();
    let initial = f.world.snapshot(f.id).unwrap();
    f.current(&initial);
    let empty = f.read();
    f.submit(f.install(&[IVec3::ZERO, IVec3::X * 2, IVec3::X * -129]));
    let preview = f.world.snapshot(f.id).unwrap();
    f.current(&preview);
    assert_eq!(f.scene.part_stats().candidate_bytes, 48);
    assert_eq!(f.scene.part_stats().instances, 0);
    assert!(f.read() == empty);
    let mut installed = f.settle();
    f.current(&installed);
    let stats = f.scene.part_stats();
    assert_eq!(
        (
            stats.meshes,
            stats.pages,
            stats.instances,
            stats.page_uploads
        ),
        (1, 2, 3, 2)
    );
    assert_eq!(
        (stats.mesh_bytes, stats.active_bytes, stats.candidate_bytes),
        (168, 48, 0)
    );
    assert_eq!(
        f.scene.part_bounds(f.id),
        Some((DVec3::new(-16.125, 0., 0.), DVec3::new(0.375, 0., 0.125)))
    );
    let first = f.read();
    assert_eq!(center::<4>(&first[0]), RED);
    assert_eq!(center::<8>(&first[1]), [0, 0, 0, 188, 0, 0, 0, 0]);
    let offset = DVec3::splat(1e9);
    let rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    installed.pose = Pose {
        translation: offset,
        rotation,
    };
    f.camera.position = offset + rotation * f.camera.position;
    f.camera.look_at(offset + rotation * DVec3::splat(0.0625));
    f.current(&installed);
    let moved = f.read();
    assert_eq!(first[0], moved[0]);
    assert_eq!(center::<8>(&moved[1])[..2], [0, 60]);
    assert_eq!(f.scene.part_stats().page_uploads, 2);
    let mut remove = f.install(&[]);
    remove.remove.push(
        installed
            .parts
            .iter()
            .find(|p| p.attachment().origin() == IVec3::ZERO)
            .unwrap()
            .key(),
    );
    f.submit(remove);
    let next = f.settle();
    f.current(&next);
    let after = f.scene.part_stats();
    assert_eq!(
        (
            after.mesh_bytes,
            after.page_uploads,
            after.uploaded_bytes,
            after.retired_bytes
        ),
        (168, 3, 64, 32)
    );
    f.read();
    f.current(&next);
    assert_eq!(f.scene.part_stats().retired_bytes, 32);
    f.current(&next);
    assert_eq!(f.scene.part_stats().retired_bytes, 0);
    assert_eq!(
        (f.scene.stats().compiled_chunks, f.scene.stats().input_bytes),
        (0, 0)
    );
}

#[test]
fn both_pipelines_write_one_reverse_z_buffer_before_lighting() {
    let mut f = Fixture::new();
    f.bind();
    let mut command = f.install(&[IVec3::Y]);
    command.voxels.push(block(IVec3::ZERO));
    f.submit(command);
    let behind = f.settle();
    f.current(&behind);
    let old = f.read();
    assert_eq!(center::<4>(&old[0]), GREEN);
    let cost = f.scene.stats();
    f.submit(f.install(&[-IVec3::Y]));
    let front = f.settle();
    f.current(&front);
    let new = f.read();
    assert_eq!(center::<4>(&new[0]), RED);
    assert!(f32::from_ne_bytes(center(&new[2])) > f32::from_ne_bytes(center(&old[2])));
    assert_eq!(cost.compiled_chunks, f.scene.stats().compiled_chunks);
    assert_eq!(cost.input_bytes, f.scene.stats().input_bytes);
    let view = SceneView::new(
        &f.gpu.device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        SIDE,
        SIDE,
    );
    let output = f.output();
    let mut encoder = f.gpu.device.create_command_encoder(&Default::default());
    view.encode(
        &f.scene,
        f.camera.view_projection().unwrap(),
        &f.gpu.queue,
        &mut encoder,
        &output.create_view(&Default::default()),
        &mut Default::default(),
        Default::default(),
    );
    f.gpu.submit([encoder.finish()]);
    let color = f
        .gpu
        .read_back_texture(&output, f.target.size(), 4)
        .unwrap();
    let [r, g, b, a] = center::<4>(&color);
    assert!(r > 100 && g == 0 && b == 0 && a == 255);
}

#[test]
fn debug_draw_respects_occlusion_pixel_size_and_read_only_depth() {
    use isleward_render::debug::{DebugDraw, Depth, Marker};
    let mut f = Fixture::new();
    f.bind();
    f.submit(f.install(&[IVec3::ZERO]));
    let state = f.settle();
    f.current(&state);
    let output = f.output();
    let target = output.create_view(&Default::default());
    let mut view = RenderView::new(
        &f.gpu.device,
        output.format(),
        SIDE,
        SIDE,
        AntiAliasing::Off,
    );
    let mut draw = |items: &DebugDraw| {
        view.submit_debug(
            &f.scene,
            &f.camera,
            &target,
            Default::default(),
            Default::default(),
            items,
        )
        .unwrap();
        [&output, view.view.gbuffer().depth_view().texture()]
            .map(|tex| f.gpu.read_back_texture(tex, f.target.size(), 4).unwrap())
    };
    let base = draw(&DebugDraw::default());
    let spot = |mode, distance| {
        let mut items = DebugDraw::default();
        items.set_depth(mode);
        items.marker(
            f.camera.position + f.camera.forward() * distance,
            Marker::Dot,
            [0., 1., 0., 1.],
            8.,
        );
        items
    };
    let hidden = draw(&spot(Depth::Visible, 1.));
    let xray = draw(&spot(Depth::XRay, 1.));
    let through = draw(&spot(Depth::Always, 1.));
    assert_eq!(hidden, base);
    assert_eq!(through, draw(&spot(Depth::Visible, 0.25)));
    assert_eq!(through, draw(&spot(Depth::XRay, 0.25)));
    assert_eq!(through, draw(&spot(Depth::Always, 200.)));
    let g = |frame: &[Vec<u8>; 2]| center::<4>(&frame[0])[1];
    assert!(g(&hidden) < g(&xray) && g(&xray) < g(&through));
    assert_eq!(through[1], base[1]);
    assert_eq!(xray[1], base[1]);
    let mut items = DebugDraw::default();
    let p = f.camera.position + f.camera.forward() * 0.25;
    let white = [1.; 4];
    items.polygon(
        &[p - DVec3::X * 0.1, p + DVec3::X * 0.1, p + DVec3::Z * 0.1],
        white,
    );
    items.arrow(p, p + DVec3::X * 0.12, white, 2.);
    items.dashed(p, p - DVec3::Z * 0.12, white, 2.);
    let overlay = draw(&items);
    assert_eq!(overlay[1], base[1]);
    assert!(pixel::<4>(&overlay[0], 32, 26)[0] > 240);
    assert!(pixel::<4>(&overlay[0], 43, 32)[2] > 200);
    assert_ne!(
        pixel::<4>(&overlay[0], 32, 34),
        pixel::<4>(&overlay[0], 32, 40)
    );
    assert_eq!(draw(&DebugDraw::default()), base);
}

#[test]
fn render_view_composes_optional_previews_and_hud_without_stale_draws() {
    let mut f = Fixture::new();
    f.bind();
    f.submit(f.install(&[IVec3::ZERO]));
    let state = f.settle();
    f.current(&state);
    let output = f.output();
    let target = output.create_view(&Default::default());
    let mut view = RenderView::new(
        &f.gpu.device,
        output.format(),
        SIDE,
        SIDE,
        AntiAliasing::Off,
    );
    let mut draw = |previews, hud| {
        view.submit(
            &f.scene,
            &f.camera,
            &target,
            Default::default(),
            OverlayFrame {
                previews,
                hud,
                ..Default::default()
            },
        )
        .unwrap();
        f.gpu
            .read_back_texture(&output, f.target.size(), 4)
            .unwrap()
    };
    let ghost = |cell| {
        [VoxelPreview {
            pose: Pose {
                translation: DVec3::X * 0.125,
                rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            },
            animations: vec![],
            ghosts: vec![Ghost {
                cell,
                shape: Shape::Full,
                color: [0., 1., 0.],
            }],
            selection: None,
        }]
    };
    let layers = [vec![Item {
        rect: [3., 3., 2., 2.],
        color: [0., 0., 1., 1.],
        kind: Kind::Rect { radius: 0. },
    }]];
    let hud = || {
        Some(Hud {
            size: [8., 8.],
            layers: &layers,
            text: None,
        })
    };
    let behind = ghost(IVec3::X);
    let ahead = ghost(-IVec3::X);
    let base = draw(&[], None);
    let red = center::<4>(&base);
    assert!(red[0] > 100 && red[1] == 0);
    assert_eq!(center::<4>(&draw(&behind, None)), red);
    let front = center::<4>(&draw(&ahead, None));
    assert!(front[0] < red[0] && front[1] > 0, "{front:?}");
    let blue = [0, 0, 255, 255];
    assert_eq!(center::<4>(&draw(&ahead, hud())), blue);
    assert_eq!(center::<4>(&draw(&[], hud())), blue);
    assert_eq!(draw(&[], None), base);
}

#[test]
fn placement_grid_fades_in_local_cells_and_respects_scene_depth() {
    let mut f = Fixture::new();
    f.bind();
    f.submit(f.install(&[IVec3::ZERO]));
    let state = f.settle();
    f.current(&state);
    let mut read = f.read_view();
    let base = read(&f, OverlayFrame::default());
    let grid = |x, y| OverlayFrame {
        grid: Some(PlacementGrid {
            pose: state.pose,
            cell: IVec3::new(x, y, 0),
            face: Face::PosY,
        }),
        ..Default::default()
    };
    let on_panel = read(&f, grid(0, -1));
    assert!(read(&f, grid(0, -1)) == on_panel);
    assert_eq!(center::<4>(&on_panel[0]), center::<4>(&base[0]));
    let (depths, remainder) = base[1].as_chunks::<4>();
    assert!(remainder.is_empty());
    let covered = |frame: &[Vec<u8>; 2]| {
        assert!(frame[1] == base[1]);
        let (pixels, remainder) = frame[0].as_chunks::<4>();
        assert!(remainder.is_empty());
        assert_eq!(pixels.len(), depths.len());
        pixels
            .iter()
            .zip(depths)
            .filter(|(_, depth)| **depth != [0; 4])
            .flat_map(|(&rgba, _)| rgba)
            .collect::<Vec<_>>()
    };
    let solid = covered(&base);
    let near = covered(&on_panel);
    assert_ne!(near, solid);
    let adjacent = covered(&read(&f, grid(-1, -1)));
    assert!(near.iter().zip(adjacent).all(|(&a, b)| a.abs_diff(b) <= 1));
    let signal = |pixels: &[u8]| {
        pixels
            .iter()
            .zip(&solid)
            .map(|(&a, &b)| u32::from(a.abs_diff(b)))
            .sum::<u32>()
    };
    let middle = covered(&read(&f, grid(-10, -1)));
    let edge = covered(&read(&f, grid(-14, -1)));
    assert!(signal(&near) > signal(&middle) && signal(&middle) > signal(&edge));
    assert!(signal(&edge) > 0);
    assert_eq!(covered(&read(&f, grid(-17, -1))), solid);
    let behind = read(&f, grid(0, 0));
    assert!(behind[0] != base[0]);
    assert_eq!(covered(&behind), solid);
    assert!(read(&f, OverlayFrame::default()) == base);
}

#[test]
fn render_view_composes_distinct_parent_animation_batches_in_one_frame() {
    let f = Fixture::new();
    let output = f.output();
    let target = output.create_view(&Default::default());
    let mut view = RenderView::new(
        &f.gpu.device,
        output.format(),
        SIDE,
        SIDE,
        AntiAliasing::Off,
    );
    let mut draw = |previews| {
        view.submit(
            &f.scene,
            &f.camera,
            &target,
            Default::default(),
            OverlayFrame {
                previews,
                ..Default::default()
            },
        )
        .unwrap();
        f.gpu
            .read_back_texture(&output, f.target.size(), 4)
            .unwrap()
    };
    let build = [block(IVec3::ZERO)];
    let remove = [Change {
        cell: IVec3::ZERO,
        before: Symbol::cube(31),
        after: Symbol::AIR,
    }];
    let previews = [
        (-0.1875, DQuat::IDENTITY, Action::Place, &build),
        (
            0.3125,
            DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            Action::Dismantle,
            &remove,
        ),
    ]
    .map(|(x, rotation, action, changes)| VoxelPreview {
        pose: Pose {
            translation: DVec3::X * x,
            rotation,
        },
        animations: vec![Animation {
            changes,
            action,
            progress: 0.1,
            flash: 0.,
            min: IVec3::ZERO,
            max: IVec3::ZERO,
        }],
        ghosts: vec![],
        selection: None,
    });
    let base = draw(&[]);
    let cyan = draw(&previews[..1]);
    let orange = draw(&previews[1..]);
    let combined = draw(&previews);
    let left = pixel::<4>(&combined, 15, 32);
    let right = pixel::<4>(&combined, 49, 32);
    assert_eq!(left, pixel::<4>(&cyan, 15, 32));
    assert_eq!(right, pixel::<4>(&orange, 49, 32));
    assert_ne!(left, pixel::<4>(&base, 15, 32));
    assert_ne!(right, pixel::<4>(&base, 49, 32));
    assert!(
        left[2] > left[0] && right[0] > right[2],
        "{left:?} {right:?}"
    );
    assert_eq!(draw(&[]), base);
}

#[test]
fn part_guides_keep_empty_space_clear_and_show_occluded_conflicts_without_writing_depth() {
    let mut f = Fixture::new();
    #[cfg(target_os = "macos")]
    if std::env::var_os("BOOTSTARP_GPU_BACKEND").is_none() {
        assert_eq!(f.gpu.info.backend, wgpu::Backend::Metal);
    }
    let report = f
        .world
        .step_commands([EditCommand {
            target: f.id,
            action: Action::Place,
            material: Symbol::cube(31),
            cells: vec![IVec3::ZERO],
        }
        .into()])
        .unwrap();
    assert!(report.accepted[0].as_ref().unwrap().transaction.is_some());
    let state = f.settle();
    f.current(&state);
    let output = f.output();
    let target = output.create_view(&Default::default());
    let mut view = RenderView::new(
        &f.gpu.device,
        output.format(),
        SIDE,
        SIDE,
        AntiAliasing::Off,
    );
    let mut draw = |part, hud| {
        view.submit(
            &f.scene,
            &f.camera,
            &target,
            Default::default(),
            OverlayFrame {
                part,
                hud,
                ..Default::default()
            },
        )
        .unwrap();
        [&output, view.view.gbuffer().depth_view().texture()]
            .map(|tex| f.gpu.read_back_texture(tex, f.target.size(), 4).unwrap())
    };
    let boxes = [
        CellBox {
            min: IVec3::Y,
            max: IVec3::new(1, 2, 1),
        },
        CellBox {
            min: -2 * IVec3::Y,
            max: IVec3::new(1, -1, 1),
        },
    ];
    let candidate = |intent| {
        Some(PartPreview::frames(
            Pose {
                translation: DVec3::new(0.0625, -0.125, 0.),
                rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            },
            &boxes,
            intent,
        ))
    };
    let base = draw(None, None);
    let [legal, blocked, removal] = [PartIntent::Place, PartIntent::Blocked, PartIntent::Remove]
        .map(|intent| draw(candidate(intent), None));
    for frame in [&legal, &blocked, &removal] {
        assert_eq!(frame[1], base[1]);
        assert_eq!(center::<4>(&frame[0]), center::<4>(&base[0]));
        for x in [13, 50] {
            assert_eq!(pixel::<4>(&frame[0], x, 32), pixel::<4>(&base[0], x, 32));
        }
        for x in [9, 54] {
            assert_ne!(pixel::<4>(&frame[0], x, 32), pixel::<4>(&base[0], x, 32));
        }
    }
    let cyan = pixel::<4>(&legal[0], 9, 32);
    let pale = pixel::<4>(&blocked[0], 9, 32);
    let orange = pixel::<4>(&removal[0], 9, 32);
    assert!(
        cyan[1] > cyan[0] && pale[2] >= pale[0] && orange[0] > orange[1],
        "{cyan:?} {pale:?} {orange:?}"
    );
    let conflict = |cell: &'static [IVec3]| {
        let mut p = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Blocked);
        p.occupied = cell;
        Some(p)
    };
    let behind = draw(conflict(&[IVec3::Y]), None);
    let front = draw(conflict(&[IVec3::NEG_Y]), None);
    let mut p = conflict(&[IVec3::NEG_Y]).unwrap();
    p.reserved = p.occupied;
    p.occupied = &[];
    let reserved = draw(Some(p), None);
    for frame in [&behind, &front, &reserved] {
        assert_eq!(frame[1], base[1]);
        assert_eq!(pixel::<4>(&frame[0], 20, 32), pixel::<4>(&base[0], 20, 32));
    }
    let red = center::<4>(&front[0]);
    let amber = center::<4>(&reserved[0]);
    assert!(red[0] > red[1] && amber[1] > red[1], "{red:?} {amber:?}");
    let masked = (30..35)
        .flat_map(|x| (30..35).map(move |y| (x, y)))
        .map(|(x, y)| pixel::<4>(&behind[0], x, y)[0])
        .collect::<Vec<_>>();
    assert!(*masked.iter().min().unwrap() > center::<4>(&base[0])[0]);
    assert!(
        masked.iter().max().unwrap() - masked.iter().min().unwrap() > 10,
        "{masked:?}"
    );
    let mut anchor = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Place);
    anchor.anchor = Some(IVec3::NEG_Y);
    let marker = draw(Some(anchor), None);
    assert_eq!(marker[1], base[1]);
    assert!(center::<4>(&marker[0])[2] > 175);
    let layers = [vec![Item {
        rect: [0., 0., 2., 8.],
        color: [0., 0., 1., 1.],
        kind: Kind::Rect { radius: 0. },
    }]];
    let hud = Some(Hud {
        size: [8., 8.],
        layers: &layers,
        text: None,
    });
    assert_eq!(
        pixel::<4>(&draw(candidate(PartIntent::Place), hud)[0], 9, 32),
        [0, 0, 255, 255]
    );
    assert_eq!(draw(None, None), base);
}

fn scan_row(frame: &[u8], before: &[u8], x: u32) -> u32 {
    (0..SIDE)
        .filter(|&y| pixel::<4>(frame, x, y) != pixel::<4>(before, x, y))
        .max_by_key(|&y| {
            pixel::<4>(frame, x, y)[..3]
                .iter()
                .copied()
                .map(u32::from)
                .sum::<u32>()
        })
        .expect("the sweep is visible even without a cursor")
}

#[test]
fn construction_scans_move_in_opposite_directions_and_leave_depth_until_commit() {
    let mut f = Fixture::new();
    f.bind();
    f.camera.position.y = -0.18;
    let mut read = f.read_view();
    let mut draw = |f: &Fixture| read(f, OverlayFrame::default());
    f.current(&f.world.snapshot(f.id).unwrap());
    let empty = draw(&f);
    for action in [Action::Place, Action::Dismantle] {
        let before = draw(&f);
        let mut command = f.install(&[]);
        command.action = action;
        if action == Action::Place {
            command.install = f.install(&[IVec3::ZERO]).install;
        } else {
            command.remove.push(
                f.world
                    .snapshot(f.id)
                    .unwrap()
                    .parts
                    .iter()
                    .next()
                    .unwrap()
                    .key(),
            );
        }
        let start = f.world.next_tick();
        let tx = f.submit(command);
        let mut rows = Vec::new();
        for elapsed in [0, 6, 15, 24, 29] {
            f.world.advance_before(start + elapsed + 1).unwrap();
            let state = f.world.snapshot(f.id).unwrap();
            assert!(state.transaction(tx).is_some());
            f.current(&state);
            let frame = draw(&f);
            assert!(frame[1] == before[1]);
            assert!(frame == draw(&f));
            rows.push(scan_row(&frame[0], &before[0], SIDE / 2));
        }
        let rising = action == Action::Place;
        assert!(
            rows.windows(2)
                .all(|r| if rising { r[0] > r[1] } else { r[0] < r[1] }),
            "{action:?} {rows:?}"
        );
        f.world.step([]).unwrap();
        let after = f.world.snapshot(f.id).unwrap();
        assert_eq!(after.tick, start + action.duration());
        assert!(after.transaction(tx).is_none());
        f.current(&after);
        assert_eq!(f.scene.part_stats().instances, usize::from(rising));
        assert!(draw(&f)[1] != before[1]);
    }
    assert!(draw(&f) == empty);
}

#[test]
fn scans_in_one_batch_keep_independent_progress_when_the_first_finishes() {
    let mut f = Fixture::new();
    f.bind();
    f.camera.position = DVec3::new(0.125, -0.28, 0.0625);
    let mut read = f.read_view();
    let mut draw = |f: &mut Fixture| {
        f.current(&f.world.snapshot(f.id).unwrap());
        read(f, OverlayFrame::default())
    };
    let empty = draw(&mut f);
    let start = f.world.next_tick();
    let duration = Action::Place.duration();
    let gap = 12;
    f.submit(f.install(&[IVec3::ZERO]));
    f.world.advance_before(start + gap).unwrap();
    f.submit(f.install(&[IVec3::X]));
    f.world.advance_before(start + duration - gap + 1).unwrap();
    let both = draw(&mut f);
    let left = SIDE / 2 - 4;
    let right = SIDE / 2 + 4;
    let row = scan_row(&both[0], &empty[0], left);
    assert!(row < scan_row(&both[0], &empty[0], right));
    assert!(both[1] == empty[1]);
    f.world.advance_before(start + duration + 1).unwrap();
    let one = draw(&mut f);
    assert_eq!(scan_row(&one[0], &empty[0], right), row);
    let depth = |image: &[Vec<u8>; 2], x| pixel::<4>(&image[1], x, SIDE / 2);
    assert_ne!(depth(&one, left), depth(&empty, left));
    assert_eq!(depth(&one, right), depth(&empty, right));
    f.world.advance_before(start + duration + gap + 1).unwrap();
    let done = draw(&mut f);
    assert_eq!(depth(&done, left), depth(&one, left));
    assert_eq!(depth(&done, right), depth(&one, left));
    assert_eq!(f.scene.part_stats().instances, 2);
}

#[test]
fn pending_scans_follow_the_parent_obey_occlusion_and_vanish_on_cancel() {
    let mut f = Fixture::new();
    f.bind();
    let mut read = f.read_view();
    let mut draw = |f: &Fixture| read(f, OverlayFrame::default());
    f.current(&f.world.snapshot(f.id).unwrap());
    let clear = draw(&f);
    let tx = f.submit(f.install(&[IVec3::ZERO]));
    let mut state = f.world.snapshot(f.id).unwrap();
    f.current(&state);
    let scan = draw(&f);
    assert!(scan[0] != clear[0] && scan[1] == clear[1]);
    let pose = Pose {
        translation: DVec3::splat(1e9),
        rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
    };
    state.pose = pose;
    f.current(&state);
    assert!(draw(&f) == clear);
    let eye = f.camera.position;
    f.camera.position = pose.translation + pose.rotation * eye;
    f.camera
        .look_at(pose.translation + pose.rotation * DVec3::splat(0.0625));
    f.current(&state);
    let moved = draw(&f);
    assert!(moved[1] == clear[1]);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let covered =
                |image: &[Vec<u8>; 2]| pixel::<4>(&image[0], x, y) != pixel::<4>(&clear[0], x, y);
            assert_eq!(covered(&scan), covered(&moved));
        }
    }
    f.world
        .step_commands([Command::Cancel(tx)])
        .unwrap()
        .accepted[0]
        .as_ref()
        .unwrap();
    f.camera.position = eye;
    f.camera.look_at(DVec3::splat(0.0625));
    f.current(&f.world.snapshot(f.id).unwrap());
    assert!(draw(&f) == clear);
    let wall = f
        .world
        .step([EditCommand {
            target: f.id,
            action: Action::Place,
            material: Symbol::cube(31),
            cells: vec![IVec3::NEG_Y],
        }])
        .unwrap();
    assert_eq!(wall.accepted, [Ok(1)]);
    let installed = f.settle();
    f.current(&installed);
    let hidden = draw(&f);
    assert_ne!(center::<4>(&hidden[1]), center::<4>(&clear[1]));
    f.submit(f.install(&[IVec3::ZERO]));
    f.current(&f.world.snapshot(f.id).unwrap());
    assert!(draw(&f) == hidden);
}

#[test]
fn grouped_preview_draws_multiple_meshes_and_cursor_with_blocked_tint() {
    static PANELS: LazyLock<PartDefinitions> = LazyLock::new(|| {
        PartDefinitions::fixture([
            ("test:panel", panel_definition()),
            ("test:triangle", panel_definition()),
        ])
        .unwrap()
    });
    let mut f = Fixture::with_kind(&PANELS, "test:panel");
    f.bind();
    let triangle = PANELS.get("test:triangle").unwrap();
    let blue = mesh().map(|v| Vertex {
        color: [0., 0., 1.],
        ..v
    });
    f.scene.register_mesh(&triangle, &blue, &[0, 1, 2]).unwrap();
    f.camera.position.y = -1.2;
    f.current(&f.world.snapshot(f.id).unwrap());
    let cursor = f.install(&[IVec3::X * 3]).install[0].resolve().unwrap();
    let mut command = f.install(&[-IVec3::X * 3, -IVec3::X]);
    command
        .install
        .push(Placement::new(triangle, IVec3::X, Orientation::default()));
    f.submit(command);
    let parts: Vec<_> = f.settle().parts.iter().cloned().collect();
    assert_eq!(parts.len(), 3);
    let mut read = f.read_view();
    let [clear, depth] = read(&f, OverlayFrame::default());
    let mut draw = |instances: &[isleward_logic::part::PartInstance],
                    model: Option<&isleward_logic::part::ResolvedPlacement>,
                    intent| {
        let mut preview =
            PartPreview::frames(Pose::IDENTITY, &[], intent).with_instances(f.id, instances);
        preview.model = model.map(|placement| PreviewModel {
            parent: f.id,
            placement,
        });
        let [color, z] = read(
            &f,
            OverlayFrame {
                part: Some(preview),
                ..Default::default()
            },
        );
        assert_eq!(z, depth);
        color
    };
    let mut expected = clear.clone();
    for placement in parts.iter().map(|p| p.resolved()).chain([&cursor]) {
        let single = draw(&[], Some(placement), PartIntent::Place);
        assert!(single != clear);
        assert!(draw(&[], Some(placement), PartIntent::Blocked) == single);
        for ((dst, background), pixel) in expected
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(clear.as_chunks::<4>().0)
            .zip(single.as_chunks::<4>().0)
        {
            if pixel != background {
                assert_eq!(dst, background);
                *dst = *pixel;
            }
        }
    }
    assert!(draw(&parts, Some(&cursor), PartIntent::Place) == expected);
    let blocked = draw(&parts, Some(&cursor), PartIntent::Blocked);
    let mut blue_pixels = 0;
    for ((valid, invalid), background) in expected
        .as_chunks::<4>()
        .0
        .iter()
        .zip(blocked.as_chunks::<4>().0)
        .zip(clear.as_chunks::<4>().0)
    {
        if valid != background && valid[2] > valid[0] {
            assert!(invalid[0] > invalid[2], "{valid:?} -> {invalid:?}");
            blue_pixels += 1;
        }
    }
    assert!(blue_pixels > 0);
    let group_only = draw(&parts, None, PartIntent::Place);
    assert!(group_only != expected && group_only != clear);
    let panel = parts
        .iter()
        .find(|p| p.kind().same_definition(&f.kind))
        .unwrap();
    let mut many = vec![panel.clone(); 1024];
    many.extend_from_slice(&parts);
    assert!(draw(&many, None, PartIntent::Place) == group_only);
    assert!(draw(&[], None, PartIntent::Blocked) == clear);
    assert_eq!(f.scene.part_stats().instances, 0);

    f.current(&f.world.snapshot(f.id).unwrap());
    let original = read(&f, OverlayFrame::default());
    assert!(original[0] != clear);
    let mut reference = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Place);
    reference.model = Some(PreviewModel {
        parent: f.id,
        placement: &cursor,
    });
    let mut overlay = |part| {
        read(
            &f,
            OverlayFrame {
                part: Some(part),
                ..Default::default()
            },
        )
    };
    let expected = overlay(reference);
    assert!(expected[0] != original[0] && expected[1] == original[1]);
    // Rotate a square around its centre so its pixels must match the independent cursor model.
    let centre = |vertex: IVec3| (vertex.as_dvec3() + DVec3::new(0.5, 0., 0.5)) * 0.125;
    let rotation = DQuat::from_xyzw(0., 1., 0., 0.);
    let pose = Pose {
        translation: centre(cursor.origin_vertex()) - rotation * centre(panel.origin_vertex()),
        rotation,
    };
    let replica = PartPreview::frames(pose, &[], PartIntent::Place)
        .with_instances(f.id, std::slice::from_ref(panel));
    assert!(overlay(replica) == expected);
    assert!(read(&f, OverlayFrame::default()) == original);
    assert_eq!(f.scene.part_stats().instances, parts.len());
}

#[test]
fn model_preview_uses_real_mesh_and_config_without_touching_scene_or_depth() {
    let mut f = Fixture::new();
    f.bind();
    let cfg = OAK_CONFIG;
    let oak = DEFS.get("test:preview_oak").unwrap();
    f.scene.register_tree(&oak).unwrap();
    let at = |config| {
        let mut install = Placement::new(oak, IVec3::ZERO, Orientation::default());
        install.config = PartConfig::Tree(config);
        install.resolve().unwrap()
    };
    let rigid = f.install(&[IVec3::ZERO]).install[0].resolve().unwrap();
    let empty = f.world.snapshot(f.id).unwrap();
    f.current(&empty);
    let mut read = f.read_view();
    let mut draw = |f: &Fixture, placement: Option<&isleward_logic::part::ResolvedPlacement>| {
        let part = placement.map(|placement| {
            let mut p = PartPreview::frames(Pose::IDENTITY, &[], PartIntent::Place);
            p.model = Some(PreviewModel {
                parent: f.id,
                placement,
            });
            p
        });
        read(
            f,
            OverlayFrame {
                part,
                ..Default::default()
            },
        )
    };
    let clear = draw(&f, None);
    let panel = draw(&f, Some(&rigid));
    let red = center::<4>(&panel[0]);
    assert_ne!(red, center::<4>(&clear[0]));
    assert!(red[0] > red[1] && red[0] < 235, "{red:?}");
    assert_eq!(panel[1], clear[1]);
    assert_eq!(pixel::<4>(&panel[0], 0, 0), pixel::<4>(&clear[0], 0, 0));
    f.camera.position = DVec3::new(0., -7., 2.6);
    f.camera.look_at(DVec3::Z * 2.6);
    f.current(&empty);
    let backdrop = draw(&f, None);
    let red_tree = draw(&f, Some(&at(cfg)));
    let green_cfg = TreeConfig {
        foliage: [0, 255, 0],
        bark: [0, 255, 0],
        ..cfg
    };
    let green_tree = draw(&f, Some(&at(green_cfg)));
    let shorter = draw(
        &f,
        Some(&at(TreeConfig {
            seed: 198,
            height_mm: 3800,
            ..green_cfg
        })),
    );
    let mask = |image: &[Vec<u8>; 2]| {
        assert_eq!(image[1], backdrop[1]);
        let (pixels, tail) = image[0].as_chunks::<4>();
        let (background, remainder) = backdrop[0].as_chunks::<4>();
        assert!(tail.is_empty() && remainder.is_empty());
        assert_eq!(pixels.len(), background.len());
        pixels
            .iter()
            .zip(background)
            .map(|(a, b)| a != b)
            .collect::<Vec<_>>()
    };
    let pixels = mask(&red_tree);
    assert!(pixels.iter().filter(|&&v| v).count() > 100);
    assert_eq!(pixels, mask(&green_tree));
    assert_ne!(pixels, mask(&shorter));
    assert_ne!(red_tree[0], green_tree[0]);
    assert_eq!(draw(&f, Some(&at(cfg))), red_tree);
    assert_eq!(draw(&f, None), backdrop);
    assert_eq!(draw(&f, Some(&at(green_cfg))), green_tree);
    assert_eq!(draw(&f, None), backdrop);
    let stats = f.scene.part_stats();
    assert_eq!(
        (stats.instances, stats.uploaded_bytes, stats.page_uploads),
        (0, 0, 0)
    );
    assert_eq!(f.scene.published_structure(f.id), Some(0));
    let mut command = f.install(&[]);
    let mut plant = Placement::new(oak, IVec3::ZERO, Orientation::default());
    plant.config = PartConfig::Tree(green_cfg);
    command.install.push(plant);
    f.submit(command);
    f.current(&f.world.snapshot(f.id).unwrap());
    let planted = draw(&f, None);
    assert_eq!(pixels, mask(&planted));
    f.world.advance_before(16).unwrap();
    f.current(&f.world.snapshot(f.id).unwrap());
    let halfway = draw(&f, None);
    assert_eq!(pixels, mask(&halfway));
    assert!(planted[0] != halfway[0]);
}

#[test]
fn late_mesh_and_failed_part_or_voxel_budget_keep_old_pixels_then_retry() {
    let mut f = Fixture::new();
    let old = f.world.snapshot(f.id).unwrap();
    f.current(&old);
    let before = f.read();
    let mut cmd = f.install(&[IVec3::X * 2]);
    cmd.voxels.push(block(IVec3::ZERO));
    f.submit(cmd);
    let new = f.settle();
    assert_eq!(
        f.prepare(&new).unwrap(),
        Publication::WaitingForMesh("test:panel".into())
    );
    assert_eq!(f.read(), before);
    f.bind();
    f.scene.set_budgets(1 << 20, 168);
    assert!(f.prepare(&new).unwrap_err().contains("instance budget"));
    assert_eq!(f.scene.stats().compiled_chunks, 0);
    assert_eq!(f.read(), before);
    f.scene.set_budgets(0, 1 << 20);
    let mut fault = false;
    for _ in 0..16 {
        let result = f.prepare(&new);
        assert_eq!(f.scene.published_structure(f.id), Some(0));
        assert_eq!(f.scene.part_stats().instances, 0);
        assert_eq!(f.read(), before);
        if let Err(e) = result {
            assert!(e.contains("budget"), "{e}");
            fault = true;
            break;
        }
    }
    assert!(fault);
    assert!(f.prepare(&old).is_err());
    f.scene.set_budgets(1 << 20, 1 << 20);
    for _ in 0..16 {
        if f.prepare(&new).unwrap() == Publication::Current {
            break;
        }
        assert_eq!(f.read(), before);
    }
    assert_eq!(f.scene.published_structure(f.id), Some(1));
    assert_eq!(f.scene.part_stats().instances, 1);
    let pixels = f.read();
    assert_eq!(center::<4>(&pixels[0]), GREEN);
    assert!(pixels[0].as_chunks::<4>().0.contains(&RED));
    let mut cold = RenderScene::with_materials(
        &f.gpu.device,
        &f.gpu.queue,
        &[Material::solid(31, [0., 1., 0.])],
    )
    .unwrap();
    cold.register_mesh(&f.kind, &mesh(), &[0, 1, 2, 2, 3, 0])
        .unwrap();
    f.scene = cold;
    f.current(&new);
    assert_eq!(f.read(), pixels);
}

fn split_bridge(f: &mut Fixture) -> (SpatialSnapshot, SpatialSnapshot, SpatialSnapshot) {
    f.bind();
    f.camera.position.x = 0.1875;
    f.camera.look_at(DVec3::new(0.1875, 0.0625, 0.0625));
    let mut setup = f.install(&[]);
    setup.voxels = (0..3).map(|i| block(IVec3::X * i)).collect();
    setup.install = [IVec3::ZERO, IVec3::X * 2]
        .map(|cell| {
            Placement::new(f.kind, cell + IVec3::Z, Orientation::default()).supported_by(cell)
        })
        .into();
    f.submit(setup);
    let old = f.settle();
    f.world
        .enable_island(f.id, IVec3::ZERO, DVec3::ZERO)
        .unwrap();
    f.current(&old);
    let cut = EditCommand {
        target: f.id,
        action: Action::Dismantle,
        material: Symbol::cube(31),
        cells: vec![IVec3::X],
    };
    assert_eq!(f.world.step([cut]).unwrap().accepted, [Ok(1)]);
    let parent = f.settle();
    let child = f
        .world
        .snapshots()
        .into_iter()
        .find(|s| s.id != f.id)
        .unwrap();
    assert_eq!(child.family, parent.id);
    assert_eq!(parent.family_size(), 2);
    assert_eq!(child.family_size(), 2);
    assert_eq!(parent.parts.len(), 1);
    assert_eq!(child.parts.len(), 1);
    assert!(
        old.parts
            .iter()
            .any(|p| p.key() == child.parts.iter().next().unwrap().key())
    );
    (old, parent, child)
}

#[test]
fn split_family_keeps_old_a_until_voxel_and_parts_for_new_b_are_ready() {
    let mut f = Fixture::new();
    let (old_a, new_a, new_b) = split_bridge(&mut f);
    let before = f.read();
    assert_eq!(center::<4>(&before[0]), GREEN);
    for partial in [&new_a, &new_b] {
        assert_eq!(
            f.prepare(partial).unwrap_err(),
            "incomplete structure family"
        );
        assert_eq!(f.read(), before);
    }
    let budget = f.scene.part_stats().resident_bytes();
    f.scene.set_budgets(1 << 20, budget);
    assert_eq!(
        f.scene
            .prepare(new_a.tick, &[&new_a, &new_b], &f.camera)
            .unwrap_err(),
        "part instance budget exceeded"
    );
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(old_a.voxels.version())
    );
    assert_eq!(f.scene.published_revision(new_b.id), None);
    assert_eq!(f.scene.part_stats().instances, 2);
    assert_eq!(f.read(), before);

    assert!(f.prepare(&old_a).is_err());
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(old_a.voxels.version())
    );
    assert_eq!(f.scene.published_revision(new_b.id), None);
    assert_eq!(f.read(), before);

    f.scene.set_budgets(1 << 20, 1 << 20);
    for _ in 0..16 {
        if f.scene
            .prepare(new_a.tick, &[&new_a, &new_b], &f.camera)
            .unwrap()
            == Publication::Current
        {
            break;
        }
    }
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(new_a.voxels.version())
    );
    assert_eq!(
        f.scene.published_revision(new_b.id),
        Some(new_b.voxels.version())
    );
    assert_eq!(f.scene.part_stats().instances, 2);
    let pixels = f.read();
    assert_ne!(center::<4>(&pixels[0]), GREEN);
    assert!(pixels[0].as_chunks::<4>().0.contains(&RED));
    assert!(pixels[0].as_chunks::<4>().0.contains(&GREEN));
}

#[test]
fn pending_voxel_stream_keeps_same_family_resident_as_one_old_group() {
    let mut f = Fixture::new();
    let (_, mut a, mut initial_b) = split_bridge(&mut f);
    let b = initial_b.id;
    let mut edit_a = f.install(&[]);
    edit_a.voxels = (1..=512).map(|i| block(IVec3::NEG_X * i)).collect();
    edit_a.install.push(
        Placement::new(f.kind, IVec3::NEG_X + IVec3::Z, Orientation::default())
            .supported_by(IVec3::NEG_X),
    );
    let mut edit_b = f.install(&[]);
    edit_b.target = b;
    edit_b.action = Action::Dismantle;
    edit_b
        .remove
        .push(initial_b.parts.iter().next().unwrap().key());
    let input = f
        .world
        .step_commands([edit_a.into(), edit_b.into()])
        .unwrap();
    assert!(input.accepted.iter().all(Result::is_ok));
    let new_a = f.settle();
    let new_b = f.world.snapshot(b).unwrap();
    assert_ne!(a.voxels.version(), new_a.voxels.version());
    assert!(new_b.parts.is_empty());
    a.pose = new_a.pose;
    initial_b.pose = new_b.pose;
    assert_eq!(
        f.scene
            .prepare(a.tick, &[&a, &initial_b], &f.camera)
            .unwrap(),
        Publication::Current
    );
    let old_a_revision = a.voxels.version();
    let old_b_revision = initial_b.voxels.version();
    let before = f.read();

    let mut waited = false;
    for _ in 0..64 {
        let publication = f
            .scene
            .prepare(new_a.tick, &[&new_a, &new_b], &f.camera)
            .unwrap();
        if publication == Publication::WaitingForVoxels(f.id) {
            waited = true;
            assert_eq!(f.scene.published_revision(f.id), Some(old_a_revision));
            assert_eq!(f.scene.published_revision(b), Some(old_b_revision));
            assert_eq!(
                f.scene.published_structure(b),
                Some(initial_b.structure_revision)
            );
            assert_eq!(f.scene.part_stats().instances, 2);
            assert_eq!(f.read(), before);
        } else {
            assert_eq!(publication, Publication::Current);
            break;
        }
    }
    assert!(waited);
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(new_a.voxels.version())
    );
    assert_eq!(f.scene.published_revision(b), Some(old_b_revision));
    assert_eq!(
        f.scene.published_structure(b),
        Some(new_b.structure_revision)
    );
}

#[test]
fn dismantling_a_visible_part_and_block_never_displays_half_a_removal() {
    let mut f = Fixture::new();
    f.bind();
    let mut setup = f.install(&[IVec3::X * 2, IVec3::X * 100]);
    setup.voxels.push(block(IVec3::ZERO));
    f.submit(setup);
    let original = f.settle();
    f.current(&original);
    let before = f.read();
    assert_eq!(center::<4>(&before[0]), GREEN);
    assert!(before[0].as_chunks::<4>().0.contains(&RED));

    let key = original
        .parts
        .iter()
        .find(|p| p.attachment().origin() == IVec3::X * 2)
        .unwrap()
        .key();
    let mut remove = f.install(&[]);
    remove.action = Action::Dismantle;
    remove.remove.push(key);
    remove.voxels.push(Change {
        cell: IVec3::ZERO,
        before: Symbol::cube(31),
        after: Symbol::AIR,
    });
    let live = f.scene.part_stats().resident_bytes();
    f.scene.set_budgets(1 << 20, live);
    f.submit(remove);
    let preview = f.world.snapshot(f.id).unwrap();
    f.current(&preview);
    assert!(f.read() == before);
    f.world
        .advance_before(f.world.next_tick() + Action::Dismantle.duration())
        .unwrap();
    let removed = f.world.snapshot(f.id).unwrap();
    assert!(!removed.parts.iter().any(|part| part.key() == key));
    assert!(f.prepare(&removed).unwrap_err().contains("instance budget"));
    assert_eq!(
        f.scene.published_structure(f.id),
        Some(original.structure_revision)
    );
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(original.voxels.version())
    );
    assert!(f.read() == before);

    f.scene.set_budgets(1 << 20, live + 16);
    for _ in 0..16 {
        if f.prepare(&removed).unwrap() == Publication::Current {
            break;
        }
        assert!(f.read() == before);
    }
    assert_eq!(
        f.scene.published_structure(f.id),
        Some(removed.structure_revision)
    );
    assert_eq!(
        f.scene.published_revision(f.id),
        Some(removed.voxels.version())
    );
    assert_eq!(f.scene.part_stats().instances, 1);
    assert!(f.read()[2].iter().all(|&byte| byte == 0));
}

#[test]
fn cancelled_mixed_successor_cannot_authorize_a_same_number_replacement() {
    let mut f = Fixture::new();
    f.bind();
    f.current(&f.world.snapshot(f.id).unwrap());
    let empty = f.read();
    let mut command = f.install(&[IVec3::ZERO]);
    command.voxels.push(block(IVec3::X * 2));
    let transaction = f.submit(command);
    let cancelled = f.world.snapshot(f.id).unwrap();
    for _ in 0..16 {
        f.current(&cancelled);
        assert!(f.read() == empty);
        if f.scene.awaiting_commit(f.id) {
            break;
        }
    }
    assert!(f.scene.awaiting_commit(f.id));
    let mut replace = f.install(&[IVec3::X * 2]);
    replace.voxels.push(block(IVec3::ZERO));
    let report = f
        .world
        .step_commands([Command::Cancel(transaction), replace.into()])
        .unwrap();
    assert!(report.accepted.iter().all(Result::is_ok));
    let replacement = f.world.snapshot(f.id).unwrap();
    assert_eq!(
        cancelled.part_candidate.as_ref().unwrap().version(),
        replacement.part_candidate.as_ref().unwrap().version()
    );
    for _ in 0..16 {
        f.current(&replacement);
        f.read();
        if f.scene.awaiting_commit(f.id) {
            break;
        }
    }
    assert!(f.scene.awaiting_commit(f.id));
    let final_state = f.settle();
    f.current(&final_state);
    assert_eq!(center::<4>(&f.read()[0]), GREEN);
    assert!(f.scene.part_bounds(f.id).unwrap().0.x > 0.);
    assert!(f.prepare(&cancelled).is_err());
    let mut sibling = f.world.snapshot(f.id).unwrap();
    sibling.parts = cancelled.part_candidate.unwrap();
    assert!(f.prepare(&sibling).is_err());
    assert_eq!(center::<4>(&f.read()[0]), GREEN);
}
