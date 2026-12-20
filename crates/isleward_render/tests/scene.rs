use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Command, LogicWorld, Pose, SpatialId, SpatialSnapshot, StructureCommand, TransactionId,
    },
    part::{PartDefinition, PartType, Placement},
    placement::{Action, Change},
};
use isleward_render::{
    AntiAliasing, Camera, Material, OverlayFrame, Publication, RenderScene, RenderView, SceneView,
    Vertex,
    hud::{Hud, Item, Kind},
    preview::{Ghost, VoxelPreview},
};
use render_view::{GBuffer, GeometryPass, test_support::headless::HeadlessContext};
use voxel::{Orientation, Shape, Symbol, VoxelModel};

const RED: [u8; 4] = [255, 0, 0, 0];
const GREEN: [u8; 4] = [0, 255, 0, 31];
const SIDE: u32 = 64;

struct Fixture {
    gpu: HeadlessContext,
    world: LogicWorld,
    scene: RenderScene,
    id: SpatialId,
    kind: PartType,
    camera: Camera,
    target: GBuffer,
}

fn definition() -> PartDefinition {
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
        let gpu = HeadlessContext::create().unwrap();
        let mut world = LogicWorld::default();
        let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
        let kind = world.register_part("test:panel", definition()).unwrap();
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
                .map(|&target| Placement {
                    kind: self.kind.clone(),
                    target,
                    orientation: Orientation::default(),
                })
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
}

fn center<const N: usize>(data: &[u8]) -> [u8; N] {
    let offset = (SIDE as usize / 2) * (SIDE as usize + 1) * N;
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
    let mut draw = |preview, hud| {
        view.submit(
            &f.scene,
            &f.camera,
            &target,
            Default::default(),
            OverlayFrame { preview, hud },
        )
        .unwrap();
        f.gpu
            .read_back_texture(&output, f.target.size(), 4)
            .unwrap()
    };
    let ghost = |cell| {
        Some(VoxelPreview {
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
        })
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
    let base = draw(None, None);
    let red = center::<4>(&base);
    assert!(red[0] > 100 && red[1] == 0);
    assert_eq!(center::<4>(&draw(ghost(IVec3::X), None)), red);
    let front = center::<4>(&draw(ghost(-IVec3::X), None));
    assert!(front[0] < red[0] && front[1] > 0, "{front:?}");
    let blue = [0, 0, 255, 255];
    assert_eq!(center::<4>(&draw(ghost(-IVec3::X), hud())), blue);
    assert_eq!(center::<4>(&draw(None, hud())), blue);
    assert_eq!(draw(None, None), base);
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
