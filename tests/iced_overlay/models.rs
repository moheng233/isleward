use super::*;
use glam::DVec3;
use iced::widget::{column, row};
use isleward::{
    part::{PartId, PartType},
    scenes::{MATERIALS, fittings, scene_materials},
    ui::{Model, Orbit, model_preview},
};
use isleward_render::RenderScene;
use std::sync::{Arc, Mutex};
use voxel::{Orientation, Shape, StateId};

struct Pair(Model, Model);

impl Program for Pair {
    type Message = ();

    fn view(&self) -> Element<'_, ()> {
        iced::widget::row![
            model_preview(&self.0).size(100.),
            model_preview(&self.1).size(100.).interactive(true),
        ]
        .into()
    }

    fn update(&mut self, (): ()) -> Task<()> {
        Task::none()
    }
}

#[test]
fn camera_input_and_render_cache_are_local_to_each_preview() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let source = |id: u8| {
        let log = Arc::clone(&log);
        Model::new([DVec3::ZERO, DVec3::ONE], move |_, _, view| {
            log.lock().unwrap().push((id, view.eye));
        })
    };
    let take = || std::mem::take(&mut *log.lock().unwrap());
    let model = source(0);
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Pair(model.clone(), model),
        Settings::default(),
    );
    let view = target(&gpu.device).create_view(&Default::default());
    ui.draw_to(&view).unwrap();
    ui.draw_to(&view).unwrap();
    let initial = take();
    assert_eq!(initial.len(), 2);
    assert_eq!(initial[0], initial[1]);
    let mut host = Host::default();
    host.send(&mut ui, cursor(100., 100.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Pressed)),
        InputStatus::Ignored
    );
    host.send(&mut ui, button(ElementState::Released));
    let mut drag = |ui: &mut Ui<Pair>| {
        host.send(ui, cursor(300., 100.));
        assert_eq!(
            host.send(ui, button(ElementState::Pressed)),
            InputStatus::Captured
        );
        host.send(ui, cursor(420., 64.));
        assert_eq!(
            host.send(ui, button(ElementState::Released)),
            InputStatus::Captured
        );
        ui.draw_to(&view).unwrap();
        let changed = take();
        assert_eq!(changed.len(), 1);
        assert_ne!(changed[0].1, initial[0].1);
    };
    drag(&mut ui);
    ui.window_event(&cursor(300., 100.));
    for state in [ElementState::Pressed, ElementState::Released] {
        ui.window_event(&WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button: MouseButton::Right,
        });
    }
    ui.draw_to(&view).unwrap();
    assert_eq!(take(), [initial[0]]);
    drag(&mut ui);
    ui.program.1 = source(1);
    ui.draw_to(&view).unwrap();
    assert_eq!(take(), [(1, initial[0].1)]);
    ui.set_scale_factor(0.75);
    ui.draw_to(&view).unwrap();
    assert_eq!(take().len(), 2);
}

const SIDE: usize = 44;
const COLUMNS: usize = WIDTH as usize / SIDE;

struct Grid(Vec<Model>);

impl Program for Grid {
    type Message = ();

    fn view(&self) -> Element<'_, ()> {
        column(self.0.chunks(COLUMNS).map(|models| {
            row(models
                .iter()
                .map(|m| model_preview(m).size(SIDE as f32).into()))
            .into()
        }))
        .into()
    }

    fn update(&mut self, (): ()) -> Task<()> {
        Task::none()
    }
}

#[test]
fn removing_a_preview_releases_its_cached_model() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let drawn = Arc::new(AtomicBool::new(false));
    let marker = Arc::clone(&drawn);
    let model = Model::new([DVec3::ZERO, DVec3::ONE], move |_, _, _| {
        marker.store(true, Ordering::Relaxed);
    });
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        1.,
        Grid(vec![model]),
        Settings::default(),
    );
    let view = target(&gpu.device).create_view(&Default::default());
    ui.draw_to(&view).unwrap();
    assert!(drawn.load(Ordering::Relaxed));
    ui.program.0.clear();
    ui.draw_to(&view).unwrap();
    assert_eq!(Arc::strong_count(&drawn), 1);
}

#[test]
fn warm_up_uses_host_dpi_without_changing_live_input_or_viewport() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let draws = Arc::new(AtomicUsize::new(0));
    let counter = draws.clone();
    let model = Model::instanced([DVec3::ZERO, DVec3::ONE], move || {
        let counter = counter.clone();
        move |_, _, _| {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    });
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        2.,
        Pair(model.clone(), model.clone()),
        Settings::default(),
    );
    let view = target(&gpu.device).create_view(&Default::default());
    let warm = |ui: &mut Ui<Pair>| {
        ui.warm_up(
            &gpu.device,
            Size::new(100, 100),
            model_preview(&model).size(100.).interactive(true).into(),
        )
        .unwrap();
        assert_eq!(ui.viewport().unwrap().logical_size(), Size::new(320., 160.));
        assert!(ui.take_host_actions().is_empty());
    };
    warm(&mut ui);
    assert_eq!(draws.load(Ordering::Relaxed), 1);
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 1);

    let mut host = Host::default();
    host.send(&mut ui, cursor(300., 100.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Pressed)),
        InputStatus::Captured
    );
    warm(&mut ui);
    host.send(&mut ui, cursor(350., 140.));
    assert_eq!(
        host.send(&mut ui, button(ElementState::Released)),
        InputStatus::Captured
    );
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 2);
    ui.set_scale_factor(0.75);
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 4);
}

#[test]
fn identical_previews_share_work_and_reuse_recent_images_without_retaining_models() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let draws = Arc::new(AtomicUsize::new(0));
    let source = || {
        let marker = draws.clone();
        Model::instanced([DVec3::ZERO, DVec3::ONE], move || {
            let counter = marker.clone();
            move |_, _, _| {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    let model = source();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        1.,
        Grid(vec![model.clone(); 6]),
        Settings::default(),
    );
    let view = target(&gpu.device).create_view(&Default::default());
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 1);
    ui.program.0 = vec![source()];
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 2);
    ui.program.0 = vec![model.clone()];
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 2);
    assert_eq!(Arc::strong_count(&draws), 2);
    ui.program.0.clear();
    ui.draw_to(&view).unwrap();
    ui.program.0.push(model);
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 3);
}

#[test]
fn recent_previews_are_bounded_and_expire_while_the_hud_stays_visible() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let draws = Arc::new(AtomicUsize::new(0));
    let models = (0..37)
        .map(|_| {
            let draws = draws.clone();
            Model::instanced([DVec3::ZERO, DVec3::ONE], move || {
                let draws = draws.clone();
                move |_, _, _| {
                    draws.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect::<Vec<_>>();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        1.,
        Grid(models.clone()),
        Settings::default(),
    );
    let view = target(&gpu.device).create_view(&Default::default());
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.swap(0, Ordering::Relaxed), 37);
    ui.program.0.truncate(1);
    ui.draw_to(&view).unwrap();
    ui.program.0.clone_from(&models);
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.swap(0, Ordering::Relaxed), 36 - 32);
    ui.program.0.truncate(1);
    for _ in 0..121 {
        ui.draw_to(&view).unwrap();
    }
    assert_eq!(draws.load(Ordering::Relaxed), 0);
    ui.program.0 = models;
    ui.draw_to(&view).unwrap();
    assert_eq!(draws.load(Ordering::Relaxed), 36);
}

struct Angles(Model, Vec<Orbit>);

impl Program for Angles {
    type Message = ();

    fn view(&self) -> Element<'_, ()> {
        column(self.1.chunks(8).map(|angles| {
            row(angles
                .iter()
                .map(|&angle| model_preview(&self.0).size(SIDE as f32).orbit(angle).into()))
            .into()
        }))
        .into()
    }

    fn update(&mut self, (): ()) -> Task<()> {
        Task::none()
    }
}

#[test]
fn simultaneous_angles_match_independent_renders_and_survive_partial_updates() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let scene = RenderScene::with_materials(&gpu.device, &gpu.queue, &scene_materials()).unwrap();
    let model = || {
        scene
            .voxel_model(Shape::RampUpXPos, MATERIALS[0].0.slot)
            .unwrap()
    };
    let angles = (0..32)
        .map(|i| Orbit {
            azimuth: f64::from(i) * 0.17,
            ..Orbit::default()
        })
        .collect::<Vec<_>>();
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        1.,
        Angles(model(), angles.clone()),
        Settings::default(),
    );
    let draw = |ui: &mut Ui<Angles>| {
        let texture = target(&gpu.device);
        ui.draw_to(&texture.create_view(&Default::default()))
            .unwrap();
        let data = readback(&gpu, &texture);
        (0..ui.program.1.len())
            .map(|i| {
                let x = i % 8 * SIDE;
                let y = i / 8 * SIDE;
                data.as_chunks::<{ WIDTH as usize * 4 }>()
                    .0
                    .iter()
                    .skip(y)
                    .take(SIDE)
                    .flat_map(|line| line[x * 4..(x + SIDE) * 4].iter().copied())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let mut expected = draw(&mut ui);
    assert!(expected[0] != expected[15]);
    ui.program.1.swap(1, 30);
    expected.swap(1, 30);
    ui.program.1[8] = angles[3];
    expected[8] = expected[3].clone();
    let new_angle = Orbit {
        azimuth: 1.15,
        elevation: -0.73,
    };
    ui.program.1[0] = new_angle;
    let updated = draw(&mut ui);
    for (index, angle) in [
        (0, new_angle),
        (15, angles[15]),
        (30, angles[1]),
        (31, angles[31]),
    ] {
        ui.program = Angles(model(), vec![angle]);
        let single = draw(&mut ui);
        assert!(single[0] == updated[index], "wrong camera for tile {index}");
    }
    assert!(updated[0] != expected[0]);
    assert!(updated[1..] == expected[1..]);
}

#[test]
fn scene_geometry_materials_and_part_instances_render_in_isolated_tiles() {
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default()).unwrap();
    let mut scene =
        RenderScene::with_materials(&gpu.device, &gpu.queue, &scene_materials()).unwrap();
    let slot = MATERIALS[0].0.slot;
    assert!(scene.voxel_model(Shape::Air, slot).is_err());
    let mut tiles = Shape::solids()
        .into_iter()
        .map(|shape| scene.voxel_model(shape, slot).unwrap())
        .collect::<Vec<_>>();
    let solids = tiles.len();
    for (mat, _) in MATERIALS {
        tiles.push(
            scene
                .voxel_model(StateId::CUBE.geometry(), mat.slot)
                .unwrap(),
        );
    }
    let [cargo, beacon, oak] = [PartId::Cargo, PartId::Beacon, PartId::Oak].map(PartType::native);
    let pose = Orientation::default();
    let mut config = oak.definition().default_tree_config().unwrap();
    assert!(scene.part_model(&cargo, pose, None).is_err());
    for (kind, mesh) in [(cargo, fittings::cargo()), (beacon, fittings::beacon())] {
        scene
            .register_mesh(&kind, &mesh.vertices, &mesh.indices)
            .unwrap();
    }
    scene.register_tree(&oak).unwrap();
    assert!(scene.part_model(&cargo, pose, Some(config)).is_err());
    let parts = tiles.len();
    tiles.push(scene.part_model(&cargo, pose, None).unwrap());
    tiles.push(scene.part_model(&cargo, pose.rotate(), None).unwrap());
    tiles.push(scene.part_model(&beacon, pose, None).unwrap());
    tiles.push(scene.part_model(&oak, pose, None).unwrap());
    config.foliage = [255, 20, 20];
    tiles.push(scene.part_model(&oak, pose, Some(config)).unwrap());
    drop(scene);

    let count = tiles.len();
    assert!(count.div_ceil(COLUMNS) * SIDE <= HEIGHT as usize);
    let texture = target(&gpu.device);
    let mut ui = Ui::offscreen(
        &gpu,
        FORMAT,
        PhysicalSize::new(WIDTH, HEIGHT),
        1.,
        Grid(tiles),
        Settings::default(),
    );
    ui.draw_to(&texture.create_view(&Default::default()))
        .unwrap();
    let data = readback(&gpu, &texture);
    let rows = data.as_chunks::<4>().0.as_chunks::<{ WIDTH as usize }>().0;
    let tile = |i: usize| {
        let x = i % COLUMNS * SIDE;
        let y = i / COLUMNS * SIDE;
        rows[y..y + SIDE]
            .iter()
            .flat_map(|row| row[x..x + SIDE].iter().copied())
            .collect::<Vec<_>>()
    };
    for i in 0..count {
        let mut min = [SIDE; 2];
        let mut max = [0; 2];
        for (p, pixel) in tile(i).iter().enumerate().filter(|(_, p)| p[3] != 0) {
            let xy = [p % SIDE, p / SIDE];
            for axis in 0..2 {
                min[axis] = min[axis].min(xy[axis]);
                max[axis] = max[axis].max(xy[axis]);
            }
            assert_ne!(
                pixel,
                &[255, 0, 255, 255],
                "diagnostic material in tile {i}"
            );
        }
        assert!(min[0] < max[0] && min[1] < max[1], "empty tile {i}");
        for axis in 0..2 {
            assert!(min[axis] > 0 && max[axis] < SIDE - 1, "clipped tile {i}");
            if i < parts {
                assert!(
                    (min[axis] + max[axis]).abs_diff(SIDE - 1) <= 2,
                    "off-center voxel {i}: {min:?} {max:?}"
                );
            }
        }
        let span = (max[0] - min[0]).max(max[1] - min[1]) + 1;
        assert!(
            span >= if i < parts { 37 } else { 30 },
            "undersized tile {i}: {span}"
        );
    }
    for i in solids..parts {
        for j in solids..i {
            assert!(tile(i) != tile(j), "identical materials {i} and {j}");
        }
    }
    assert!(tile(parts) != tile(parts + 1));
    let red = |i| tile(i).iter().filter(|[b, g, r, _]| r > b && r > g).count();
    assert!(red(parts + 4) > red(parts + 3) + 40);
}
