use super::*;

pub const ISLAND_SIZE: IVec3 = IVec3::new(4096, 3072, 120);
pub const CRUISE_SPEED_MPS: f64 = 40.0;

pub fn camera(origin: DVec3) -> Camera {
    let mut camera = Camera::new(origin);
    replay_camera(&mut camera, origin, 0.0);
    camera
}

pub fn replay_camera(camera: &mut Camera, origin: DVec3, time: f64) {
    let angle = -0.95 + time * 0.008;
    camera.position = origin
        + DVec3::new(
            536.0 * angle.cos(),
            536.0 * angle.sin(),
            160.0 + 12.0 * (time * 0.08).sin(),
        );
    camera.look_at(origin + DVec3::new(0.0, 0.0, 3.0));
}

pub fn world(seed: u32, origin: DVec3) -> DemoWorld {
    let terrain_spec = EntitySpec {
        size: ISLAND_SIZE,
        density_per_mille: 1000,
        material: 20,
        state: StateId::CUBE,
        position_meters: DVec3::ZERO,
        translation_amplitude: DVec3::ZERO,
        angular_speed: 0.0,
    };
    let mut entities = vec![LogicEntity {
        identity: LogicalEntityId(1),
        model: terrain(seed),
        spec: terrain_spec,
        pose: RigidPose::new(origin, DQuat::IDENTITY).unwrap(),
    }];
    for index in 0..4 {
        let spec = EntitySpec {
            size: IVec3::new(72, 96, 24),
            density_per_mille: 300,
            material: 24 + index,
            state: StateId::CUBE,
            position_meters: DVec3::ZERO,
            translation_amplitude: DVec3::new(
                160.0 + f64::from(index) * 24.0,
                104.0 + f64::from(index) * 16.0,
                1.0,
            ),
            angular_speed: 0.025 + f64::from(index) * 0.0045,
        };
        entities.push(LogicEntity {
            identity: LogicalEntityId(u64::from(index) + 2),
            model: aircraft(spec.material),
            spec,
            pose: flight_pose(origin, spec, 0.0, usize::from(index)),
        });
    }
    DemoWorld {
        entities,
        origin,
        simulation_time: 0.0,
    }
}

pub fn evaluate(world: &mut DemoWorld, time: f64) {
    assert!(time.is_finite() && time >= 0.0);
    world.simulation_time = time;
    for (index, entity) in world.entities.iter_mut().enumerate().skip(1) {
        entity.pose = flight_pose(world.origin, entity.spec, time, index - 1);
    }
}

pub fn evaluate_scheduled(
    world: &mut DemoWorld,
    tasks: &bootstarp_tasks::TaskExecutor,
    time: f64,
) -> Result<(), bootstarp_tasks::TaskError> {
    assert!(time.is_finite() && time >= 0.0);
    let mut group = tasks.group(bootstarp_tasks::TaskClass::Logic);
    let origin = world.origin;
    for (index, entity) in world.entities.iter().enumerate().skip(1) {
        let spec = entity.spec;
        group.submit(move |_| (index, flight_pose(origin, spec, time, index - 1)))?;
    }
    let poses = group.wait()?;
    world.simulation_time = time;
    for (index, pose) in poses {
        world.entities[index].pose = pose;
    }
    Ok(())
}

fn flight_pose(origin: DVec3, spec: EntitySpec, time: f64, index: usize) -> RigidPose {
    let phase = index as f64 * std::f64::consts::FRAC_PI_2;
    let angle = phase + time * spec.angular_speed;
    let radius = spec.translation_amplitude;
    let position = DVec3::new(
        radius.x * angle.cos(),
        radius.y * angle.sin(),
        9.0 + index as f64 * 2.5 + (angle * 2.0).sin(),
    );
    let tangent = DVec3::new(-radius.x * angle.sin(), radius.y * angle.cos(), 0.0);
    let heading = (-tangent.x).atan2(tangent.y);
    RigidPose::new(
        origin + position,
        DQuat::from_rotation_z(heading) * DQuat::from_rotation_y(0.10 * angle.sin()),
    )
    .unwrap()
}

pub(crate) fn terrain(seed: u32) -> VoxelModel {
    terrain_until(seed, || false).expect("uninterrupted terrain generation")
}

fn column(x: i32, y: i32, phase: f64) -> Option<(i32, i32)> {
    let nx = f64::from(x + 32) / 2048.0;
    let ny = f64::from(y + 32) / 1536.0;
    let radial = nx * nx + ny * ny;
    let coast = 0.91 + 0.06 * (nx * 11.0 + phase).sin() * (ny * 9.0).cos();
    if radial >= coast {
        return None;
    }
    let ridge = (1.0 - radial / coast).sqrt();
    let top = (4.0 + 12.0 * ridge + 4.0 * (nx * 8.0 + phase).sin() * (ny * 7.0).cos()) as i32;
    let bottom = (-4.0 - 59.0 * ridge.powi(3)) as i32;
    Some((bottom, top))
}

/// Bound retained source Chunk leases, not the allocator, region index or render pages.
pub(crate) fn source_reservation(seed: u32) -> u64 {
    const { assert!(voxel::BLOCK_SIZE == 32) };
    let phase = f64::from(seed % 997) * 0.01;
    // Platform 4×4, two lanes 2×4, three trunks ≤2×2×2 and crowns ≤3×3×1.
    // Include one extra platform for copy-on-write while an edit is published.
    let mut blocks = 16 + 8 + 3 * (8 + 9) + 16;
    for y in -24..24 {
        for x in -32..32 {
            if let Some((lo, hi)) = column(x * 64, y * 64, phase) {
                blocks += 4 * (hi.div_euclid(32) - lo.div_euclid(32) + 1);
            }
        }
    }
    // Terrain and replay edits only use cubes with materials 20..=23, 28, 29.
    const { assert!(voxel::MAX_SYMBOLS >= 6) };
    blocks as u64 * (voxel::Chunk::BASE_REQUESTED_OWNED_BYTES + 2 * size_of::<usize>()) as u64
}

pub(crate) fn terrain_until(seed: u32, cancelled: impl Fn() -> bool) -> Option<VoxelModel> {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let phase = f64::from(seed % 997) * 0.01;
    for tile_y in -24..24 {
        for tile_x in -32..32 {
            if cancelled() {
                return None;
            }
            let x = tile_x * 64;
            let y = tile_y * 64;
            let Some((bottom, top)) = column(x, y, phase) else {
                continue;
            };
            edit.fill(
                IVec3::new(x, y, bottom),
                IVec3::new(x + 63, y + 63, top - 5),
                Symbol::cube(21),
            )
            .unwrap();
            edit.fill(
                IVec3::new(x, y, top - 4),
                IVec3::new(x + 63, y + 63, top - 2),
                Symbol::cube(22),
            )
            .unwrap();
            edit.fill(
                IVec3::new(x, y, top - 1),
                IVec3::new(x + 63, y + 63, top),
                Symbol::cube(20),
            )
            .unwrap();
        }
    }
    edit.fill(
        IVec3::new(-64, -48, 20),
        IVec3::new(63, 47, 23),
        Symbol::cube(23),
    )
    .unwrap();
    for lane in [-40, 32] {
        edit.fill(
            IVec3::new(lane, -40, 24),
            IVec3::new(lane + 7, 39, 24),
            Symbol::cube(28),
        )
        .unwrap();
    }
    for (x, y) in [(-128, 48), (112, 72), (64, -112)] {
        edit.fill(
            IVec3::new(x, y, 0),
            IVec3::new(x + 15, y + 15, 47),
            Symbol::cube(21),
        )
        .unwrap();
        edit.fill(
            IVec3::new(x - 12, y - 12, 40),
            IVec3::new(x + 27, y + 27, 55),
            Symbol::cube(29),
        )
        .unwrap();
    }
    if cancelled() {
        return None;
    }
    edit.publish();
    Some(model)
}

fn aircraft(material: u8) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for (min, max, color) in [
        (IVec3::new(-7, -40, -4), IVec3::new(7, 29, 4), material),
        (IVec3::new(-5, 30, -3), IVec3::new(5, 47, 3), material),
        (IVec3::new(-6, 4, 5), IVec3::new(6, 25, 10), 30),
        (IVec3::new(-35, -9, -2), IVec3::new(35, 8, 0), material),
        (IVec3::new(-22, -40, 0), IVec3::new(22, -31, 2), material),
        (IVec3::new(-2, -40, 3), IVec3::new(2, -26, 13), material),
        (IVec3::new(-29, -22, -7), IVec3::new(-18, 17, -2), 23),
        (IVec3::new(18, -22, -7), IVec3::new(29, 17, -2), 23),
        (IVec3::new(-27, -24, -6), IVec3::new(-20, -23, -3), 31),
        (IVec3::new(20, -24, -6), IVec3::new(27, -23, -3), 31),
    ] {
        edit.fill(min, max, Symbol::cube(color)).unwrap();
    }
    edit.publish();
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_frames_island_and_replay_is_absolute() {
        for origin in [DVec3::ZERO, DVec3::new(1e9, -1e9, 1e9)] {
            let mut camera = camera(origin);
            for (width, height) in [(640, 480), (1280, 800), (1600, 1200)] {
                camera.resize(width, height);
                let matrix = camera.view_projection().unwrap();
                for x in [-256.0, 256.0] {
                    for y in [-192.0, 192.0] {
                        for z in [-8.0, 18.0] {
                            let clip = matrix
                                * (origin + DVec3::new(x, y, z) - camera.position).extend(1.0);
                            let ndc = clip.truncate() / clip.w;
                            assert!(clip.w > 0.0 && ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0);
                            assert!((0.0..=1.0).contains(&ndc.z));
                        }
                    }
                }
            }
            replay_camera(&mut camera, origin, 20.0);
            let expected = (camera.position, camera.yaw, camera.pitch);
            replay_camera(&mut camera, origin, 3.0);
            replay_camera(&mut camera, origin, 20.0);
            assert_eq!((camera.position, camera.yaw, camera.pitch), expected);
        }
    }

    #[test]
    fn terrain_cancellation_checks_every_tile_and_before_publication() {
        use std::cell::Cell;

        let checks = Cell::new(0);
        for stop in [1, 24 * 64 + 32, 48 * 64 + 1] {
            checks.set(0);
            assert!(
                terrain_until(DEFAULT_SEED, || {
                    checks.update(|n| n + 1);
                    checks.get() == stop
                })
                .is_none()
            );
            assert_eq!(checks.get(), stop);
        }
        checks.set(0);
        let model = terrain_until(DEFAULT_SEED, || {
            checks.update(|n| n + 1);
            false
        })
        .unwrap();
        assert_eq!(checks.get(), 48 * 64 + 1);
        assert_eq!(model.version(), 1);
    }

    #[test]
    fn island_scale_aircraft_routes_and_frozen_content() {
        let mut world = world(DEFAULT_SEED, DVec3::ZERO);
        assert_eq!(world.entities.len(), 5);
        assert_eq!(
            ISLAND_SIZE.as_dvec3() * 0.125,
            DVec3::new(512.0, 384.0, 15.0)
        );
        assert_ne!(
            world.entities[0]
                .model
                .snapshot()
                .symbol_at(IVec3::new(1600, 0, 0)),
            Symbol::AIR
        );
        assert_ne!(
            world.entities[0]
                .model
                .snapshot()
                .symbol_at(IVec3::new(0, 0, -32)),
            Symbol::AIR
        );
        assert_eq!(
            world.entities[0]
                .model
                .snapshot()
                .symbol_at(IVec3::new(2047, 1535, 0)),
            Symbol::AIR
        );
        let poses: Vec<_> = world.entities.iter().map(|entity| entity.pose).collect();
        let versions: Vec<_> = world
            .entities
            .iter()
            .map(|entity| entity.model.version())
            .collect();
        evaluate(&mut world, 15.0);
        assert_eq!(world.entities[0].pose, poses[0]);
        for index in 1..5 {
            assert_ne!(world.entities[index].pose, poses[index]);
            assert_eq!(world.entities[index].model.version(), versions[index]);
            assert!(world.entities[index].pose.translation().z > 7.0);
            let entity = &world.entities[index];
            let later = flight_pose(world.origin, entity.spec, 15.001, index - 1);
            let direction = (later.translation() - entity.pose.translation())
                .truncate()
                .normalize();
            let forward = entity.pose.rotation() * DVec3::Y;
            assert!(direction.dot(forward.truncate().normalize()) > 0.999);
        }
        let expected = world.entities[2].pose;
        evaluate(&mut world, 3.0);
        evaluate(&mut world, 15.0);
        assert_eq!(world.entities[2].pose, expected);
        let poses: Vec<_> = world.entities.iter().map(|entity| entity.pose).collect();
        let runtime = bootstarp_tasks::TaskScheduler::new(Default::default()).unwrap();
        evaluate_scheduled(&mut world, &runtime.executor(), 3.0).unwrap();
        evaluate_scheduled(&mut world, &runtime.executor(), 15.0).unwrap();
        assert_eq!(world.simulation_time, 15.0);
        assert_eq!(
            world
                .entities
                .iter()
                .map(|entity| entity.pose)
                .collect::<Vec<_>>(),
            poses
        );
    }
}
