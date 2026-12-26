use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Command, LogicWorld, Outcome, Pose, RotorCommand, RotorState, SpatialId, StructureCommand,
    },
    part::{PartId, PartType, Placement},
    placement::Action,
};
use isleward_physics::{CELL, DT};
use std::f64::consts::TAU;
use voxel::{Orientation, Symbol, VoxelModel};

const HUB: DVec3 = DVec3::new(2., 2., 0.);
const SUPPORT: IVec3 = IVec3::new(-1, 7, 3);
const VELOCITY: DVec3 = DVec3::new(0.75, -0.25, 0.);

fn near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-8, "{actual} != {expected}");
}

fn vector(actual: DVec3, expected: DVec3) {
    assert!(
        actual.distance(expected) <= 1e-8,
        "{actual:?} != {expected:?}"
    );
}

fn island() -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(SUPPORT, Symbol::cube(7)).unwrap();
    edit.publish();
    let pose = Pose {
        translation: DVec3::new(-4., 1., 2.),
        rotation: DQuat::from_rotation_z(0.37),
    };
    let base = world.spawn(model, pose).unwrap();
    world.enable_island(base, SUPPORT, VELOCITY).unwrap();
    (world, base)
}

fn install(base: SpatialId, support: IVec3, orientation: Orientation) -> StructureCommand {
    let normal = IVec3::from_array(orientation.axes()[2].map(i32::from));
    let part = Placement::new(
        PartType::native(PartId::Rotor),
        support + normal,
        orientation,
    );
    StructureCommand {
        target: base,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![part.supported_by(support)],
    }
}

fn commit(world: &mut LogicWorld, order: StructureCommand) {
    let due = world.next_tick() + order.action.duration();
    let report = world.step_commands([order.into()]).unwrap();
    let tx = report.accepted[0].as_ref().unwrap().transaction.unwrap();
    world.advance_before(due).unwrap();
    let done = world.step([]).unwrap();
    assert!(
        matches!(done.outcomes.as_slice(), [Outcome::Committed(id, _)] if *id == tx),
        "{:?}",
        done.outcomes
    );
}

fn rotor(world: &LogicWorld, base: SpatialId) -> RotorState {
    let s = world.snapshot(base).unwrap();
    let part = s.parts.iter().next().unwrap();
    assert_eq!(part.kind().name(), "workshop:part/rotor");
    let r = s.rotor(part.key()).unwrap();
    assert_eq!((r.base, r.key), (base, part.key()));
    let head = world.snapshot(r.head).unwrap();
    assert_eq!(head.tick, s.tick);
    assert_ne!(r.head, base);
    assert!(head.rotor(r.key).is_none());
    let owner = head.rotor_head().unwrap();
    assert_eq!((owner.base, owner.key, owner.head), (base, r.key, r.head));
    assert_eq!((owner.powered, owner.target_rpm), (r.powered, r.target_rpm));
    near(owner.angle, r.angle);
    near(owner.rpm, r.rpm);
    r
}

fn mounted() -> (LogicWorld, RotorState) {
    let (mut world, base) = island();
    commit(&mut world, install(base, SUPPORT, Orientation::default()));
    let r = rotor(&world, base);
    (world, r)
}

fn drive(r: RotorState, powered: bool, target_rpm: i16) -> Command {
    Command::Rotor(RotorCommand {
        base: r.base,
        key: r.key,
        powered,
        target_rpm,
    })
}

#[test]
fn a_single_part_owns_the_oriented_disk_on_all_six_faces_and_four_spins() {
    let mut orientation = Orientation::default();
    for _ in 0..6 {
        for _ in 0..4 {
            let (mut world, base) = island();
            let order = install(base, SUPPORT, orientation);
            let accepted = world.step_commands([order.into()]).unwrap();
            let tx = accepted.accepted[0].as_ref().unwrap().transaction.unwrap();
            world
                .advance_before(accepted.tick + Action::Place.duration())
                .unwrap();
            let pending = world.snapshot(base).unwrap();
            assert_eq!(world.snapshots().len(), 1);
            assert!(pending.parts.is_empty());
            let key = pending
                .part_candidate
                .as_ref()
                .unwrap()
                .iter()
                .next()
                .unwrap()
                .key();
            assert!(pending.rotor(key).is_none());
            let done = world.step([]).unwrap();
            assert!(matches!(done.outcomes.as_slice(), [Outcome::Committed(id, _)] if *id == tx));
            let r = rotor(&world, base);
            let s = world.snapshot(base).unwrap();
            let disk = world.snapshot(r.head).unwrap();
            assert_eq!(world.snapshots().len(), 2);
            assert_eq!(s.parts.iter().count(), 1);
            assert!(s.rotor_head().is_none() && disk.parts.is_empty());
            assert_eq!(s.parts.get(r.key).unwrap().support(), Some(SUPPORT));
            assert_eq!(s.voxels.occupied_voxels(), 1);
            assert_eq!((r.powered, r.target_rpm), (false, 15));
            near(r.angle, 0.);
            near(r.rpm, 0.);
            near(r.power_w, 0.);
            near(r.energy_j, 0.);
            let [u, v, n] = orientation
                .axes()
                .map(|a| DVec3::from_array(a.map(f64::from)));
            let grip = SUPPORT.as_dvec3() + DVec3::splat(0.5) + n;
            let center = (grip + (u + v + n) * 0.5) * CELL;
            vector(disk.pose.point(HUB * CELL), s.pose.point(center));
            for (local, mounted) in [(DVec3::X, u), (DVec3::Y, v), (DVec3::Z, n)] {
                vector(disk.pose.rotation * local, s.pose.rotation * mounted);
            }
            vector(disk.linear, VELOCITY);
            vector(disk.angular, DVec3::ZERO);
            for x in 1..=2 {
                for y in 1..=2 {
                    assert!(!disk.voxels.symbol_at(IVec3::new(x, y, 0)).is_air());
                    assert!(disk.voxels.symbol_at(IVec3::new(x, y, 1)).is_air());
                }
            }
            orientation = orientation.rotate();
        }
        orientation = orientation.cycle_base();
    }
}

#[test]
fn disconnecting_power_preserves_the_turn_and_velocity_without_drawing_energy() {
    let (mut world, r) = mounted();
    let accepted = world.step_commands([drive(r, true, 15)]).unwrap();
    accepted.accepted[0].as_ref().unwrap();
    let first = rotor(&world, r.base);
    assert!(first.powered && first.rpm > 0. && first.rpm <= 15. + 1e-8);
    assert!(first.power_w > 0.);
    near(first.energy_j, first.power_w * DT);
    world.advance_before(world.next_tick() + 120).unwrap();
    let running = rotor(&world, r.base);
    near(running.rpm, 15.);
    let disk = world.snapshot(r.head).unwrap();
    let off = world.step_commands([drive(r, false, -30)]).unwrap();
    off.accepted[0].as_ref().unwrap();
    let omega = TAU * 15. / 60.;
    for tick in 1..=120 {
        if tick > 1 {
            world.step([]).unwrap();
        }
        let coast = rotor(&world, r.base);
        assert_eq!((coast.powered, coast.target_rpm), (false, -30));
        near(coast.rpm, 15.);
        near(coast.energy_j, running.energy_j);
        near(coast.power_w, 0.);
        let now = world.snapshot(r.head).unwrap();
        vector(now.angular, DVec3::Z * omega);
        vector(now.linear, VELOCITY);
        let t = f64::from(tick) * DT;
        let angle = omega * t;
        vector(
            now.pose.point(HUB * CELL),
            disk.pose.point(HUB * CELL) + t * VELOCITY,
        );
        vector(
            now.pose.rotation * DVec3::X,
            DQuat::from_rotation_z(angle) * (disk.pose.rotation * DVec3::X),
        );
        near((coast.angle - running.angle - angle).cos(), 1.);
    }
    world.step_commands([drive(r, true, -30)]).unwrap().accepted[0]
        .as_ref()
        .unwrap();
    world.advance_before(world.next_tick() + 180).unwrap();
    let reverse = rotor(&world, r.base);
    near(reverse.rpm, -30.);
    assert!(reverse.energy_j > running.energy_j);
}

fn dismantle(r: RotorState) -> StructureCommand {
    StructureCommand {
        target: r.base,
        action: Action::Dismantle,
        voxels: vec![],
        remove: vec![r.key],
        install: vec![],
    }
}

fn build(target: SpatialId, cells: impl IntoIterator<Item = IVec3>) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: cells
            .into_iter()
            .map(|cell| isleward_logic::placement::Change {
                cell,
                before: Symbol::AIR,
                after: Symbol::cube(7),
            })
            .collect(),
        remove: vec![],
        install: vec![],
    }
}

fn rejected(world: &mut LogicWorld, order: StructureCommand) {
    let due = world.next_tick() + order.action.duration();
    let accepted = world.step_commands([order.into()]).unwrap();
    if let Ok(receipt) = &accepted.accepted[0] {
        let tx = receipt.transaction.unwrap();
        world.advance_before(due).unwrap();
        let report = world.step([]).unwrap();
        assert!(
            matches!(report.outcomes.as_slice(), [Outcome::Rejected(id, _)] if *id == tx),
            "{:?}",
            report.outcomes
        );
    }
}

fn run(world: &mut LogicWorld, r: RotorState, rpm: i16, ticks: u64) -> RotorState {
    let end = world.next_tick() + ticks;
    world.step_commands([drive(r, true, rpm)]).unwrap().accepted[0]
        .as_ref()
        .unwrap();
    world.advance_before(end).unwrap();
    let state = rotor(world, r.base);
    assert_eq!((state.key, state.head), (r.key, r.head));
    near(state.rpm, f64::from(rpm));
    state
}

#[test]
fn building_off_axis_uses_the_turning_grid_and_transmits_voxel_and_part_weights_once() {
    let (mut world, r) = mounted();
    run(&mut world, r, 15, 30);
    let stationary = run(&mut world, r, 0, 120);
    assert!((2. * stationary.angle).sin().abs() > 0.1);
    let initial = world.snapshot(r.head).unwrap();
    let pad = [
        IVec3::new(1, 1, 1),
        IVec3::new(1, 2, 1),
        IVec3::new(2, 1, 1),
        IVec3::new(2, 2, 1),
    ];
    commit(&mut world, build(r.head, pad));
    let after_pad = rotor(&world, r.base);
    let weight = 4. * 1000. * CELL.powi(3) * 9.81;
    near(after_pad.load_n - stationary.load_n, weight);
    let fixture = Placement::new(
        PartType::native(PartId::Cargo),
        pad[0] + IVec3::Z,
        Orientation::default(),
    )
    .supported_by(pad[0]);
    commit(
        &mut world,
        StructureCommand {
            install: vec![fixture],
            ..build(r.head, [])
        },
    );
    let final_state = rotor(&world, r.base);
    assert_eq!((final_state.key, final_state.head), (r.key, r.head));
    near(final_state.load_n - stationary.load_n, weight + 40. * 9.81);
    near(final_state.angle, stationary.angle);
    let disk = world.snapshot(r.head).unwrap();
    assert_eq!(disk.parts.iter().count(), 1);
    let cargo = disk.parts.iter().next().unwrap();
    assert_eq!(cargo.kind().name(), "workshop:part/cargo");
    assert_eq!(cargo.support(), Some(pad[0]));
    assert!(disk.rotor(cargo.key()).is_none());
    assert_eq!(world.snapshot(r.base).unwrap().parts.iter().count(), 1);
    assert_eq!(world.snapshots().len(), 2);
    for cell in pad {
        assert!(initial.voxels.symbol_at(cell).is_air());
        assert_eq!(disk.voxels.symbol_at(cell), Symbol::cube(7));
        let point = (cell.as_dvec3() + DVec3::splat(0.5)) * CELL;
        vector(
            disk.pose.point(point),
            initial.pose.point(point) + VELOCITY * ((disk.tick - initial.tick) as f64 * DT),
        );
    }
}

#[test]
fn a_second_motor_uses_its_parents_rotating_frame_and_an_independent_key() {
    let (mut world, first) = mounted();
    let support = IVec3::new(1, 1, 0);
    commit(
        &mut world,
        install(first.head, support, Orientation::default()),
    );
    let second = rotor(&world, first.head);
    assert_ne!(first.key, second.key);
    assert_eq!(world.snapshots().len(), 3);
    let report = world
        .step_commands([drive(first, true, 15), drive(second, true, -10)])
        .unwrap();
    assert!(report.accepted.iter().all(Result::is_ok));
    world.advance_before(world.next_tick() + 120).unwrap();
    let a = rotor(&world, first.base);
    let b = rotor(&world, second.base);
    near(a.rpm, 15.);
    near(b.rpm, -10.);
    let lower = world.snapshot(first.head).unwrap();
    let upper = world.snapshot(second.head).unwrap();
    vector(lower.angular, DVec3::Z * (TAU * 15. / 60.));
    vector(upper.angular, DVec3::Z * (TAU * 5. / 60.));
    vector(
        upper.pose.point(HUB * CELL),
        lower.pose.point((HUB + DVec3::Z * 2.) * CELL),
    );
    vector(
        upper.pose.rotation * DVec3::X,
        lower.pose.rotation * (DQuat::from_rotation_z(b.angle) * DVec3::X),
    );
    assert_eq!(lower.rotor_head().unwrap().key, a.key);
    assert!(lower.rotor(a.key).is_none() && upper.rotor(b.key).is_none());
}

#[test]
fn detaching_an_eccentric_voxel_preserves_its_grid_and_inherits_the_point_velocity() {
    let (mut world, r) = mounted();
    let cell = IVec3::new(2, 1, 1);
    commit(&mut world, build(r.head, [cell]));
    run(&mut world, r, 15, 120);
    let order = dismantle(r);
    let due = world.next_tick() + order.action.duration();
    let accepted = world.step_commands([order.into()]).unwrap();
    let tx = accepted.accepted[0].as_ref().unwrap().transaction.unwrap();
    world.advance_before(due).unwrap();
    let before = world.snapshot(r.head).unwrap();
    assert_eq!(before.rotor_head().unwrap().key, r.key);
    let local = (cell.as_dvec3() + DVec3::splat(0.5)) * CELL;
    let point = before.pose.point(local);
    let omega = DVec3::Z * (TAU * 15. / 60.);
    let expected =
        VELOCITY + omega.cross(point - before.pose.point(HUB * CELL)) - DVec3::Z * (9.81 * DT);
    let done = world.step([]).unwrap();
    assert!(matches!(done.outcomes.as_slice(), [Outcome::Committed(id, _)] if *id == tx));
    let released = world.snapshot(r.head).unwrap();
    assert!(released.rotor_head().is_none());
    assert!(world.snapshot(r.base).unwrap().rotor(r.key).is_none());
    assert_eq!(world.snapshots().len(), 2);
    assert_eq!(released.voxels.occupied_voxels(), 1);
    assert_eq!(released.voxels.symbol_at(cell), Symbol::cube(7));
    near(released.free_mass.unwrap(), 1000. * CELL.powi(3));
    vector(released.linear, expected);
    vector(released.angular, omega);
    vector(released.pose.point(local), point + expected * DT);
    assert!(world.step_commands([drive(r, true, -10)]).unwrap().accepted[0].is_err());
    let next = world.snapshot(r.head).unwrap();
    vector(next.linear, expected - DVec3::Z * (9.81 * DT));
    vector(next.angular, omega);
}

#[test]
fn protected_disk_and_reinstalled_motor_reject_forged_or_stale_edits() {
    let (mut world, old) = mounted();
    let disk = world.snapshot(old.head).unwrap();
    let cell = IVec3::new(1, 1, 0);
    let material = disk.voxels.symbol_at(cell);
    assert!(!material.is_air());
    rejected(
        &mut world,
        StructureCommand {
            action: Action::Dismantle,
            voxels: vec![isleward_logic::placement::Change {
                cell,
                before: material,
                after: Symbol::AIR,
            }],
            ..build(old.head, [])
        },
    );
    let unchanged = world.snapshot(old.head).unwrap();
    assert_eq!(unchanged.voxels.symbol_at(cell), material);
    assert!(!unchanged.reserved(cell));
    assert_eq!(unchanged.structure_revision, disk.structure_revision);
    commit(&mut world, dismantle(old));
    assert_eq!(world.snapshots().len(), 1);
    assert!(world.snapshot(old.head).is_none());
    assert!(world.part_ref(old.base, old.key).is_none());
    commit(
        &mut world,
        install(old.base, SUPPORT, Orientation::default()),
    );
    let fresh = rotor(&world, old.base);
    assert_ne!(fresh.key, old.key);
    assert_ne!(fresh.head, old.head);
    let forged = RotorState {
        base: fresh.head,
        ..fresh
    };
    for command in [
        drive(old, true, 30),
        drive(forged, true, 30),
        drive(fresh, true, 31),
        drive(fresh, true, -31),
    ] {
        assert!(world.step_commands([command]).unwrap().accepted[0].is_err());
        let off = rotor(&world, fresh.base);
        assert_eq!((off.powered, off.target_rpm), (false, 15));
        near(off.rpm, 0.);
        near(off.energy_j, 0.);
    }
}

#[test]
fn an_obstacle_only_in_the_rotating_layer_rejects_the_whole_installation() {
    let (mut world, base) = island();
    let mut obstacle = VoxelModel::empty();
    let mut edit = obstacle.begin_edit();
    let blocked = SUPPORT + 2 * IVec3::Z;
    edit.set(blocked, Symbol::cube(7)).unwrap();
    edit.publish();
    let initial = world.snapshot(base).unwrap();
    let other = world.spawn(obstacle, initial.pose).unwrap();
    world.enable_island(other, blocked, VELOCITY).unwrap();
    rejected(&mut world, install(base, SUPPORT, Orientation::default()));
    let after = world.snapshot(base).unwrap();
    assert_eq!(world.snapshots().len(), 2);
    assert_eq!(after.structure_revision, initial.structure_revision);
    assert!(after.parts.is_empty() && after.part_candidate.is_none());
    assert!(!after.reserved(SUPPORT + IVec3::Z));
    assert_eq!(
        world.snapshot(other).unwrap().voxels.symbol_at(blocked),
        Symbol::cube(7)
    );
}

fn slab(size: IVec3) -> VoxelModel {
    let mut m = VoxelModel::empty();
    let mut e = m.begin_edit();
    for x in 0..size.x {
        for y in 0..size.y {
            for z in 0..size.z {
                e.set(IVec3::new(x, y, z), Symbol::cube(7)).unwrap();
            }
        }
    }
    e.publish();
    m
}

fn deck() -> (LogicWorld, SpatialId) {
    let mut w = LogicWorld::default();
    let id = w.spawn(slab(IVec3::new(32, 8, 1)), Pose::IDENTITY).unwrap();
    w.enable_island(id, IVec3::ZERO, DVec3::ZERO).unwrap();
    (w, id)
}

fn drop_box(w: &mut LogicWorld, at: DVec3, speed: DVec3) -> SpatialId {
    let pose = Pose {
        translation: at,
        ..Pose::IDENTITY
    };
    w.spawn_rigid(slab(IVec3::new(2, 2, 2)), pose, speed)
        .unwrap()
}

#[test]
fn cargo_on_the_same_island_sleeps_exactly_as_without_the_motor() {
    let (mut plain, _) = deck();
    let (mut machine, island) = deck();
    let load = |w: &mut LogicWorld| {
        [1., 3., 5.].map(|z| drop_box(w, DVec3::new(26., 3., z) * CELL, DVec3::ZERO))
    };
    let a = load(&mut plain);
    let b = load(&mut machine);
    for w in [&mut plain, &mut machine] {
        w.advance_before(30).unwrap();
    }
    for i in a {
        assert!(plain.snapshot(i).unwrap().sleeping);
    }
    commit(
        &mut machine,
        install(island, IVec3::new(3, 3, 0), Orientation::default()),
    );
    let r = rotor(&machine, island);
    plain.advance_before(machine.next_tick()).unwrap();
    for t in 0..120 {
        if t == 30 {
            for w in [&mut plain, &mut machine] {
                drop_box(w, DVec3::new(26., 3., 14.) * CELL, -DVec3::Z * 2.);
            }
        }
        machine
            .step_commands((t == 0).then_some(drive(r, true, 30)))
            .unwrap();
        plain.step([]).unwrap();
        for (left, right) in a.into_iter().zip(b) {
            let expected = plain.snapshot(left).unwrap();
            let actual = machine.snapshot(right).unwrap();
            assert_eq!(
                actual.sleeping, expected.sleeping,
                "tick {t}, body {right:?}"
            );
            assert_eq!(actual.pose, expected.pose);
            assert_eq!(actual.angular, expected.angular);
            assert_eq!(actual.linear, expected.linear);
        }
    }
    near(rotor(&machine, island).rpm, 30.);
}

#[test]
fn a_fast_loose_box_hits_the_head_and_transmits_the_whole_impulse_once() {
    let (mut w, island) = deck();
    commit(
        &mut w,
        install(island, IVec3::new(3, 3, 0), Orientation::default()),
    );
    let r = rotor(&w, island);
    let id = drop_box(&mut w, DVec3::new(3., 3., 7.) * CELL, -DVec3::Z * 80.);
    let kg = 1000. * (2. * CELL).powi(3);
    for tick in 0..8 {
        w.step([]).unwrap();
        let hit = w.snapshot(id).unwrap();
        vector(hit.pose.translation, DVec3::splat(3. * CELL));
        vector(hit.linear, DVec3::ZERO);
        vector(hit.angular, DVec3::ZERO);
        let extra = (rotor(&w, island).load_n - r.load_n) * DT;
        near(extra, kg * (9.81 * DT + if tick == 0 { 80. } else { 0. }));
    }
}
