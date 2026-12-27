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

#[path = "rotor/pendulum.rs"]
mod pendulum;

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
fn the_bearing_does_not_brake_its_own_disk() {
    for orientation in voxel::Face::ALL
        .into_iter()
        .flat_map(|base| voxel::Spin::ALL.map(|spin| Orientation { base, spin }))
    {
        let (mut world, base) = island();
        commit(&mut world, install(base, SUPPORT, orientation));
        let axis = rotor(&world, base);
        world.set_contact_debug(true);
        let mut before = 0.;
        for tick in 0..240 {
            let command = matches!(tick, 0 | 120).then_some(drive(axis, tick == 0, 15));
            let report = world.step_commands(command).unwrap();
            assert!(report.accepted.iter().all(Result::is_ok));
            let head = world.snapshot(axis.head).unwrap();
            if tick == 119 {
                before = head.rotor_head().unwrap().rpm;
            }
            let frame = head.debug_contacts().unwrap();
            assert!(
                !frame.truncated && frame.events.is_empty() && frame.final_contacts.is_empty(),
                "{orientation:?} tick {tick}: {frame:?}"
            );
        }
        let after = rotor(&world, base).rpm;
        assert!(
            before > 14.9 && (after - before).abs() < 1e-8,
            "{orientation:?} {before}->{after}"
        );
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
fn removing_an_installation_face_cannot_orphan_a_second_motor() {
    let (mut world, parent) = mounted();
    commit(
        &mut world,
        install(parent.head, IVec3::new(1, 1, 0), Orientation::default()),
    );
    let child = rotor(&world, parent.head);
    let before = world.snapshots();
    rejected(&mut world, dismantle(parent));
    let after = world.snapshots();
    assert_eq!(after.len(), 3);
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.structure_revision, b.structure_revision);
        assert_eq!(a.voxels.occupied_voxels(), b.voxels.occupied_voxels());
        assert!(b.active().next().is_none());
    }
    for r in [parent, child] {
        let current = rotor(&world, r.base);
        assert_eq!((current.key, current.head), (r.key, r.head));
        assert!(!world.snapshot(r.base).unwrap().removing(r.key));
    }
    commit(&mut world, dismantle(child));
    commit(&mut world, dismantle(parent));
    assert_eq!(world.snapshots().len(), 1);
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
    let inherited = VELOCITY + omega.cross(point - before.pose.point(HUB * CELL));
    let expected = inherited - DVec3::Z * (9.81 * DT);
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
    let fall = 9.81 * (DT / 4.).powi(2) * (1. + 2. + 3. + 4.);
    vector(
        released.pose.point(local),
        point + inherited * DT - fall * DVec3::Z,
    );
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
fn the_arm_still_hits_a_post_on_its_own_base() {
    let (mut w, base) = deck();
    commit(
        &mut w,
        install(base, IVec3::new(8, 3, 0), Orientation::default()),
    );
    let axis = rotor(&w, base);
    commit(&mut w, build(base, (1..=3).map(|z| IVec3::new(12, 6, z))));
    commit(
        &mut w,
        build(axis.head, (2..8).map(|x| IVec3::new(x, 2, 1))),
    );
    w.set_contact_debug(true);
    let mut hit = false;
    for t in 0..90 {
        let report = w
            .step_commands((t == 0).then_some(drive(axis, true, 15)))
            .unwrap();
        assert!(report.accepted.iter().all(Result::is_ok));
        let head = w.snapshot(axis.head).unwrap();
        let frame = head.debug_contacts().unwrap();
        assert!(!frame.truncated);
        for c in frame.events.iter().chain(&frame.final_contacts) {
            assert!(c.point.z >= 3. * CELL - 0.001, "{c:?}");
            hit |= c.normal_impulse > 0.;
        }
    }
    let stopped = rotor(&w, base);
    assert!(
        hit && (0.1..0.6).contains(&stopped.angle),
        "{hit}, {stopped:?}"
    );
}

#[test]
fn cargo_still_receives_friction_from_the_turning_disk() {
    let (mut w, base) = deck();
    commit(
        &mut w,
        install(base, IVec3::new(3, 3, 0), Orientation::default()),
    );
    let axis = rotor(&w, base);
    w.set_contact_debug(true);
    let cargo = drop_box(&mut w, DVec3::new(3., 3., 7.) * CELL, DVec3::ZERO);
    let mut friction = 0.;
    for t in 0..60 {
        let report = w
            .step_commands((t == 0).then_some(drive(axis, true, 15)))
            .unwrap();
        assert!(report.accepted.iter().all(Result::is_ok));
        let head = w.snapshot(axis.head).unwrap();
        let frame = head.debug_contacts().unwrap();
        assert!(!frame.truncated);
        for c in frame.events.iter().chain(&frame.final_contacts) {
            assert!(
                (c.first == cargo && c.second == axis.head)
                    || (c.second == cargo && c.first == axis.head),
                "{c:?}"
            );
            friction += c.friction_impulse.length();
        }
    }
    let payload = w.snapshot(cargo).unwrap();
    assert!(payload.pose.translation.z > 2.9 * CELL);
    assert!(
        friction > 0. && payload.angular.z > 1.,
        "{friction}, {:?}",
        payload.angular
    );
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
        w.advance_before(35).unwrap();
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

#[test]
fn loose_payloads_land_on_the_real_disk_and_remain_separate_under_drive() {
    let mut failed = Vec::new();
    for rpm in [0, 15, -30] {
        for (size, dx, yaw) in [
            (2, 0., 0.),
            (4, 0., 0.3),
            (5, 0.04, -0.5),
            (8, 0., 0.),
            (8, 0.08, 0.2),
            (12, -0.06, 0.1),
        ] {
            let (mut w, island) = deck();
            commit(
                &mut w,
                install(island, IVec3::new(3, 3, 0), Orientation::default()),
            );
            let r = rotor(&w, island);
            w.step_commands([drive(r, rpm != 0, rpm)]).unwrap().accepted[0]
                .as_ref()
                .unwrap();
            w.advance_before(w.next_tick() + 16).unwrap();
            let rotation = DQuat::from_rotation_z(yaw);
            let half = 0.5 * f64::from(size) * CELL;
            let foot = DVec3::new(4. * CELL + dx, 4. * CELL, 3. * CELL);
            let pose = Pose {
                translation: foot + DVec3::Z - rotation * DVec3::new(half, half, 0.),
                rotation,
            };
            let id = w
                .spawn_rigid(slab(IVec3::splat(size)), pose, DVec3::ZERO)
                .unwrap();
            let mass = 1000. * (half * 2.).powi(3);
            let mut peak = 0_f64;
            for tick in 1..=180 {
                let case = (rpm, size, dx, yaw, tick);
                if let Err(e) = w.step([]) {
                    failed.push((case, e));
                    break;
                }
                let s = w.snapshot(id).unwrap();
                let axis = rotor(&w, island);
                assert_eq!(axis.head, r.head);
                assert!(s.rotor_head().is_none() && s.free_mass.is_some());
                assert!(s.linear.is_finite() && s.angular.is_finite() && axis.load_n.is_finite());
                let bottom = s.pose.point(DVec3::new(half, half, 0.));
                let t = f64::from(tick);
                let fall = (1. - 0.5 * 9.81 * DT * DT * t * (t + 0.25)).max(0.);
                assert!(
                    (bottom.z - foot.z - fall).abs() <= 1e-5,
                    "{case:?} {bottom:?}"
                );
                vector(s.pose.rotation * DVec3::Z, DVec3::Z);
                if rpm == 0 || dx == 0. {
                    near(bottom.x, foot.x);
                    near(bottom.y, foot.y);
                }
                if rpm == 0 && fall == 0. {
                    vector(s.linear, DVec3::ZERO);
                    vector(s.angular, DVec3::ZERO);
                    if tick >= 29 {
                        near(axis.load_n, r.load_n + mass * 9.81);
                    }
                }
                peak = peak.max(axis.load_n);
                if tick == 180 {
                    assert!(peak > r.load_n + mass * 4. / DT, "{case:?} {peak}");
                    if rpm != 0 {
                        assert!(s.angular.z * f64::from(rpm) > 0., "{case:?}");
                    }
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn loose_boxes_striking_the_disk_obliquely_transfer_load_and_cannot_pass_through() {
    use isleward_physics::{Collider, geometry::cell_colliders, solver::overlaps};
    let mut failures = vec![];
    for rpm in [0, 15, -30] {
        for size in [2, 4, 8] {
            for (roll, pitch, x, speed) in [
                (0., 0., 0.14, 0.5),
                (0., 0.05, 0., 0.),
                (-0.18, 0.31, 0.04, 0.25),
                (0.4, 0.12, -0.05, -0.5),
            ] {
                let (mut w, base) = deck();
                commit(
                    &mut w,
                    install(base, IVec3::new(15, 3, 0), Orientation::default()),
                );
                let axis = rotor(&w, base);
                w.step_commands([drive(axis, rpm != 0, rpm)])
                    .unwrap()
                    .accepted[0]
                    .as_ref()
                    .unwrap();
                let head = w.snapshot(axis.head).unwrap();
                let surface: Vec<_> = (0..4)
                    .flat_map(|x| (0..4).map(move |y| IVec3::new(x, y, 0)))
                    .flat_map(|c| cell_colliders(c, head.voxels.symbol_at(c)))
                    .collect();
                let cargo = Collider::cuboid(DVec3::ZERO, DVec3::splat(f64::from(size) * CELL));
                let q = DQuat::from_rotation_z(0.37)
                    * DQuat::from_rotation_y(pitch)
                    * DQuat::from_rotation_x(roll);
                let p = DVec3::new(2. + x - speed * 0.27, 0.5, 1.125 + cargo.max.z * 0.5);
                let pose = Pose {
                    translation: p - q * (cargo.max * 0.5),
                    rotation: q,
                };
                let id = w
                    .spawn_rigid(slab(IVec3::splat(size)), pose, DVec3::new(speed, 0., -1.5))
                    .unwrap();
                let mut hit = false;
                for tick in 1..=180 {
                    let case = (rpm, size, roll, pitch, x, speed, tick);
                    if let Err(error) = w.step([]) {
                        failures.push((case, error));
                        break;
                    }
                    let b = w.snapshot(id).unwrap();
                    let disk = w.snapshot(axis.head).unwrap();
                    let load = disk.rotor_head().unwrap();
                    hit |= load.load_n > axis.load_n + 1.;
                    assert!(
                        b.linear.is_finite()
                            && b.angular.is_finite()
                            && b.pose.translation.is_finite()
                    );
                    assert!(
                        surface
                            .iter()
                            .all(|c| !overlaps(disk.pose, c, b.pose, &cargo)),
                        "{case:?}"
                    );
                    if tick == 180 {
                        assert!(hit, "no bearing reaction {case:?}");
                        assert!(b.free_mass.is_some() && b.rotor_head().is_none());
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn cutting_the_post_moves_the_spinning_joint_and_its_control_address_to_the_falling_fragment() {
    let mut world = LogicWorld::default();
    let base = world
        .spawn(slab(IVec3::new(1, 1, 3)), Pose::IDENTITY)
        .unwrap();
    world.enable_island(base, IVec3::ZERO, VELOCITY).unwrap();
    commit(
        &mut world,
        install(base, IVec3::Z * 2, Orientation::default()),
    );
    let old = rotor(&world, base);
    let running = run(&mut world, old, 15, 36);
    world
        .step_commands([drive(old, false, 15)])
        .unwrap()
        .accepted[0]
        .as_ref()
        .unwrap();
    let cut = StructureCommand {
        action: Action::Dismantle,
        voxels: vec![isleward_logic::placement::Change {
            cell: IVec3::Z,
            before: Symbol::cube(7),
            after: Symbol::AIR,
        }],
        ..build(base, [])
    };
    let due = world.next_tick() + cut.action.duration();
    world.step_commands([cut.into()]).unwrap().accepted[0]
        .as_ref()
        .unwrap();
    world.advance_before(due).unwrap();
    let before = world.snapshot(old.head).unwrap();
    let origin = before.pose.point(HUB * CELL);
    let omega = TAU / 4.;
    let done = world.step([]).unwrap();
    assert!(matches!(done.outcomes.as_slice(), [Outcome::Committed(..)]));
    let moved = world.snapshot(old.head).unwrap().rotor_head().unwrap();
    assert_ne!(moved.base, base);
    assert_eq!((moved.head, moved.key), (old.head, old.key));
    assert_eq!(world.snapshots().len(), 3);
    assert!(world.snapshot(base).unwrap().rotor(old.key).is_none());
    assert_eq!(before.rotor_head().unwrap().base, base);
    for t in 1..=6 {
        if t > 1 {
            let report = world.step_commands([drive(old, true, -30)]).unwrap();
            assert!(report.accepted[0].is_err());
        }
        let disk = world.snapshot(old.head).unwrap();
        let body = world.snapshot(moved.base).unwrap();
        let current = body.rotor(old.key).unwrap();
        assert_eq!(disk.rotor_head(), Some(current));
        assert!(!current.powered);
        near(current.rpm, 15.);
        near(current.power_w, 0.);
        near(current.energy_j, running.energy_j);
        near(current.load_n, 0.);
        near(body.free_mass.unwrap(), 24. + 1000. * CELL.powi(3));
        vector(body.angular, DVec3::ZERO);
        vector(disk.angular, DVec3::Z * omega);
        let k = f64::from(t);
        let fall = DVec3::Z * (9.81 * DT * k);
        vector(body.linear, VELOCITY - fall);
        vector(disk.linear, VELOCITY - fall);
        vector(
            disk.pose.point(HUB * CELL),
            origin + VELOCITY * (k * DT) - fall * (0.5 * (k + 1.) * DT),
        );
        vector(
            disk.pose.rotation * DVec3::X,
            DQuat::from_rotation_z(k * DT * omega) * (before.pose.rotation * DVec3::X),
        );
    }
    world
        .step_commands([drive(moved, true, 0)])
        .unwrap()
        .accepted[0]
        .as_ref()
        .unwrap();
    let braking = rotor(&world, moved.base);
    assert!(braking.powered && braking.rpm.abs() < 15.);
}

#[test]
fn a_horizontal_shaft_pays_for_holding_an_eccentric_mass_then_swings_freely_without_power() {
    let (mut w, base) = island();
    let side = std::iter::successors(Some(Orientation::default()), |o| Some(o.cycle_base()))
        .take(6)
        .find(|o| o.axes()[2][2] == 0)
        .unwrap();
    commit(&mut w, install(base, SUPPORT, side));
    let r = rotor(&w, base);
    let disk = w.snapshot(r.head).unwrap();
    let q = disk.pose.rotation;
    let axis = q * DVec3::Z;
    let arm = q * DVec3::new(-0.5, -0.5, 0.) * CELL;
    let weight = -DVec3::Z * (1000. * CELL.powi(3) * 9.81);
    let torque = |a: f64| axis.dot((DQuat::from_axis_angle(axis, a) * arm).cross(weight));
    assert!(torque(0.).abs() > 1.);
    run(&mut w, r, 0, 1);
    commit(&mut w, build(r.head, [IVec3::new(1, 1, 1)]));
    let held = rotor(&w, base);
    near(held.angle, 0.);
    near(held.rpm, 0.);
    near(held.power_w, 0.001 * torque(0.).powi(2));
    near(
        held.load_n,
        14. * 1200. * CELL.powi(3) * 9.81 + weight.length(),
    );
    // 4×4 正方形扣四个直角三角形，负载另加自身惯量与平行轴项。
    let inertia = CELL.powi(5) * (1200. * (128. / 3. - 4. * 17. / 6.) + 1000. * (1. / 6. + 0.5));
    let (mut omega, mut angle) = (0., 0.);
    for tick in 0..60 {
        omega += torque(angle) * DT / inertia;
        angle += omega * DT;
        w.step_commands((tick == 0).then_some(drive(r, false, 0)))
            .unwrap();
        let free = rotor(&w, base);
        near(free.angle, angle);
        near(free.rpm, omega * 60. / TAU);
        near(free.energy_j, held.energy_j);
        near(free.power_w, 0.);
        vector(w.snapshot(r.head).unwrap().angular, axis * omega);
    }
}
