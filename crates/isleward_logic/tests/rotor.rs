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
