use super::*;
use crate::part::{PartId, PartType};
use voxel::{Face, Orientation, Spin};

mod coast;
mod detached;

fn install(
    world: &mut LogicWorld,
    base: SpatialId,
    support: IVec3,
    side: Orientation,
) -> RotorState {
    let normal = IVec3::from_array(side.axes()[2].map(i32::from));
    let part = Placement::new(PartType::native(PartId::Rotor), support + normal, side);
    let order = StructureCommand {
        target: base,
        action: Action::Place,
        install: vec![part.supported_by(support)],
        remove: vec![],
        voxels: vec![],
    };
    let tick = world.step_commands([order.into()]).unwrap().tick;
    world
        .advance_before(tick + Action::Place.duration())
        .unwrap();
    world.step([]).unwrap();
    let state = world.snapshot(base).unwrap();
    state
        .rotor(state.parts.iter().next().unwrap().key())
        .unwrap()
}

fn setup(side: Orientation) -> (LogicWorld, RotorState, RotorState) {
    let mut world = LogicWorld::default();
    let mut voxels = VoxelModel::empty();
    let mut edit = voxels.begin_edit();
    edit.set(IVec3::ZERO, Symbol::cube(7)).unwrap();
    edit.publish();
    let base = world.spawn(voxels, Pose::IDENTITY).unwrap();
    world.enable_island(base, IVec3::ZERO, DVec3::ZERO).unwrap();
    let parent = install(&mut world, base, IVec3::ZERO, side);
    let child = install(
        &mut world,
        parent.head,
        IVec3::new(1, 1, 0),
        Orientation::default(),
    );
    let drive = |r: RotorState, target_rpm| {
        Command::Rotor(RotorCommand {
            base: r.base,
            key: r.key,
            powered: true,
            target_rpm,
        })
    };
    world
        .step_commands([drive(parent, 15), drive(child, -10)])
        .unwrap();
    (world, parent, child)
}

#[test]
fn locking_a_free_base_keeps_the_powered_joint_live_and_does_not_pin_the_head() {
    let mut world = LogicWorld::default();
    let mut voxels = VoxelModel::empty();
    let mut edit = voxels.begin_edit();
    edit.set(IVec3::ZERO, Symbol::cube(7)).unwrap();
    edit.publish();
    let base = world.spawn_rigid(voxels, Pose::IDENTITY, DVec3::X).unwrap();
    let axis = install(&mut world, base, IVec3::ZERO, Orientation::default());
    let pose = world.snapshot(base).unwrap().pose;
    world
        .spawn_player(pose.translation + DVec3::new(0., -3., -1.6))
        .unwrap();
    let set = |world: &LogicWorld, target, locked| {
        let state = world.snapshot(target).unwrap();
        let point = state.pose.point(DVec3::splat(CELL * 0.5));
        TractorInput::SetLocked {
            target,
            revision: state.structure_revision,
            direction: point - world.player().unwrap().eye(),
            locked,
        }
    };
    world.tractor(set(&world, base, true));
    let motor = RotorCommand {
        base,
        key: axis.key,
        powered: true,
        target_rpm: 15,
    };
    world.step_commands([Command::Rotor(motor)]).unwrap();
    let head = world.snapshot(axis.head).unwrap();
    assert!(head.check_position_lock().is_err());
    world.tractor(set(&world, axis.head, true));
    world.advance_before(world.next_tick() + 30).unwrap();
    let fixed = world.snapshot(base).unwrap();
    assert!(fixed.position_locked);
    assert_eq!(
        (fixed.pose, fixed.linear, fixed.angular),
        (pose, DVec3::ZERO, DVec3::ZERO)
    );
    assert!(!world.snapshot(axis.head).unwrap().position_locked);
    let driven = fixed.rotor(axis.key).unwrap();
    assert!(driven.angle > 0. && driven.rpm > 0.);
    world.tractor(set(&world, base, false));
    world
        .step_commands([Command::Rotor(RotorCommand {
            target_rpm: 0,
            ..motor
        })])
        .unwrap();
    let free = world.snapshot(base).unwrap();
    assert!(!free.position_locked && free.angular.length() > 0.);
    assert!(free.rotor(axis.key).unwrap().rpm < driven.rpm);
}

#[test]
fn failure_records_joint_inputs_in_their_own_parent_frames() {
    let (mut world, parent, child) = setup(Orientation::default());
    let bodies: Vec<_> = world
        .physics
        .projection
        .iter()
        .map(|b| b.body.clone())
        .collect();
    let ship = &mut world.physics.shafts.ships[0];
    ship.begin(ship.stamp()).unwrap();
    ship.apply_kicks(&[(child.head.local, DVec3::ZERO, 0.5 * DVec3::Z)])
        .unwrap();
    let (_, state) = ship
        .states()
        .find(|(id, _)| *id == child.head.local)
        .unwrap();
    assert!((state.speed - world.physics.rotors.axes[&child.key].rpm * TAU / 60.).abs() > 0.1);
    let mut output = Vec::new();
    world
        .physics
        .write_failure(
            &mut output,
            Stage::Advance,
            &bodies,
            &fail(Error::UnsafeStep),
        )
        .unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(
        text.contains(&format!(
            "tick={} stage=advance_mixed error=旋转轴求解失败 UnsafeStep",
            world.next_tick()
        )),
        "{text}"
    );
    for (axis, rpm, pivot) in [(parent, 15, [1, 1, 2]), (child, -10, [2, 2, 2])] {
        let tag = format!(
            "key={:?} base={} head={}",
            axis.key, axis.base.local, axis.head.local
        );
        let line = text.lines().find(|l| l.contains(&tag)).unwrap();
        assert!(
            line.contains(&format!("powered=true target_rpm={rpm}")),
            "{line}"
        );
        assert!(
            line.contains(&format!("pivot_cell={pivot:?} axis=[0, 0, 1]")),
            "{line}"
        );
    }
    assert!(
        text.contains(&format!(
            "angle_rad={:?} speed_rad_s={:?}",
            state.angle, state.speed
        )),
        "{text}"
    );
    assert!(
        text.contains(&format!("body={} mass_kg=32.8125", child.head.local)),
        "{text}"
    );
}

#[test]
fn turning_the_disk_does_not_turn_the_reported_side_mount() {
    let (mut world, parent, _) = setup(Orientation {
        base: Face::PosY,
        spin: Spin::Deg270,
    });
    world.advance_before(world.next_tick() + 59).unwrap();
    assert!((world.physics.rotors.axes[&parent.key].angle - TAU / 4.).abs() < 1e-8);
    let mut output = Vec::new();
    world
        .physics
        .write_failure(&mut output, Stage::Advance, &[], &fail(Error::UnsafeStep))
        .unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(
        text.contains("pivot_cell=[1, -1, 1] axis=[0, -1, 0] mount_x=[1, 0, 0]"),
        "{text}"
    );
    assert!(
        text.contains("pivot_cell=[2, 2, 2] axis=[0, 0, 1] mount_x=[1, 0, 0]"),
        "{text}"
    );
    assert!(
        text.contains("head_local_m=[0.0, 0.0, 0.0]..[0.5, 0.5, 0.125]"),
        "{text}"
    );
}

#[test]
fn failure_tick_tracks_the_operation_not_the_last_published_snapshot() {
    let (world, parent, _) = setup(Orientation::default());
    let published = world.snapshot(parent.base).unwrap().tick;
    let incoming = published + 1;
    assert_eq!(world.next_tick(), incoming);
    for (stage, tick, name) in [
        (Stage::Receive(incoming), incoming, "receive"),
        (Stage::Assemble(incoming), incoming, "assemble"),
        (Stage::Project, incoming, "project_inputs"),
        (Stage::Finish, published, "project_player"),
    ] {
        let mut output = Vec::new();
        world
            .physics
            .write_failure(&mut output, stage, &[], "stale rotor assembly")
            .unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(
            text.contains(&format!(
                "tick={tick} stage={name} error=stale rotor assembly"
            )),
            "{text}"
        );
    }
}
