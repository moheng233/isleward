use super::*;
use crate::part::{PartId, PartType};
use std::cell::RefCell;
use voxel::Orientation;

#[derive(Debug)]
struct Takeoff {
    member: u64,
    point: DVec3,
    initial: f64,
    response: PointResponse,
    staged: Vec<u64>,
    projected: Option<f64>,
}

thread_local! {
    static JUMP: RefCell<Vec<Takeoff>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn observe(
    ship: &Ship<LocalTree>,
    bodies: &[TreeBody],
    member: u64,
    point: DVec3,
) -> impl FnOnce(PointResponse) {
    let body = &bodies[slot(bodies, member)];
    let initial = (body.linear + body.angular.cross(point - body.center())).z;
    let staged = assembly(ship)
        .filter_map(|b| {
            let pending = &bodies[slot(bodies, b.id)];
            (pending.linear != b.linear || pending.angular != b.angular).then_some(b.id)
        })
        .collect();
    move |response| {
        JUMP.with_borrow_mut(|v| {
            v.push(Takeoff {
                member,
                point,
                initial,
                response,
                staged,
                projected: None,
            })
        });
    }
}

pub(super) fn projected(ship: &Ship<LocalTree>) {
    JUMP.with_borrow_mut(|samples| {
        if let Some(jump) = samples.last_mut()
            && jump.projected.is_none()
            && let Some(body) = assembly(ship).find(|b| b.id == jump.member)
        {
            jump.projected = Some(body.velocity_at(jump.point).z);
        }
    });
}

fn landing(fixed: bool, x: f64, speed: f64) -> (LogicWorld, RotorState) {
    JUMP.take();
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(IVec3::new(0, -12, 0), IVec3::new(3, 3, 0), Symbol::cube(7))
        .unwrap();
    edit.publish();
    let base = if fixed {
        let base = world.spawn(model, Pose::IDENTITY).unwrap();
        world
            .enable_island(base, IVec3::ZERO, DVec3::Z * speed)
            .unwrap();
        base
    } else {
        world
            .spawn_rigid(model, Pose::IDENTITY, DVec3::Z * speed)
            .unwrap()
    };
    let part = Placement::new(
        PartType::native(PartId::Rotor),
        IVec3::Z,
        Orientation::default(),
    );
    let order = StructureCommand {
        target: base,
        action: Action::Place,
        install: vec![part.supported_by(IVec3::ZERO)],
        remove: vec![],
        voxels: vec![],
    };
    let report = world.step_commands([order.into()]).unwrap();
    assert!(report.accepted[0].is_ok());
    world
        .advance_before(report.tick + Action::Place.duration())
        .unwrap();
    let pose = world.snapshot(base).unwrap().pose;
    world
        .spawn_player(pose.point(DVec3::new(x, 2., 3.) * CELL))
        .unwrap();
    world.physics.player.as_mut().unwrap().velocity.z = speed - 0.1;
    assert_eq!(world.step([]).unwrap().committed, 1);
    let rotor = *world.physics.rotors.axes.values().next().unwrap();
    assert_eq!(
        world.player().unwrap().support.unwrap().body,
        rotor.head.local
    );
    assert!(JUMP.take().is_empty());
    (world, rotor)
}

fn takeoff(world: &mut LogicWorld, rotor: RotorState, direction: DVec3, workshop: bool) -> Takeoff {
    let movement = Control {
        direction,
        jump: true,
        ..Default::default()
    };
    if workshop {
        world.workshop_control(WorkshopControl {
            movement,
            ..Default::default()
        });
    } else {
        world.control(movement);
    }
    let before = world.player().unwrap();
    let gravity = world.gravity(before.feet).z;
    assert_eq!(before.support.unwrap().body, rotor.head.local);
    world.step([]).unwrap();
    let after = world.player().unwrap();
    assert!(after.support.is_none());
    let [sample]: [Takeoff; 1] = JUMP.take().try_into().unwrap();
    assert_eq!(sample.member, rotor.head.local);
    let jump_speed = after.velocity.z - gravity * DT;
    let relative = jump_speed - sample.projected.unwrap();
    let target = if workshop { 4.7 } else { 7. };
    assert!(
        (relative - target).abs() < 1e-8,
        "{relative} {before:?} {after:?} {sample:?}"
    );
    eprintln!(
        "shaft_jump initial={} final={} relative={relative} {sample:?}",
        before.velocity.z, after.velocity.z
    );
    sample
}

#[test]
fn first_and_settled_jumps_reach_the_drive_target_after_projection() {
    for (delay, workshop, rebuilt_speed) in [
        (0, false, None),
        (60, false, None),
        (60, true, None),
        (0, false, Some(0.)),
        (0, false, Some(1.25)),
    ] {
        let (mut world, rotor) = landing(true, 2., rebuilt_speed.unwrap_or(0.));
        world.advance_before(world.next_tick() + delay).unwrap();
        assert!(JUMP.take().is_empty());
        if rebuilt_speed.is_some() {
            world.rebuild_indexes();
        }
        let player = world.player().unwrap();
        let before = world.snapshot(rotor.head).unwrap();
        let disk = before.debug_body_state().unwrap();
        let mass = disk.mass();
        let weight = mass * 9.81 * DT;
        let sample = takeoff(&mut world, rotor, DVec3::ZERO, workshop);
        let initial = rebuilt_speed.unwrap_or_else(|| {
            (before.linear + before.angular.cross(sample.point - disk.center())).z
        });
        assert_eq!(sample.initial, initial);
        assert!(sample.staged.is_empty());
        assert_eq!(sample.response.inverse_mass, 0.);
        assert_eq!(sample.response.speed, initial);
        assert_eq!(sample.projected, Some(initial));
        let relative = player.velocity.z - initial;
        let expected = ((if workshop { 4.7 } else { 7. }) - relative) * player.mass;
        let after = world.snapshot(rotor.head).unwrap();
        let axis = after.rotor_head().unwrap().load_n * DT;
        let net = (after.linear.z - rebuilt_speed.unwrap_or(before.linear.z)) * mass;
        assert!(net.abs() < 1e-8, "{net}");
        assert!(
            (axis - expected - weight - net).abs() < 1e-8,
            "{axis} {expected} {weight} {net}"
        );
        world.step([]).unwrap();
        let next = world.snapshot(rotor.head).unwrap();
        let axis = next.rotor_head().unwrap().load_n * DT;
        let net = (next.linear.z - after.linear.z) * mass;
        assert!(net.abs() < 1e-8, "{net}");
        assert!((axis - weight - net).abs() < 1e-8, "{axis} {weight} {net}");
        assert!(JUMP.take().is_empty());
    }
}

#[test]
fn free_ship_uses_other_member_traction_and_the_off_center_stride_once() {
    for (grab, stride) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut world, rotor) = landing(false, 2.75, 0.);
        if grab {
            let root = world.snapshot(rotor.base).unwrap();
            let ray =
                root.pose.point(DVec3::new(1.5, -10.5, 0.5) * CELL) - world.player().unwrap().eye();
            world.tractor(TractorInput::Grab {
                target: root.id,
                revision: root.structure_revision,
                direction: ray,
            });
            world.tractor(TractorInput::Aim {
                direction: ray,
                distance: ray.length() + 0.1,
                turn: DQuat::IDENTITY,
            });
        }
        let direction = if stride { DVec3::Y } else { DVec3::ZERO };
        let sample = takeoff(&mut world, rotor, direction, false);
        assert!(sample.response.inverse_mass > 0.);
        assert_eq!(sample.staged.contains(&rotor.base.local), grab);
        assert_eq!(world.snapshot(rotor.base).unwrap().grip.is_some(), grab);
        if stride {
            assert!(sample.staged.contains(&rotor.head.local));
        }
    }
}
