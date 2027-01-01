use super::*;
use crate::logic::realtime::{Publication, Realtime};
use crate::part::{PartId, PartType};
use std::time::{Duration, Instant};
use voxel::Orientation;

const SOURCE: DVec3 = DVec3::new(-7., 11., 3.);
const TARGET: DVec3 = DVec3::new(112., -36., 8.);
const GATE: DVec3 = DVec3::new(1.0625, -0.4375, 0.25);
const FLOOR: IVec3 = IVec3::new(8, -4, 1);

fn place(origin: DVec3) -> Pose {
    Pose {
        translation: origin,
        ..Pose::IDENTITY
    }
}

fn block(min: IVec3, max: IVec3) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(min, max, Symbol::cube(7)).unwrap();
    edit.publish();
    model
}

fn platform(w: &mut LogicWorld, p: DVec3, velocity: DVec3) -> SpatialId {
    let deck = block(IVec3::new(-40, -16, 1), IVec3::new(50, 16, 1));
    let id = w.spawn(deck, place(p)).unwrap();
    w.enable_island(id, IVec3::Z, velocity).unwrap();
    w.register_workshop_gate(id, GATE).unwrap();
    id
}

fn scene(start: DVec3, velocity: DVec3) -> (LogicWorld, SpatialId, SpatialId) {
    let mut w = LogicWorld::default();
    let a = platform(&mut w, SOURCE, DVec3::ZERO);
    let b = platform(&mut w, TARGET, velocity);
    w.spawn_player(SOURCE + GATE + start).unwrap();
    w.workshop_control(WorkshopControl::default());
    w.step([]).unwrap();
    assert_eq!(w.player().unwrap().support.unwrap().body, a.get());
    (w, a, b)
}

fn travel(from: SpatialId, to: SpatialId) -> Command {
    Command::Travel { from, to }
}

fn assert_landed(w: &LogicWorld, id: SpatialId) {
    let p = w.player().unwrap();
    let dest = w.snapshot(id).unwrap();
    assert_eq!(p.support.unwrap().body, id.get());
    assert!(p.support.unwrap().point.abs_diff_eq(GATE, 1e-9));
    assert!(!p.flying());
    // 角色求解在表面上方保留一微米的碰撞间隔。
    let feet = dest.pose.point(GATE) + DVec3::Z * 1e-6;
    assert!(p.feet.abs_diff_eq(feet, 1e-9), "{p:?}");
    assert!(p.velocity.abs_diff_eq(dest.linear, 1e-9), "{p:?}");
    assert!(w.snapshots().iter().all(|s| s.player == Some(p)));
}

#[test]
fn registration_requires_a_live_island_floor_and_does_not_overwrite() {
    let mut w = LogicWorld::default();
    let id = w
        .spawn(block(FLOOR, FLOOR + IVec3::X), Pose::IDENTITY)
        .unwrap();
    assert!(w.register_workshop_gate(id, GATE).is_err());
    w.enable_island(id, FLOOR, DVec3::ZERO).unwrap();
    for bad in [
        DVec3::NAN,
        GATE + DVec3::Y,
        GATE + 0.01 * DVec3::Z,
        GATE - DVec3::Z * CELL,
    ] {
        assert!(w.register_workshop_gate(id, bad).is_err());
    }
    w.register_workshop_gate(id, GATE).unwrap();
    assert!(
        w.register_workshop_gate(id, GATE + CELL * DVec3::X)
            .is_err()
    );
    assert_eq!(w.workshop_gate(id).unwrap().0, GATE);
    let to = platform(&mut w, TARGET, DVec3::ZERO);
    let result = w.step_commands([travel(id, to)]).unwrap();
    assert!(result.accepted[0].is_err());
    assert!(w.despawn(id));
    assert!(!w.physics.workshop_gates.contains_key(&id));
}

#[test]
fn only_the_grounded_player_on_the_launch_disc_can_depart() {
    let (mut w, a, b) = scene(DVec3::X * GATE_RADIUS, DVec3::ZERO);
    let mut player = w.player().unwrap();
    assert!(standing_on_gate(&player, a, SOURCE + GATE));
    assert!(!standing_on_gate(&player, b, SOURCE + GATE));
    player.feet.z += CELL;
    assert!(!standing_on_gate(&player, a, SOURCE + GATE));
    assert!(w.step_commands([travel(a, b)]).unwrap().accepted[0].is_ok());
    assert_landed(&w, b);
    for start in [DVec3::X * 4., DVec3::X * GATE_RADIUS + DVec3::Y * 0.01] {
        let (mut w, a, b) = scene(start, DVec3::ZERO);
        assert_eq!(
            w.step_commands([travel(a, b)]).unwrap().accepted[0],
            Err("请站在出发传送台上".into())
        );
    }
}

#[test]
fn travel_uses_current_platform_pose_velocity_and_same_tick_snapshots() {
    let velocity = DVec3::new(0.75, 0.25, 0.);
    let (mut w, a, b) = scene(DVec3::X * (GATE_RADIUS + 0.01), velocity);
    w.advance_before(40).unwrap();
    w.rebuild_indexes();
    assert!(w.step_commands([travel(a, b)]).unwrap().accepted[0].is_err());
    w.workshop_control(WorkshopControl {
        movement: Control {
            direction: DVec3::NEG_X,
            ..Control::default()
        },
        ..WorkshopControl::default()
    });
    w.step([]).unwrap();
    let old = w.snapshot(a).unwrap();
    let report = w
        .step_commands([travel(a, b), travel(a, b), travel(b, a)])
        .unwrap();
    assert_eq!(
        report.accepted[0],
        Ok(Acceptance {
            transaction: None,
            count: 1
        })
    );
    assert!(report.accepted[1..].iter().all(Result::is_err));
    assert_eq!(report.committed, 1);
    assert!(report.outcomes.is_empty());
    assert_eq!(w.snapshot(a).unwrap().tick, report.tick);
    assert_eq!(old.player.unwrap().support.unwrap().body, a.get());
    assert_landed(&w, b);
    w.advance_before(report.tick + 15).unwrap();
    assert_landed(&w, b);
    assert!(w.step_commands([travel(b, a)]).unwrap().accepted[0].is_ok());
    assert_landed(&w, a);
}

#[test]
fn unauthorized_or_stale_travel_preserves_actor_and_other_world_motion() {
    let (mut w, a, b) = scene(DVec3::X * (GATE_RADIUS + 0.01), DVec3::Y);
    let before = w.player().unwrap();
    let unregistered = w.spawn(block(FLOOR, FLOOR), Pose::IDENTITY).unwrap();
    let removeme = platform(&mut w, DVec3::new(320., 40., 0.), DVec3::ZERO);
    assert!(w.despawn(removeme));
    let other = platform(&mut LogicWorld::default(), TARGET, DVec3::ZERO);
    let pos = w.snapshot(b).unwrap().pose.translation;
    let report = w
        .step_commands([
            travel(a, b),
            travel(a, a),
            travel(b, a),
            travel(unregistered, b),
            travel(other, b),
            travel(removeme, b),
        ])
        .unwrap();
    assert!(report.accepted.iter().all(Result::is_err));
    assert_eq!(report.committed, 0);
    assert_eq!(w.player().unwrap().feet, before.feet);
    assert!((w.snapshot(b).unwrap().pose.translation.y - pos.y - DT).abs() < 1e-9);
    w.workshop_control(WorkshopControl {
        movement: Control {
            direction: DVec3::NEG_X,
            ..Control::default()
        },
        ..WorkshopControl::default()
    });
    w.advance_before(w.next_tick() + 10).unwrap();
    assert!(w.player().unwrap().feet.x < before.feet.x - 0.01);
    let report = w
        .step_commands([
            travel(a, unregistered),
            travel(a, other),
            travel(a, removeme),
            travel(a, b),
        ])
        .unwrap();
    assert!(report.accepted[..3].iter().all(Result::is_err));
    assert!(report.accepted[3].is_ok());
    assert_landed(&w, b);
}

#[test]
fn occupied_destination_rejects_then_retries_without_replacing_the_world() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let obstacle = w
        .spawn_rigid(
            block(IVec3::splat(-1), IVec3::ONE),
            place(TARGET + GATE + DVec3::Z),
            DVec3::ZERO,
        )
        .unwrap();
    let report = w.step_commands([travel(a, b)]).unwrap();
    assert_eq!(report.accepted[0], Err("传送落点被占用".into()));
    assert_landed(&w, a);
    assert!(w.despawn(obstacle));
    assert!(w.step_commands([travel(a, b)]).unwrap().accepted[0].is_ok());
    assert_landed(&w, b);
}

#[test]
fn landing_respects_pending_edits_and_missing_floor_even_on_the_commit_tick() {
    for (action, cell) in [
        (Action::Place, FLOOR + IVec3::Z),
        (Action::Dismantle, FLOOR),
    ] {
        let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
        let order = EditCommand {
            target: b,
            action,
            material: Symbol::cube(7),
            cells: vec![cell],
        };
        let report = w.step_commands([order.into(), travel(a, b)]).unwrap();
        assert!(report.accepted[0].is_ok(), "{:?}", report.accepted);
        assert_eq!(report.accepted[1], Err("传送落点正在施工".into()));
        w.advance_before(report.tick + action.duration()).unwrap();
        let commit = w.step_commands([travel(a, b)]).unwrap();
        assert_eq!(commit.accepted[0], Err("传送落点正在施工".into()));
        assert_eq!(commit.committed, 1);
        let blocked = w.step_commands([travel(a, b)]).unwrap();
        let why = if action == Action::Place {
            "传送落点被占用"
        } else {
            "航标脚下缺少支撑"
        };
        assert_eq!(blocked.accepted[0], Err(why.into()));
        assert_landed(&w, a);
    }
}

#[test]
fn part_installation_reserves_then_occupies_the_destination() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let cargo = Placement::new(
        PartType::native(PartId::Cargo),
        FLOOR + IVec3::Z,
        Orientation::default(),
    )
    .supported_by(FLOOR);
    let install = StructureCommand {
        target: b,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![cargo],
    };
    let report = w.step_commands([install.into(), travel(a, b)]).unwrap();
    assert!(report.accepted[0].is_ok(), "{:?}", report.accepted);
    assert_eq!(report.accepted[1], Err("传送落点正在施工".into()));
    w.advance_before(report.tick + Action::Place.duration() + 1)
        .unwrap();
    assert_eq!(w.attachments(b).unwrap().count(), 1);
    let blocked = w.step_commands([travel(a, b)]).unwrap();
    assert_eq!(blocked.accepted[0], Err("传送落点被占用".into()));
    assert_landed(&w, a);
}

#[test]
fn reservations_on_a_different_island_block_only_the_capsule() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let side = IVec3::new(3, 0, 5);
    let c = w
        .spawn(block(side, side), place(TARGET + FLOOR.as_dvec3() * CELL))
        .unwrap();
    w.enable_island(c, side, DVec3::ZERO).unwrap();
    let block = EditCommand {
        target: c,
        action: Action::Place,
        material: Symbol::cube(7),
        cells: vec![side - IVec3::X],
    };
    let other = EditCommand {
        target: b,
        action: Action::Place,
        material: Symbol::cube(7),
        cells: vec![FLOOR + IVec3::new(5, 0, 1)],
    };
    let report = w
        .step_commands([other.into(), block.into(), travel(a, b)])
        .unwrap();
    assert!(
        report.accepted[..2].iter().all(Result::is_ok),
        "{:?}",
        report.accepted
    );
    assert_eq!(report.accepted[2], Err("传送落点正在施工".into()));
    assert_landed(&w, a);
    let tx = report.accepted[1].as_ref().unwrap().transaction.unwrap();
    let retry = w
        .step_commands([Command::Cancel(tx), travel(a, b)])
        .unwrap();
    assert!(
        retry.accepted.iter().all(Result::is_ok),
        "{:?}",
        retry.accepted
    );
    assert_landed(&w, b);
    w.advance_before(report.tick + Action::Place.duration() + 1)
        .unwrap();
    assert_eq!(
        w.snapshot(b)
            .unwrap()
            .voxels
            .symbol_at(FLOOR + IVec3::new(5, 0, 1)),
        Symbol::cube(7)
    );
}

#[test]
fn jumping_and_flying_over_the_gate_cannot_launch_travel() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let jump = WorkshopControl {
        movement: Control {
            jump: true,
            ..Control::default()
        },
        ..WorkshopControl::default()
    };
    for flying in [false, true] {
        w.workshop_control(jump);
        w.step([]).unwrap();
        let p = w.player().unwrap();
        assert_eq!(p.flying(), flying);
        assert!(p.feet.distance(SOURCE + GATE) < GATE_RADIUS);
        assert_eq!(
            w.step_commands([travel(a, b)]).unwrap().accepted[0],
            Err("请站在出发传送台上".into())
        );
    }
}

#[test]
fn arrival_clears_held_controls_and_jump_buffer_but_accepts_new_input() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let tap = WorkshopControl {
        movement: Control {
            jump: true,
            direction: DVec3::X,
            run: true,
        },
        jump_held: true,
        descend: false,
    };
    w.workshop_control(tap);
    let report = w.step_commands([travel(a, b)]).unwrap();
    assert!(report.accepted[0].is_ok());
    assert_landed(&w, b);
    w.advance_before(report.tick + 4).unwrap();
    assert_landed(&w, b);
    w.workshop_control(tap);
    w.step([]).unwrap();
    assert!(!w.player().unwrap().flying());
    assert!(w.player().unwrap().velocity.z > 0.);
}

#[test]
fn active_and_pending_grabs_stay_at_departure() {
    let (mut w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let at = w.player().unwrap().eye() + DVec3::Y * 3.;
    let id = w
        .spawn_rigid(block(IVec3::splat(-1), IVec3::ONE), place(at), DVec3::ZERO)
        .unwrap();
    let grab = TractorInput::Grab {
        target: id,
        revision: w.snapshot(id).unwrap().structure_revision,
        direction: DVec3::Y,
    };
    w.tractor(grab);
    w.step([]).unwrap();
    assert!(w.snapshot(id).unwrap().grip.is_some());
    w.tractor(grab);
    assert!(w.step_commands([travel(a, b)]).unwrap().accepted[0].is_ok());
    assert_landed(&w, b);
    let cargo = w.snapshot(id).unwrap();
    assert!(cargo.grip.is_none());
    assert!(cargo.pose.translation.distance(at) < 0.1);
}

#[test]
fn realtime_publishes_each_rejection_and_success_with_a_live_player() {
    fn receive(rt: &mut Realtime<Vec<SpatialSnapshot>>) -> Publication<Vec<SpatialSnapshot>> {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(p) = rt.poll().unwrap()
                && !p.receipts.is_empty()
            {
                return p;
            }
            assert!(Instant::now() < end, "no travel receipt");
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }
    let (w, a, b) = scene(DVec3::ZERO, DVec3::ZERO);
    let mut rt = Realtime::start_scene(w);
    for (from, to, ok, at) in [
        (b, a, false, a),
        (a, b, true, b),
        (a, b, false, b),
        (b, a, true, a),
    ] {
        assert!(rt.submit(travel(from, to)).unwrap());
        let p = receive(&mut rt);
        assert_eq!(p.receipts.len(), 1);
        let receipt = &p.receipts[0];
        assert_eq!(receipt.transaction, None);
        assert_eq!(receipt.accepted.is_ok(), ok);
        if ok {
            assert_eq!(receipt.accepted, Ok(1));
        }
        assert!(
            p.snapshot
                .iter()
                .all(|s| s.tick >= receipt.tick
                    && s.player.unwrap().support.unwrap().body == at.get())
        );
    }
    for command in [travel(a, a), travel(a, b), travel(a, b)] {
        assert!(rt.submit(command).unwrap());
    }
    let mut results = Vec::new();
    while results.len() < 3 {
        let p = receive(&mut rt);
        results.extend(p.receipts.into_iter().map(|r| r.accepted.ok()));
    }
    assert_eq!(results, [None, Some(1), None]);
}
