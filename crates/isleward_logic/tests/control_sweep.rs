use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{Control, EditCommand, Grip, LogicWorld, SpatialId, TractorInput, WorkshopControl},
    placement::Action,
};
use isleward_physics::{CELL, DT, Pose};
use voxel::{Symbol, VoxelModel};

#[path = "../../../src/scenes/forest.rs"]
pub mod forest;
#[path = "../../../src/scenes/yard.rs"]
pub mod yard;

const G: f64 = 9.81;
const JUMP: f64 = 4.7;
const THROW: f64 = 16.;

fn frames() -> [(Pose, DVec3); 3] {
    [
        (Pose::IDENTITY, DVec3::ZERO),
        (
            Pose {
                translation: DVec3::new(37., -19., 11.),
                rotation: DQuat::from_rotation_z(0.713),
            },
            DVec3::new(0.75, 0.25, 0.375),
        ),
        (
            Pose {
                translation: DVec3::new(-21., 42., -7.),
                rotation: DQuat::from_rotation_z(-2.21),
            },
            DVec3::new(-0.375, -0.5, -0.25),
        ),
    ]
}

fn solid(lo: IVec3, hi: IVec3) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(lo, hi, Symbol::cube(31)).unwrap();
    edit.publish();
    model
}

fn deck() -> VoxelModel {
    solid(IVec3::new(-24, -24, -1), IVec3::new(23, 95, -1))
}

fn scene(model: VoxelModel, pose: Pose, v: DVec3, feet: DVec3) -> (LogicWorld, SpatialId) {
    let mut w = LogicWorld::default();
    let id = w.spawn(model, pose).unwrap();
    w.enable_island(id, IVec3::NEG_Z, v).unwrap();
    w.spawn_player(pose.point(feet)).unwrap();
    (w, id)
}

fn step(w: &mut LogicWorld, n: u64) {
    w.advance_before(w.next_tick() + n).unwrap();
}

fn jump(w: &mut LogicWorld, pressed: bool) {
    w.workshop_control(WorkshopControl {
        movement: Control {
            jump: pressed,
            ..Control::default()
        },
        jump_held: false,
        descend: false,
    });
}

#[test]
fn idle_jump_and_landing_remain_in_the_translating_deck_frame() {
    for (pose, v) in frames() {
        let local = DVec3::new(0.75, -0.375, 0.);
        let (mut w, deck) = scene(deck(), pose, v, local);
        let mut max_position = 0_f64;
        let mut max_speed = 0_f64;
        for tick in -89..=120 {
            jump(&mut w, tick == 1);
            w.step([]).unwrap();
            let actor = w.player().unwrap();
            let base = w.snapshot(deck).unwrap();
            let airborne = (1..=56).contains(&tick);
            let t = if airborne { tick as f64 * DT } else { 0. };
            let z = t * (JUMP - 0.5 * G * (t + DT));
            let vz = if airborne { JUMP - G * t } else { 0. };
            let position = actor.feet.distance(base.pose.point(local) + z * DVec3::Z);
            let speed = actor.velocity.distance(v + vz * DVec3::Z);
            assert_eq!(
                actor.support.map(|s| s.body),
                (!airborne).then_some(deck.get()),
                "v={v:?} tick={tick} {actor:?}"
            );
            assert!(
                !actor.flying() && position < 1e-5 && speed < 1e-8,
                "v={v:?} tick={tick} position={position} speed={speed} {actor:?}"
            );
            max_position = max_position.max(position);
            max_speed = max_speed.max(speed);
        }
        println!("jump v={v:?} max_position={max_position:e} max_speed={max_speed:e}");
    }
}

#[test]
fn jump_from_supported_crates_matches_the_deck_trajectory() {
    for (pose, v) in frames() {
        for (layers, x) in [(0, 0.), (1, 0.), (1, 0.375), (2, 0.)] {
            let feet = DVec3::new(x, 0., 0.75 * f64::from(layers));
            let (mut w, base) = scene(deck(), pose, v, feet);
            let mut top = base;
            for layer in 0..layers {
                let translation = pose.point(DVec3::Z * (0.75 * f64::from(layer)));
                top = w
                    .spawn_rigid(
                        yard::practice_crate().unwrap(),
                        Pose {
                            translation,
                            ..pose
                        },
                        v,
                    )
                    .unwrap();
            }
            jump(&mut w, false);
            step(&mut w, 60);
            assert_eq!(w.player().unwrap().support.map(|s| s.body), Some(top.get()));
            let start = w
                .snapshot(base)
                .unwrap()
                .pose
                .local(w.player().unwrap().feet);
            assert!(start.distance(feet) < 1e-5);
            for tick in 1..=57 {
                jump(&mut w, tick == 1);
                w.step([]).unwrap();
                let player = w.player().unwrap();
                let t = f64::from(tick) * DT;
                let z = t * (JUMP - 0.5 * G * (t + DT));
                let expected = w.snapshot(base).unwrap().pose.point(start) + z.max(0.) * DVec3::Z;
                let vz = if z > 0. { JUMP - G * t } else { 0. };
                assert_eq!(
                    player.support.map(|s| s.body),
                    (z <= 0.).then_some(top.get()),
                    "layers={layers} x={x} v={v:?} tick={tick}"
                );
                assert!(
                    player.feet.distance(expected) < 1e-8
                        && player.velocity.distance(v + vz * DVec3::Z) < 1e-8,
                    "layers={layers} x={x} v={v:?} tick={tick} {player:?}"
                );
            }
        }
    }
}

#[test]
fn dismantle_tick_revalidates_the_players_actual_footing() {
    let post = |x| (0..12).map(move |z| IVec3::new(x, 0, z));
    let mut model = deck();
    let mut edit = model.begin_edit();
    for cell in post(0).chain(post(14)) {
        edit.set(cell, Symbol::cube(31)).unwrap();
    }
    edit.publish();
    let mut failures = Vec::new();
    for (pose, v) in frames() {
        for cut in [0, 14] {
            for offset in [-1, 0, 1] {
                let local = DVec3::new(0.5, 0.5, 12.) * CELL;
                let (mut w, deck) = scene(model.clone(), pose, v, local);
                jump(&mut w, false);
                let r = w
                    .step([EditCommand {
                        target: deck,
                        action: Action::Dismantle,
                        material: Symbol::cube(31),
                        cells: post(cut).collect(),
                    }])
                    .unwrap();
                assert_eq!(r.accepted, [Ok(12)]);
                w.advance_before(r.tick + Action::Dismantle.duration() - 1)
                    .unwrap();
                assert_eq!(w.player().unwrap().support.unwrap().body, deck.get());
                let mut max_error = 0_f64;
                let mut first_side = None;
                let mut peak_side_speed = 0_f64;
                for tick in -1..=9 {
                    jump(&mut w, tick == offset);
                    let r = w.step([]).unwrap();
                    assert_eq!(r.committed, if tick == 0 { 12 } else { 0 });
                    let actor = w.player().unwrap();
                    let base = w.snapshot(deck).unwrap();
                    assert_eq!(base.structure_revision, u64::from(tick >= 0));
                    if tick == 0 {
                        verify_remaining_voxels(&w, deck, 14 - cut);
                    }
                    assert!((base.pose.local(actor.feet) - local).truncate().length() < 1e-5);
                    let launched = tick >= offset && (cut != 0 || offset < 0);
                    let falling = cut == 0 && tick >= 0 && !launched;
                    let expected = if launched {
                        JUMP - G * DT * f64::from(tick - offset + 1)
                    } else if falling {
                        -G * DT * f64::from(tick + 1)
                    } else {
                        0.
                    };
                    let error = actor.velocity.distance(v + expected * DVec3::Z);
                    assert_eq!(
                        actor.support.map(|s| s.body),
                        (!(launched || falling)).then_some(deck.get()),
                        "v={v:?} cut={cut} offset={offset} tick={tick} {actor:?}"
                    );
                    assert!(
                        error < 1e-8 && !actor.flying(),
                        "v={v:?} cut={cut} offset={offset} tick={tick} expected={expected} {actor:?}"
                    );
                    max_error = max_error.max(error);
                }
                for tick in 10..=74 {
                    w.step([]).unwrap();
                    let actor = w.player().unwrap();
                    let base = w.snapshot(deck).unwrap();
                    assert_eq!(base.structure_revision, 1);
                    assert_eq!(base.linear, v);
                    assert_eq!(base.angular, DVec3::ZERO);
                    assert_eq!(base.pose.rotation, pose.rotation);
                    let feet = base.pose.local(actor.feet);
                    let relative = pose.rotation.conjugate() * (actor.velocity - v);
                    let side_speed = relative.truncate().length();
                    peak_side_speed = peak_side_speed.max(side_speed);
                    if !((feet - local).truncate().length() < 1e-5 && side_speed < 1e-8) {
                        first_side.get_or_insert((tick, feet, relative, actor.support));
                    }
                }
                verify_remaining_voxels(&w, deck, 14 - cut);
                let actor = w.player().unwrap();
                let expected = if cut == 0 { local.with_z(0.) } else { local };
                let drift = w
                    .snapshot(deck)
                    .unwrap()
                    .pose
                    .local(actor.feet)
                    .distance(expected);
                assert_eq!(actor.support.unwrap().body, deck.get());
                if !(drift < 1e-5 && actor.velocity.distance(v) < 1e-8 && first_side.is_none()) {
                    failures.push((v, cut, offset, drift, first_side));
                }
                println!(
                    "dismantle v={v:?} cut={cut} offset={offset} max_speed_error={max_error:e} landing_drift={drift:e} peak_side_speed={peak_side_speed:e}"
                );
            }
        }
    }
    assert!(failures.is_empty(), "landing failures: {failures:?}");
}

fn verify_remaining_voxels(w: &LogicWorld, deck: SpatialId, standing_post: i32) {
    assert_eq!(w.snapshots().len(), 1);
    let mut floor = 0;
    let mut post = 0;
    w.snapshot(deck)
        .unwrap()
        .visit_occupied_voxels(|cell, material| {
            assert_eq!(material, Symbol::cube(31));
            if cell.z == -1 {
                assert!((-24..24).contains(&cell.x) && (-24..96).contains(&cell.y));
                floor += 1;
            } else {
                assert!(
                    cell.x == standing_post && cell.y == 0 && (0..12).contains(&cell.z),
                    "{cell:?}"
                );
                post += 1;
            }
        });
    assert_eq!((floor, post), (48 * 120, 12));
}

#[test]
fn straight_drops_onto_a_flat_deck_do_not_receive_a_sideways_impulse() {
    let mut failures = Vec::new();
    for (pose, v) in frames() {
        for (x, y) in [(6., 6.), (0.5, 6.), (6., 0.5), (-0.5, -0.5), (0.5, 0.5)] {
            let local = DVec3::new(x, y, 12.) * CELL;
            let (mut w, deck) = scene(deck(), pose, v, local);
            jump(&mut w, false);
            let mut max_drift = 0_f64;
            let mut max_speed = 0_f64;
            let mut first_hit = None;
            for tick in 1..=75 {
                w.step([]).unwrap();
                let actor = w.player().unwrap();
                let feet = w.snapshot(deck).unwrap().pose.local(actor.feet);
                let drift = (feet - local).truncate().length();
                let lateral = (actor.velocity - v).truncate().length();
                assert!(drift.is_finite() && lateral.is_finite());
                max_drift = max_drift.max(drift);
                max_speed = max_speed.max(lateral);
                if let Some(s) = actor.support {
                    assert_eq!(s.body, deck.get());
                    first_hit.get_or_insert((tick, feet, actor.velocity - v, s.normal));
                }
            }
            let actor = w.player().unwrap();
            assert_eq!(actor.support.unwrap().body, deck.get());
            let impact = first_hit.unwrap();
            println!(
                "drop v={v:?} cells=({x},{y}) hit={} max_drift={max_drift:e} max_side_speed={max_speed:e}",
                impact.0
            );
            if !(impact.0 == 33 && max_drift < 1e-5 && max_speed < 1e-8) {
                failures.push((v, x, y, impact));
            }
        }
    }
    assert!(failures.is_empty(), "drop failures: {failures:?}");
}

#[test]
fn real_exposed_edges_still_deflect_a_falling_player_outward() {
    for (pose, v) in frames() {
        for outward in [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y] {
            let floor = solid(IVec3::new(-24, -24, -1), IVec3::new(23, 23, -1));
            let feet = (24.5 * outward + 12. * DVec3::Z) * CELL;
            let (mut w, deck) = scene(floor, pose, v, feet);
            jump(&mut w, false);
            step(&mut w, 32);
            assert!(w.player().unwrap().support.is_none());
            let before = w
                .snapshot(deck)
                .unwrap()
                .pose
                .local(w.player().unwrap().feet);
            assert!((before - feet).truncate().length() < 1e-5);
            w.step([]).unwrap();
            let actor = w.player().unwrap();
            let local = pose.rotation.conjugate() * (actor.velocity - v);
            let speed = local.dot(outward);
            let tangent = local.dot(outward.cross(DVec3::Z)).abs();
            assert!(
                speed > 1. && tangent < 1e-8,
                "v={v:?} outward={outward:?} local={local:?} {actor:?}"
            );
            println!("ledge v={v:?} outward={outward:?} speed={speed} tangent={tangent:e}");
        }
    }
}

fn cube(w: &mut LogicWorld, rotation: DQuat, v: DVec3, range: f64) -> SpatialId {
    let translation = w.player().unwrap().eye() + rotation * (DVec3::Y * (range + 0.25));
    w.spawn_rigid(
        solid(IVec3::splat(-2), IVec3::splat(1)),
        Pose {
            translation,
            rotation,
        },
        v,
    )
    .unwrap()
}

fn grab(w: &mut LogicWorld, target: SpatialId, direction: DVec3) {
    let revision = w.snapshot(target).unwrap().structure_revision;
    w.tractor(TractorInput::Grab {
        target,
        revision,
        direction,
    });
}

fn launch(w: &mut LogicWorld, direction: DVec3) {
    w.tractor(TractorInput::Launch { direction });
}

#[test]
fn an_immediate_launch_requires_a_live_grab_within_reach() {
    for (pose, v) in frames() {
        for (delta, release) in [(-0.001, false), (-0.001, true), (0.001, false)] {
            let mut w = LogicWorld::default();
            w.spawn_player(pose.translation).unwrap();
            let id = cube(&mut w, pose.rotation, v, Grip::REACH + delta);
            let dir = pose.rotation * DVec3::Y;
            let hit = w
                .snapshot(id)
                .unwrap()
                .pick(w.player().unwrap().eye(), dir, Grip::REACH + 1.)
                .unwrap();
            assert!((hit.distance - Grip::REACH - delta).abs() < 1e-8);
            grab(&mut w, id, dir);
            if release {
                w.tractor(TractorInput::Release);
            }
            launch(&mut w, dir);
            w.step([]).unwrap();
            let s = w.snapshot(id).unwrap();
            let expected = if delta < 0. && !release {
                v + THROW * dir
            } else {
                v
            };
            let error = s.linear.distance(expected);
            assert!(
                s.grip.is_none() && error < 1e-8,
                "v={v:?} delta={delta} release={release} error={error}"
            );
            println!("reach v={v:?} delta={delta} release={release} launch_error={error:e}");
        }
    }
}

#[test]
fn off_center_grip_turns_in_world_space_and_launch_is_consumed_once() {
    for (pose, v) in frames() {
        for sign in [-1., 1.] {
            let (mut w, _) = scene(deck(), pose, v, DVec3::ZERO);
            step(&mut w, 8);
            let target = cube(&mut w, pose.rotation, v, 3.);
            let eye = w.player().unwrap().eye();
            let local = DVec3::new(0.12 * sign, -0.25, 0.09);
            let point = w.snapshot(target).unwrap().pose.point(local);
            grab(&mut w, target, point - eye);
            let direction = pose.rotation * DVec3::new(0.2 * sign, 1., 0.15).normalize();
            let turn = DQuat::from_rotation_z(sign * 1.2) * DQuat::from_rotation_x(-0.49);
            w.tractor(TractorInput::Aim {
                direction,
                distance: 2.,
                turn,
            });
            step(&mut w, 86);
            let held = w.snapshot(target).unwrap();
            let grip = held.grip.unwrap();
            assert!(grip.local_point.distance(local) < 1e-6);
            let error = held
                .pose
                .point(local)
                .distance(w.player().unwrap().eye() + 2. * direction);
            let angle = held.pose.rotation.angle_between(turn * pose.rotation);
            let drift = held.linear.distance(v);
            assert!(
                error < 1e-5 && angle < 1e-5 && drift < 1e-5,
                "v={v:?} sign={sign} error={error} angle={angle} drift={drift}"
            );
            let shot = pose.rotation * DVec3::new(0., 4., 3.);
            launch(&mut w, shot);
            launch(&mut w, -shot);
            w.tractor(TractorInput::Release);
            let mut max_error = 0_f64;
            for tick in 1..=6 {
                w.step([]).unwrap();
                let s = w.snapshot(target).unwrap();
                let expected =
                    held.linear + THROW * shot.normalize() - DVec3::Z * (G * DT * f64::from(tick));
                let delta = s.linear.distance(expected);
                assert!(
                    s.grip.is_none() && delta < 1e-8,
                    "v={v:?} sign={sign} tick={tick} delta={delta}"
                );
                max_error = max_error.max(delta);
            }
            println!(
                "grip v={v:?} sign={sign} anchor_error={error:e} angle={angle:e} drift={drift:e} launch_error={max_error:e}"
            );
        }
    }
}

#[test]
fn a_one_cell_wall_blocks_both_sustained_drive_and_the_shot() {
    for (pose, v) in frames() {
        for blocked in [false, true] {
            let (mut w, deck) = scene(deck(), pose, v, DVec3::ZERO);
            let x = if blocked { -8 } else { 8 };
            let anchor = IVec3::new(x, 32, 0);
            let wall = w
                .spawn(solid(anchor, anchor + IVec3::new(15, 0, 31)), pose)
                .unwrap();
            w.enable_island(wall, anchor, v).unwrap();
            let id = cube(&mut w, pose.rotation, v, 3.);
            let dir = pose.rotation * DVec3::Y;
            grab(&mut w, id, dir);
            w.tractor(TractorInput::Aim {
                direction: dir,
                distance: 8.,
                turn: DQuat::IDENTITY,
            });
            let mut farthest = 0_f64;
            for tick in 1..=51 {
                if tick == 46 {
                    launch(&mut w, dir);
                }
                w.step([]).unwrap();
                let s = w.snapshot(id).unwrap();
                let plane = w.snapshot(wall).unwrap().pose;
                let center = plane.local(s.pose.translation);
                let extent = 0.25 * (s.pose.rotation.conjugate() * dir).abs().element_sum();
                let front = center.y + extent;
                farthest = farthest.max(front);
                assert_eq!(
                    s.grip.is_some(),
                    tick <= 45,
                    "v={v:?} blocked={blocked} tick={tick}"
                );
                assert!(
                    !blocked || front <= 4.00001,
                    "v={v:?} tick={tick} front={front} center={center:?}"
                );
                if tick == 45 {
                    assert!(
                        front > if blocked { 3.99 } else { 8. },
                        "v={v:?} blocked={blocked} front={front}"
                    );
                }
            }
            assert!(blocked || farthest > 9.5);
            assert_eq!(w.snapshot(deck).unwrap().linear, v);
            println!("wall v={v:?} blocked={blocked} farthest={farthest:.12}");
        }
    }
}

#[test]
fn nearer_body_revokes_a_lock_and_cannot_redirect_a_queued_shot() {
    for (pose, v) in frames() {
        for regrab in [None, Some(false), Some(true)] {
            let (mut w, _) = scene(deck(), pose, v, DVec3::ZERO);
            let far = cube(&mut w, pose.rotation, v, 3.);
            let dir = pose.rotation * DVec3::Y;
            grab(&mut w, far, dir);
            step(&mut w, 8);
            let before = w.snapshot(far).unwrap();
            assert!(before.grip.is_some());
            let near = cube(&mut w, pose.rotation, v, 1.5);
            assert_eq!(
                isleward_logic::logic::pick::pick_scene(
                    &w.snapshots(),
                    w.player().unwrap().eye(),
                    dir,
                    Grip::REACH
                )
                .unwrap()
                .0
                .id,
                near
            );
            if let Some(choose_near) = regrab {
                grab(&mut w, if choose_near { near } else { far }, dir);
            }
            launch(&mut w, DVec3::Z);
            w.step([]).unwrap();
            let shot = if regrab == Some(true) { THROW } else { 0. };
            let expected = v + (shot - G * DT) * DVec3::Z;
            let near_error = w.snapshot(near).unwrap().linear.distance(expected);
            assert!(
                near_error < 1e-8,
                "v={v:?} regrab={regrab:?} near_error={near_error}"
            );
            assert!(w.despawn(near));
            launch(&mut w, DVec3::Z);
            w.step([]).unwrap();
            let s = w.snapshot(far).unwrap();
            let far_error = s.linear.distance(before.linear - 2. * G * DT * DVec3::Z);
            assert!(
                s.grip.is_none() && far_error < 1e-8,
                "v={v:?} regrab={regrab:?} far_error={far_error}"
            );
            grab(&mut w, far, dir);
            w.step([]).unwrap();
            assert!(w.snapshot(far).unwrap().grip.is_some());
            println!(
                "occlusion v={v:?} regrab={regrab:?} near_error={near_error:e} far_error={far_error:e}"
            );
        }
    }
}
