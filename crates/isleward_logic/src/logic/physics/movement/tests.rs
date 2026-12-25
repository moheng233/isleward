use super::*;

const STILL: WorkshopControl = WorkshopControl {
    movement: Control {
        direction: DVec3::ZERO,
        run: false,
        jump: false,
    },
    jump_held: false,
    descend: false,
};
const TAP: WorkshopControl = WorkshopControl {
    movement: Control {
        jump: true,
        ..STILL.movement
    },
    ..STILL
};
const WALK: WorkshopControl = WorkshopControl {
    movement: Control {
        direction: DVec3::X,
        ..STILL.movement
    },
    ..STILL
};

fn world(feet: DVec3, velocity: DVec3, wall: bool) -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let anchor = IVec3::new(-1, 0, -1);
    edit.fill(
        IVec3::new(-32, -8, -1),
        IVec3::new(-1, 8, -1),
        Symbol::cube(7),
    )
    .unwrap();
    if wall {
        edit.fill(IVec3::new(0, -2, -1), IVec3::new(5, 2, 23), Symbol::cube(7))
            .unwrap();
    }
    edit.publish();
    let id = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(id, anchor, velocity).unwrap();
    world.spawn_player(feet).unwrap();
    (world, id)
}

fn tick(w: &mut LogicWorld, input: WorkshopControl) -> Character {
    w.workshop_control(input);
    w.step([]).unwrap();
    w.player().unwrap()
}

#[test]
fn first_press_jumps_immediately_and_tap_window_expires_after_fifteen_ticks() {
    for gap in [15, 16] {
        let (mut w, _) = world(-DVec3::X, DVec3::ZERO, false);
        assert!(tick(&mut w, STILL).support.is_some());
        let launch = tick(&mut w, TAP);
        assert!((launch.velocity.z - (4.7 - 9.81 * DT)).abs() < 1e-9);
        for _ in 1..gap {
            tick(&mut w, STILL);
        }
        let before = w.player().unwrap();
        let player = tick(&mut w, TAP);
        assert_eq!(player.flying(), gap == 15);
        if gap == 15 {
            assert_eq!(player.velocity, DVec3::ZERO);
            assert_eq!(player.eye(), before.eye());
            assert!(player.support.is_none());
        } else {
            assert!(player.velocity.z < before.velocity.z);
        }
    }
}

#[test]
fn held_jump_repeats_only_on_landing_and_air_input_approaches_target() {
    let (mut w, _) = world(-DVec3::X, DVec3::ZERO, false);
    tick(&mut w, STILL);
    tick(
        &mut w,
        WorkshopControl {
            jump_held: true,
            ..TAP
        },
    );
    let p = tick(
        &mut w,
        WorkshopControl {
            jump_held: true,
            ..WALK
        },
    );
    assert!((p.velocity.x - 12. * DT).abs() < 1e-10);
    for _ in 0..65 {
        let was_supported = w.player().unwrap().support.is_some();
        let player = tick(
            &mut w,
            WorkshopControl {
                jump_held: true,
                ..STILL
            },
        );
        assert!(!player.flying());
        if was_supported {
            assert!(player.velocity.z > 4.);
            return;
        }
        assert!(player.velocity.z < 4.3);
    }
    panic!("did not reach the second jump");
}

#[test]
fn buffered_jump_requires_a_real_landing_within_six_ticks() {
    for duration in [6, 7] {
        let height = 0.5 * 9.81 * (duration as f64 * DT).powi(2);
        let (mut w, _) = world(DVec3::new(-1., 0., height), DVec3::ZERO, false);
        for n in 0..duration {
            let p = tick(&mut w, if n == 0 { TAP } else { STILL });
            assert!(p.velocity.z <= 1e-8);
            assert_eq!(p.support.is_some(), n + 1 == duration);
        }
        assert_eq!(tick(&mut w, STILL).velocity.z > 4., duration == 6);
    }
}

fn leave_platform() -> (LogicWorld, SpatialId) {
    let (mut w, id) = world(-DVec3::X, DVec3::Y, false);
    assert!(tick(&mut w, STILL).support.is_some());
    for _ in 0..40 {
        if tick(&mut w, WALK).support.is_none() {
            return (w, id);
        }
    }
    panic!("did not leave platform");
}

#[test]
fn coyote_is_one_shot_lasts_five_ticks_and_requires_the_original_platform() {
    for delay in [1, 5, 6] {
        let (mut w, id) = leave_platform();
        for _ in 1..delay {
            tick(&mut w, STILL);
        }
        let player = tick(&mut w, TAP);
        assert_eq!(
            player.velocity.z > 4.,
            delay <= 5,
            "tick {delay}: {player:?}"
        );
        assert!((player.velocity.y - 1.).abs() < 1e-9);
        assert!(player.support.is_none());
        assert_eq!(w.physics.projection.body(id).unwrap().linear, DVec3::Y);
        let next = tick(
            &mut w,
            WorkshopControl {
                jump_held: true,
                ..STILL
            },
        );
        assert!(next.velocity.z < player.velocity.z);
    }
    let (mut w, id) = leave_platform();
    assert!(w.despawn(id));
    assert!(tick(&mut w, TAP).velocity.z <= 0.);
    let (mut w, _) = leave_platform();
    assert!(
        tick(
            &mut w,
            WorkshopControl {
                jump_held: true,
                ..STILL
            }
        )
        .velocity
        .z < 0.
    );
}

#[test]
fn an_active_stride_during_a_support_cut_does_not_grant_a_jump() {
    let mut w = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for z in [0, 13] {
        edit.fill(IVec3::new(0, 0, z), IVec3::new(12, 12, z), Symbol::cube(7))
            .unwrap();
    }
    let post: Vec<_> = (1..13).map(|z| IVec3::new(6, 6, z)).collect();
    for &cell in &post {
        edit.set(cell, Symbol::cube(7)).unwrap();
    }
    edit.publish();
    let parent = w.spawn(model, Pose::IDENTITY).unwrap();
    w.enable_island(parent, IVec3::ZERO, DVec3::ZERO).unwrap();
    w.spawn_player(DVec3::new(6.5, 6.5, 14.) * CELL).unwrap();
    w.workshop_control(STILL);
    let result = w
        .step([EditCommand {
            target: parent,
            action: Action::Dismantle,
            material: Symbol::cube(7),
            cells: post,
        }])
        .unwrap();
    w.advance_before(result.tick + Action::Dismantle.duration())
        .unwrap();
    assert_eq!(w.player().unwrap().support.unwrap().body, parent.get());
    assert!(tick(&mut w, WALK).support.is_none());
    let p = tick(&mut w, TAP);
    assert!(p.support.is_none() && p.velocity.z < 0.);
    assert_eq!(w.snapshots().len(), 2);
}

#[test]
fn flight_keeps_the_actor_and_blocks_exits_inside_solids_without_trapping_it() {
    let (mut w, id) = world(DVec3::new(-1., 0., 0.5), DVec3::ZERO, true);
    tick(&mut w, TAP);
    assert!(tick(&mut w, TAP).flying());
    for _ in 0..24 {
        tick(&mut w, WALK);
    }
    assert!(w.physics.projection.overlaps_player(&w.player().unwrap()));
    tick(&mut w, TAP);
    let blocked = tick(&mut w, TAP);
    assert!(blocked.flying() && blocked.flight_blocked());
    assert_eq!(w.snapshot(id).unwrap().player.unwrap().eye(), blocked.eye());
    for _ in 0..24 {
        tick(
            &mut w,
            WorkshopControl {
                movement: Control {
                    direction: -DVec3::X,
                    ..STILL.movement
                },
                ..STILL
            },
        );
    }
    assert!(!w.physics.projection.overlaps_player(&w.player().unwrap()));
    let before = tick(&mut w, TAP);
    let p = tick(
        &mut w,
        WorkshopControl {
            jump_held: true,
            ..TAP
        },
    );
    assert!(!p.flying() && !p.flight_blocked());
    assert!(
        p.feet
            .abs_diff_eq(before.feet - DVec3::Z * 9.81 * DT * DT, 1e-10)
    );
    for _ in 0..30 {
        let p = tick(
            &mut w,
            WorkshopControl {
                jump_held: true,
                ..STILL
            },
        );
        assert!(p.velocity.z < 1e-8);
    }
    assert!(w.player().unwrap().support.is_some());
}

#[test]
fn releasing_input_preserves_hover_and_resets_taps_and_buffered_jump() {
    let (mut w, _) = world(DVec3::new(-1., 0., 0.01), DVec3::ZERO, false);
    tick(&mut w, TAP);
    w.release_workshop_control();
    for _ in 0..5 {
        assert!(tick(&mut w, STILL).velocity.z <= 1e-8);
    }
    assert!(!tick(&mut w, TAP).flying());
    let fly = tick(
        &mut w,
        WorkshopControl {
            jump_held: true,
            ..TAP
        },
    );
    assert!(fly.flying());
    assert_eq!(fly.velocity.z, 3.5);
    let next = tick(
        &mut w,
        WorkshopControl {
            movement: Control {
                run: true,
                ..STILL.movement
            },
            descend: true,
            ..STILL
        },
    );
    assert_eq!(next.velocity.z, -10.);
    w.release_workshop_control();
    w.step([]).unwrap();
    let hover = w.player().unwrap();
    assert!(hover.flying());
    assert_eq!(hover.eye(), next.eye());
    assert_eq!(hover.velocity, DVec3::ZERO);
}
