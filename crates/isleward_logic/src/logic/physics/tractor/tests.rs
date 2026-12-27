use super::*;

mod locking;

const BOX: DVec3 = DVec3::new(0., 3., 0.);

fn solid(lo: IVec3, hi: IVec3) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(lo, hi, Symbol::cube(31)).unwrap();
    edit.publish();
    model
}

fn fixture(speed: DVec3, feet: DVec3) -> (LogicWorld, SpatialId, SpatialId) {
    let mut w = LogicWorld::default();
    let deck = w
        .spawn(
            solid(IVec3::new(-40, -40, -1), IVec3::new(39, 79, -1)),
            Pose::IDENTITY,
        )
        .unwrap();
    w.enable_island(deck, IVec3::NEG_Z, speed).unwrap();
    let id = w
        .spawn_rigid(
            solid(IVec3::new(-2, -2, 0), IVec3::new(1, 1, 3)),
            Pose {
                translation: BOX,
                ..Pose::IDENTITY
            },
            speed,
        )
        .unwrap();
    w.spawn_player(feet).unwrap();
    step(&mut w, 8);
    (w, deck, id)
}

fn step(w: &mut LogicWorld, ticks: u64) {
    w.advance_before(w.next_tick() + ticks).unwrap();
}

fn ray(w: &LogicWorld, target: SpatialId) -> TractorInput {
    let state = w.snapshot(target).unwrap();
    let point = state.pose.point(DVec3::new(0.12, -0.25, 0.25));
    TractorInput::Grab {
        target,
        revision: state.structure_revision,
        direction: (point - w.player().unwrap().eye()).normalize(),
    }
}

fn aim(w: &mut LogicWorld, direction: DVec3, distance: f64, turn: DQuat) {
    w.tractor(TractorInput::Aim {
        direction,
        distance,
        turn,
    });
}

#[test]
fn an_offset_grip_tracks_the_reticle_on_both_decks_then_drops_with_momentum() {
    for v in [DVec3::ZERO, DVec3::new(0.75, 0.25, 0.)] {
        let (mut w, deck, id) = fixture(v, DVec3::ZERO);
        if v == DVec3::ZERO {
            assert!(!w.snapshot(id).unwrap().sleeping);
            w.advance_before(35).unwrap();
        }
        assert!(w.snapshot(id).unwrap().sleeping);
        w.tractor(ray(&w, id));
        step(&mut w, 1);
        let grab = w.snapshot(id).unwrap().grip.unwrap();
        assert!(
            grab.local_point
                .abs_diff_eq(DVec3::new(0.12, -0.25, 0.25), 1e-6)
        );
        let turn = DQuat::from_rotation_z(1.2);
        aim(&mut w, DVec3::Y, 2., turn);
        step(&mut w, 1);
        let first = w.snapshot(id).unwrap();
        assert!(!first.sleeping && first.linear.z > 0.);
        assert!(first.pose.translation.z < 0.1 && first.angular.z > 0.);
        step(&mut w, 85);
        let last = w.snapshot(id).unwrap();
        let anchor = last.pose.point(grab.local_point);
        assert!(
            anchor.abs_diff_eq(w.player().unwrap().eye() + DVec3::Y * 2., 1e-5),
            "{anchor:?}"
        );
        assert!(last.pose.rotation.angle_between(turn) < 1e-5);
        assert!(
            last.linear.abs_diff_eq(v, 1e-5),
            "deck={v:?} velocity={:?} spin={:?} anchor={anchor:?}",
            last.linear,
            last.angular
        );
        aim(&mut w, DVec3::Y, 4., turn);
        step(&mut w, 6);
        let speed = w.snapshot(id).unwrap().linear;
        assert!(speed.y > v.y + 1.);
        w.tractor(TractorInput::Release);
        step(&mut w, 1);
        let dropped = w.snapshot(id).unwrap();
        assert_eq!(dropped.grip, None);
        assert!(
            dropped
                .linear
                .abs_diff_eq(speed - DVec3::Z * 9.81 * DT, 1e-8)
        );
        assert_eq!(w.snapshot(deck).unwrap().linear, v);
    }
}

#[test]
fn a_stationary_grip_keeps_only_its_own_pile_awake_until_release() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let [cargo, other] = [0.5 * DVec3::Z, 2. * DVec3::X].map(|offset| {
        w.spawn_rigid(
            solid(IVec3::new(-2, -2, 0), IVec3::new(1, 1, 3)),
            Pose {
                translation: BOX + offset,
                ..Pose::IDENTITY
            },
            DVec3::ZERO,
        )
        .unwrap()
    });
    step(&mut w, 35);
    let original = w.snapshot(id).unwrap();
    assert!(original.sleeping && w.snapshot(cargo).unwrap().sleeping);
    assert!(w.snapshot(other).unwrap().sleeping && w.physics.balanced);

    w.tractor(ray(&w, id));
    for _ in 0..60 {
        step(&mut w, 1);
        let held = w.snapshot(id).unwrap();
        assert!(held.grip.is_some() && !held.sleeping && !w.physics.balanced);
        assert!(held.pose.translation.distance(original.pose.translation) < 1e-10);
        assert!(!w.snapshot(cargo).unwrap().sleeping);
        assert!(w.snapshot(other).unwrap().sleeping);
    }
    w.tractor(TractorInput::Release);
    for n in 1..=35 {
        step(&mut w, 1);
        let released = w.snapshot(id).unwrap();
        assert!(released.grip.is_none() && w.snapshot(other).unwrap().sleeping);
        assert_eq!(released.sleeping, w.snapshot(cargo).unwrap().sleeping);
        if n < 30 {
            assert!(!released.sleeping, "n={n}");
        }
    }
    assert!(w.snapshot(id).unwrap().sleeping && w.physics.balanced);
}

#[test]
fn one_launch_survives_button_up_and_cannot_be_replayed() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let shot = TractorInput::Launch {
        direction: DVec3::Z,
    };
    w.tractor(ray(&w, id));
    w.tractor(shot);
    w.tractor(TractorInput::Release);
    step(&mut w, 1);
    let s = w.snapshot(id).unwrap();
    assert!(s.grip.is_none());
    assert!((s.linear.z - (THROW_SPEED - 9.81 * DT)).abs() < 1e-8);
    w.tractor(shot);
    step(&mut w, 1);
    assert!((w.snapshot(id).unwrap().linear.z - s.linear.z + 9.81 * DT).abs() < 1e-8);
}

#[test]
fn launch_consumes_only_the_current_lock_not_a_later_press_in_the_same_tick() {
    let (mut w, _, first) = fixture(DVec3::ZERO, DVec3::ZERO);
    let second = w
        .spawn_rigid(
            solid(IVec3::new(-2, -2, 0), IVec3::new(1, 1, 3)),
            Pose {
                translation: BOX + 2. * DVec3::X,
                ..Pose::IDENTITY
            },
            DVec3::ZERO,
        )
        .unwrap();
    w.tractor(ray(&w, first));
    w.tractor(TractorInput::Launch {
        direction: DVec3::Z,
    });
    w.tractor(TractorInput::Release);
    w.tractor(ray(&w, second));
    step(&mut w, 1);
    assert!(w.snapshot(first).unwrap().linear.z > 15.);
    assert!(w.snapshot(first).unwrap().grip.is_none());
    assert!(w.snapshot(second).unwrap().grip.is_some());
}

#[test]
fn a_fallen_platform_can_be_lifted_by_its_new_identity() {
    let mut w = LogicWorld::default();
    let mut model = solid(IVec3::new(-8, -8, -1), IVec3::new(8, 32, -1));
    let pillar = IVec3::new(0, 24, 0);
    let mut edit = model.begin_edit();
    edit.set(pillar, Symbol::cube(31)).unwrap();
    edit.fill(
        IVec3::new(-3, 21, 1),
        IVec3::new(3, 27, 2),
        Symbol::cube(31),
    )
    .unwrap();
    edit.publish();
    let deck = w.spawn(model, Pose::IDENTITY).unwrap();
    w.enable_island(deck, IVec3::NEG_Z, DVec3::ZERO).unwrap();
    w.spawn_player(DVec3::ZERO).unwrap();
    let toward = (BOX + 0.18 * DVec3::Z - w.player().unwrap().eye()).normalize();
    let input = TractorInput::Grab {
        target: deck,
        revision: 0,
        direction: toward,
    };
    w.tractor(input);
    let cut = EditCommand {
        target: deck,
        action: Action::Dismantle,
        material: Symbol::cube(31),
        cells: vec![pillar],
    };
    assert_eq!(w.step([cut]).unwrap().accepted, [Ok(1)]);
    step(&mut w, 100);
    let (target, hit) = w
        .pick(w.player().unwrap().eye(), toward, Grip::REACH)
        .unwrap();
    let s = w.snapshot(target).unwrap();
    assert!(s.sleeping && s.family == deck && s.id != deck);
    w.tractor(input);
    step(&mut w, 1);
    assert!(w.snapshots().iter().all(|s| s.grip.is_none()));
    w.tractor(TractorInput::Grab {
        target,
        revision: s.structure_revision,
        direction: toward,
    });
    aim(&mut w, DVec3::Y, 3., DQuat::IDENTITY);
    step(&mut w, 100);
    let moved = w.snapshot(target).unwrap();
    let local = moved.grip.unwrap().local_point;
    assert!(
        s.pose
            .point(local)
            .abs_diff_eq(w.player().unwrap().eye() + toward * hit.distance, 1e-6)
    );
    assert!(
        moved
            .pose
            .point(local)
            .abs_diff_eq(w.player().unwrap().eye() + 3. * DVec3::Y, 1e-5)
    );
    assert_eq!(w.snapshot(deck).unwrap().pose, Pose::IDENTITY);
}

#[test]
fn heavy_load_hits_force_torque_and_impulse_limits_instead_of_teleporting() {
    let mut w = LogicWorld::default();
    let id = w
        .spawn_rigid(
            solid(IVec3::splat(-12), IVec3::splat(11)),
            Pose {
                translation: BOX,
                ..Pose::IDENTITY
            },
            DVec3::ZERO,
        )
        .unwrap();
    w.spawn_player(DVec3::ZERO).unwrap();
    w.tractor(ray(&w, id));
    aim(&mut w, DVec3::Z, 6., DQuat::from_rotation_z(1.));
    step(&mut w, 1);
    let s = w.snapshot(id).unwrap();
    let mass = s.free_mass.unwrap();
    assert_eq!(mass, 27_000.);
    assert!((s.linear.length() * mass - DRIVE.max_force * DT).abs() < 1e-6);
    assert!((s.angular.length() * mass * 1.5 - DRIVE.max_torque * DT).abs() < 1e-6);
    w.tractor(TractorInput::Launch {
        direction: DVec3::Y,
    });
    step(&mut w, 1);
    let launched = w.snapshot(id).unwrap();
    assert!(((launched.linear - s.linear) * mass).abs_diff_eq(THROW_IMPULSE * DVec3::Y, 1e-6));
}

#[test]
fn no_grab_through_terrain_or_of_support_prescribed_or_stale_entities() {
    let (mut w, deck, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let (foreign, _, other) = fixture(DVec3::ZERO, DVec3::ZERO);
    let bad = [
        ray(&foreign, other),
        TractorInput::Grab {
            target: deck,
            revision: 0,
            direction: DVec3::NEG_Z,
        },
        TractorInput::Grab {
            target: id,
            revision: 1,
            direction: (BOX - w.player().unwrap().eye()).normalize(),
        },
        TractorInput::Grab {
            target: id,
            revision: 0,
            direction: DVec3::NAN,
        },
    ];
    for input in bad {
        w.tractor(input);
        step(&mut w, 1);
        assert!(w.snapshots().iter().all(|s| s.grip.is_none()));
    }
    w.tractor(ray(&w, id));
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().grip.is_some());
    let screen = w
        .spawn(
            solid(IVec3::new(-6, 10, 0), IVec3::new(6, 10, 20)),
            Pose::IDENTITY,
        )
        .unwrap();
    w.enable_island(screen, IVec3::new(0, 10, 0), DVec3::ZERO)
        .unwrap();
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().grip.is_none());
    w.tractor(ray(&w, id));
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().grip.is_none());
    let (mut w, _, id) = fixture(DVec3::ZERO, BOX + DVec3::Z * 0.5);
    assert_eq!(w.player().unwrap().support.unwrap().body, id.get());
    w.tractor(TractorInput::Grab {
        target: id,
        revision: 0,
        direction: DVec3::NEG_Z,
    });
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().grip.is_none());
}

#[test]
fn a_thin_wall_stops_dragging_and_launching_without_teleporting() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let wall = w
        .spawn(
            solid(IVec3::new(-30, 32, 0), IVec3::new(30, 32, 35)),
            Pose::IDENTITY,
        )
        .unwrap();
    w.enable_island(wall, IVec3::new(0, 32, 0), DVec3::ZERO)
        .unwrap();
    w.tractor(ray(&w, id));
    aim(&mut w, DVec3::Y, 8., DQuat::IDENTITY);
    for _ in 0..45 {
        step(&mut w, 1);
        let s = w.snapshot(id).unwrap();
        assert!(s.grip.is_some());
        assert!(s.pose.translation.y <= 3.75001, "{:?}", s.pose);
    }
    assert!(w.snapshot(id).unwrap().pose.translation.y > 3.74);
    w.tractor(TractorInput::Launch {
        direction: DVec3::Y,
    });
    step(&mut w, 1);
    assert!(w.snapshot(id).unwrap().pose.translation.y <= 3.75001);
}

#[test]
fn splitting_a_captured_structure_invalidates_the_old_grip_before_launch() {
    let (mut w, _, id) = fixture(DVec3::ZERO, DVec3::ZERO);
    let input = ray(&w, id);
    w.tractor(input);
    let cut = EditCommand {
        target: id,
        action: Action::Dismantle,
        material: Symbol::cube(31),
        cells: (-2..2)
            .flat_map(|y| (0..4).map(move |z| IVec3::new(0, y, z)))
            .collect(),
    };
    let report = w.step([cut]).unwrap();
    assert_eq!(report.accepted[0], Ok(16));
    w.advance_before(report.tick + Action::Dismantle.duration())
        .unwrap();
    assert!(w.snapshot(id).unwrap().grip.is_some());
    w.tractor(TractorInput::Launch {
        direction: DVec3::Z,
    });
    assert_eq!(w.step([]).unwrap().committed, 16);
    assert_eq!(w.snapshots().len(), 3);
    assert!(
        w.snapshots()
            .iter()
            .all(|s| s.grip.is_none() && s.linear.z.abs() < 1e-5)
    );
    w.tractor(input);
    step(&mut w, 1);
    assert!(w.snapshots().iter().all(|s| s.grip.is_none()));
}

#[cfg(feature = "test-support")]
#[test]
fn a_saturated_grip_spreads_only_available_lift_over_gravity_substeps() {
    for substeps in [1, 2, 4, 7] {
        let (mut w, _, _) = fixture(DVec3::ZERO, DVec3::ZERO);
        w.set_small_steps(SmallStepConfig {
            substeps,
            ..SmallStepConfig::default()
        })
        .unwrap();
        let start = BOX + 3. * DVec3::Z;
        let id = w
            .spawn_rigid(
                solid(IVec3::splat(-12), IVec3::splat(11)),
                Pose {
                    translation: start,
                    ..Pose::IDENTITY
                },
                DVec3::ZERO,
            )
            .unwrap();
        w.tractor(ray(&w, id));
        step(&mut w, 1);
        let held = w.snapshot(id).unwrap();
        assert!(held.grip.is_some());
        let gravity = DVec3::NEG_Z * 9.81;
        let acceleration = gravity + DVec3::Z * (DRIVE.max_force / held.free_mass.unwrap());
        assert!(acceleration.z < 0.);
        let n = substeps as f64;
        let end = start + acceleration * DT * DT * (n + 1.) / (2. * n);
        assert!(held.pose.translation.abs_diff_eq(end, 1e-10));
        assert!(held.linear.abs_diff_eq(acceleration * DT, 1e-10));
        assert_eq!(w.physics.projection.body(id).unwrap().gravity, gravity);
        w.tractor(TractorInput::Release);
        step(&mut w, 1);
        let released = w.snapshot(id).unwrap();
        assert!(
            released
                .linear
                .abs_diff_eq(held.linear + gravity * DT, 1e-10)
        );
    }
}
