use super::*;
use crate::logic::weld::{WeldCommand, WeldError, WeldFace};
use glam::DMat3;

fn rigid(
    world: &mut LogicWorld,
    cells: impl IntoIterator<Item = IVec3>,
    pose: Pose,
    linear: DVec3,
    angular: DVec3,
) -> SpatialId {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, FULL).unwrap();
    }
    edit.publish();
    let id = world.spawn_rigid(model, pose, linear).unwrap();
    let entity = world.entities.get_mut(&id).unwrap();
    entity.simulation.rigid.as_mut().unwrap().body.angular = angular;
    world.physics.publish(id, Some(entity));
    id
}

fn weld(source: &SpatialSnapshot, target: &SpatialSnapshot, turns: u8) -> WeldCommand {
    WeldCommand {
        source: WeldFace::new(source, BASE, IVec3::NEG_Z),
        target: WeldFace::new(target, BASE, IVec3::Z),
        turns,
    }
}

fn assert_coasting(start: &SpatialSnapshot, now: &SpatialSnapshot, ticks: u64) {
    assert_eq!((now.id, now.family), (start.id, start.family));
    assert_eq!(now.structure_revision, start.structure_revision);
    assert!(Arc::ptr_eq(&start.voxels, &now.voxels));
    assert!(Arc::ptr_eq(&start.parts, &now.parts));
    let old = start.bodies.body(start.id).unwrap();
    let body = now.bodies.body(now.id).unwrap();
    assert_eq!(body.mass, old.mass);
    assert_eq!((now.linear, now.angular), (start.linear, start.angular));
    let t = ticks as f64 * DT;
    let rotation = DQuat::from_scaled_axis(start.angular * t) * start.pose.rotation;
    assert!(now.pose.rotation.abs_diff_eq(rotation, 1e-12));
    assert!(body.center().distance(old.center() + start.linear * t) < 1e-12);
}

fn rotating_weld(sign: f64) -> (Pose, DVec3, DVec3, Mass) {
    let mut world = LogicWorld::default();
    let from = rigid(
        &mut world,
        [BASE, IVec3::X],
        Pose {
            translation: DVec3::X * 40.,
            ..Pose::IDENTITY
        },
        DVec3::new(-7., 4., 3.) * sign,
        DVec3::new(2., -1., 3.) * sign,
    );
    let to = rigid(
        &mut world,
        [BASE],
        Pose {
            translation: DVec3::new(2., -3., 4.),
            rotation: DQuat::from_rotation_y(0.73),
        },
        DVec3::new(1., -2., 3.),
        DVec3::new(-2., 4., 1.),
    );
    let source = world.snapshot(from).unwrap();
    let target = world.snapshot(to).unwrap();
    let command = weld(&source, &target, 1);
    let (due, orders) = accept(&mut world, [Command::Weld(command)]);
    world
        .advance_before_with(due, |r| assert!(r.outcomes.is_empty()))
        .unwrap();
    let before = world.snapshot(to).unwrap();
    assert_coasting(
        &source,
        &world.snapshot(from).unwrap(),
        Action::Place.duration(),
    );
    assert_coasting(&target, &before, Action::Place.duration());
    assert!(before.reserved(STRUT) && before.reserved(REPLACEMENT));
    let report = world.step_commands([]).unwrap();
    assert_eq!(report.tick, due);
    assert_eq!(report.outcomes, [Outcome::Committed(orders[0], 1)]);
    assert_eq!(report.committed, 2);
    let after = world.snapshot(to).unwrap();
    assert!(world.snapshot(from).is_none() && after.bodies.body(from).is_none());
    assert_eq!(after.voxels.occupied_voxels(), 3);
    let body = after.bodies.body(to).unwrap();
    let unit = 1000. * CELL.powi(3);
    let center = DVec3::new(3., 5., 7.) * (CELL / 6.);
    let inertia = DMat3::from_cols(
        DVec3::X * 11.,
        DVec3::new(0., 7., -2.),
        DVec3::new(0., -2., 7.),
    ) * (unit * CELL.powi(2) / 6.);
    assert_eq!(after.free_mass, Some(3. * unit));
    assert!(body.mass.center.distance(center) < 1e-13);
    assert!(body.mass.inertia.abs_diff_eq(inertia, 1e-13));
    assert_eq!(after.angular, before.angular);
    assert!(after.linear.distance(before.linear) > 0.1);

    // 到期报告已含一次自由积分；把各点还原到结构交接的同一瞬间。
    let rewind = DQuat::from_scaled_axis(-after.angular * DT);
    let handoff = body.center() - after.linear * DT;
    let old_center = before.pose.point(DVec3::splat(CELL / 2.));
    for cell in [BASE, STRUT, REPLACEMENT, IVec3::Y] {
        let filled = cell != IVec3::Y;
        let local = (cell.as_dvec3() + DVec3::splat(0.5)) * CELL;
        let half = DVec3::splat(CELL / 4.);
        let probe = Collider::cuboid(local - half, local + half);
        assert_eq!(after.bodies.intersects(after.pose, &probe, &[]), filled);
        assert_eq!(
            after.voxels.symbol_at(cell),
            if filled { FULL } else { Symbol::AIR }
        );
        assert!(!after.reserved(cell));
        let point = before.pose.point(local);
        let r = rewind * (after.pose.point(local) - body.center());
        let velocity = after.linear + after.angular.cross(r);
        let expected = before.linear + before.angular.cross(point - old_center);
        assert!((handoff + r).distance(point) < 1e-12, "cell={cell:?}");
        assert!(
            velocity.distance(expected) < 1e-12,
            "cell={cell:?} v={velocity:?} expected={expected:?}"
        );
    }
    (after.pose, after.linear, after.angular, body.mass)
}

#[test]
fn rotating_weld_inherits_grid_point_speeds_and_inertia_independently_of_source_motion() {
    assert_eq!(rotating_weld(1.), rotating_weld(-1.));
}

#[test]
fn only_deadline_overlap_with_the_migrating_trunk_blocks_weld_and_keeps_its_owner() {
    for entering in [true, false] {
        let mut world = LogicWorld::default();
        let from = rigid(
            &mut world,
            [BASE],
            Pose {
                translation: DVec3::X * 40.,
                ..Pose::IDENTITY
            },
            -DVec3::X,
            DVec3::ZERO,
        );
        let mut install = structure(from, vec![]);
        install.install.push(
            Placement::new(PartType::native(PartId::Oak), STRUT, Orientation::default())
                .supported_by(BASE),
        );
        let (at, _) = accept(&mut world, [install.into()]);
        assert_eq!(settle(&mut world, at).committed, 1);
        let old = world.attachments(from).unwrap().next().unwrap().0;
        let damage = Health {
            current: 37,
            limit: 100,
        };
        world.set_health(old, damage).unwrap();
        let drift = DVec3::new(1.25, 0.5, -0.75);
        let to = rigid(&mut world, [BASE], Pose::IDENTITY, drift, DVec3::ZERO);

        let trunk = world.part(old).unwrap().collision().next().unwrap();
        let center = (trunk.min + trunk.max) * 0.5 + DVec3::Z * CELL;
        let radius = (trunk.max.x - trunk.min.x + CELL) * 0.5;
        let duration = Action::Place.duration();
        let start = -radius - duration as f64 * CELL;
        let end = if entering { -radius } else { radius } + CELL / 4.;
        let blocker = rigid(
            &mut world,
            [BASE],
            Pose {
                translation: center + DVec3::X * start - DVec3::splat(CELL / 2.),
                ..Pose::IDENTITY
            },
            drift + DVec3::X * ((end - start) / (duration as f64 * DT)),
            DVec3::ZERO,
        );
        let overlaps_trunk = |world: &LogicWorld| {
            let p = world
                .snapshot(blocker)
                .unwrap()
                .pose
                .point(DVec3::splat(CELL / 2.));
            let local = world.snapshot(to).unwrap().pose.local(p);
            assert!(local.z - CELL / 2. > 2. * CELL);
            assert!((local.y - center.y).abs() < 1e-12 && (local.z - center.z).abs() < 1e-12);
            (local.x - center.x).abs() < radius
        };
        assert!(!overlaps_trunk(&world));
        let source = world.snapshot(from).unwrap();
        let target = world.snapshot(to).unwrap();
        let command = weld(&source, &target, 0);
        let (due, orders) = accept(&mut world, [Command::Weld(command)]);
        let check = world.schedule_health_check(old, due).unwrap();
        world.advance_before(due - 1).unwrap();
        assert_eq!(overlaps_trunk(&world), !entering);
        let last = world.step_commands([]).unwrap();
        assert!(last.outcomes.is_empty() && last.health_checks.is_empty());
        assert_eq!(overlaps_trunk(&world), entering);
        let src = world.snapshot(from).unwrap();
        let dst = world.snapshot(to).unwrap();
        assert_coasting(&source, &src, duration);
        assert_coasting(&target, &dst, duration);
        assert_eq!(command.source.check_source(&src), Err(WeldError::Busy));
        assert!(dst.reserved(STRUT));
        assert_eq!(dst.installing_at(TOP).unwrap().key(), old.key());

        let report = world.step_commands([]).unwrap();
        assert_eq!(report.tick, due);
        let dst = world.snapshot(to).unwrap();
        assert_eq!(dst.active().len(), 0);
        assert!(!dst.reserved(STRUT) && !dst.reserved(TOP));
        assert_eq!(world.state_counts().health_rows, 1);
        assert_eq!(world.state_counts().checks, 0);
        if entering {
            assert_eq!(report.committed, 0);
            assert_eq!(
                report.outcomes,
                [Outcome::Rejected(
                    orders[0],
                    "weld obstructed at deadline".into()
                )]
            );
            assert_eq!(report.health_checks, [(check, damage)]);
            let src = world.snapshot(from).unwrap();
            assert_coasting(&source, &src, duration + 1);
            assert_coasting(&target, &dst, duration + 1);
            assert_eq!(src.part_ref(old.key()), Some(old));
            assert_eq!(world.health(old), Ok(damage));
            assert!(dst.part_ref(old.key()).is_none());
            assert!(!src.reserved(BASE));
            command.source.check_source(&src).unwrap();
            world.advance_before(due + duration).unwrap();
            assert!(!overlaps_trunk(&world));
            let (retry, ids) = accept(&mut world, [Command::Weld(command)]);
            assert_ne!(ids[0], orders[0]);
            let retried = settle(&mut world, retry);
            assert_eq!(retried.outcomes, [Outcome::Committed(ids[0], 1)]);
            assert!(retried.health_checks.is_empty());
        } else {
            assert_eq!(report.outcomes, [Outcome::Committed(orders[0], 1)]);
            let new = dst.part_ref(old.key()).unwrap();
            let [(ticket, value)] = report.health_checks.as_slice() else {
                panic!("expected one transferred check")
            };
            assert_eq!((ticket.target(), ticket.due(), *value), (new, due, damage));
        }
        assert!(world.snapshot(from).is_none() && world.part(old).is_none());
        let new = world.part_ref(to, old.key()).unwrap();
        assert_eq!(world.part(new).unwrap().support(), Some(STRUT));
        assert_eq!(world.health(new), Ok(damage));
        assert!(world.snapshot(blocker).is_some());
    }
}
