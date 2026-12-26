use super::*;
use isleward_logic::material::STEEL_PANEL;
use voxel::{Face, Spin};

const ARMS: [i32; 2] = [9, 7];

fn beam(target: SpatialId, start: i32) -> StructureCommand {
    let mut order = build(
        target,
        (start..3).flat_map(|x| (1..3).map(move |y| IVec3::new(x, y, 1))),
    );
    for v in &mut order.voxels {
        v.after = Symbol::cube(STEEL_PANEL);
    }
    order
}

fn assemble(height: i32, lengths: [i32; 2]) -> (LogicWorld, [RotorState; 2]) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let steel = Symbol::cube(STEEL_PANEL);
    for x in -16..16 {
        for y in -8..1 {
            edit.set(IVec3::new(x, y, -1), steel).unwrap();
        }
    }
    for x in -2..2 {
        for z in 0..height + 2 {
            edit.set(IVec3::new(x, 0, z), steel).unwrap();
        }
    }
    edit.publish();
    let support = IVec3::new(-1, 0, height - 1);
    let base = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(base, support, DVec3::ZERO).unwrap();
    let side = Orientation {
        base: Face::PosY,
        spin: Spin::Deg270,
    };
    commit(&mut world, install(base, support, side));
    let shoulder = rotor(&world, base);
    run(&mut world, shoulder, 0, 1);
    let mount = IVec3::new(3 - lengths[0], 1, 1);
    commit(&mut world, beam(shoulder.head, mount.x));
    commit(
        &mut world,
        install(shoulder.head, mount, Orientation::default()),
    );
    let elbow = rotor(&world, shoulder.head);
    commit(&mut world, beam(elbow.head, 3 - lengths[1]));
    world.set_contact_debug(true);
    (world, [shoulder, elbow])
}

fn replay(
    height: i32,
    lengths: [i32; 2],
    sequence: &[[Option<i16>; 2]],
    period: u64,
) -> Result<(), String> {
    let (mut world, axes) = assemble(height, lengths);
    let start = world.next_tick();
    let mut touched = false;
    for i in 0..period * sequence.len() as u64 {
        let targets = sequence[(i / period) as usize];
        let commands = axes
            .into_iter()
            .zip(targets)
            .filter(|_| i.is_multiple_of(period))
            .map(|(a, t)| drive(a, t.is_some(), t.unwrap_or(15)));
        let previous = axes.map(|r| rotor(&world, r.base));
        let report = world.step_commands(commands).map_err(|e| {
            format!(
                "{height} {lengths:?} {targets:?}, tick {} (+{i}) {e}, q,w={:?}",
                start + i,
                previous.map(|r| (r.angle, r.rpm))
            )
        })?;
        assert_eq!(
            report.accepted.len(),
            if i.is_multiple_of(period) { 2 } else { 0 }
        );
        assert!(report.accepted.iter().all(Result::is_ok));
        let [a, b] = axes.map(|r| world.snapshot(r.head).unwrap());
        let [s, e] = [&a, &b].map(|x| x.rotor_head().unwrap());
        vector(
            a.pose.point(HUB * CELL),
            DVec3::new(0., -1., height as f64) * CELL,
        );
        vector(
            b.pose.point(HUB * CELL),
            a.pose
                .point(DVec3::new(4. - f64::from(lengths[0]), 2., 3.) * CELL),
        );
        vector(a.angular, -DVec3::Y * (s.rpm * TAU / 60.));
        vector(b.angular, -DVec3::Y * ((s.rpm + e.rpm) * TAU / 60.));
        for (idx, (r, head)) in [(s, &a), (e, &b)].into_iter().enumerate() {
            assert_eq!(
                (r.key, r.head, head.tick),
                (axes[idx].key, axes[idx].head, start + i)
            );
            assert!(r.angle.is_finite() && r.load_n.is_finite() && r.load_n >= 0.);
            assert_eq!(
                (r.powered, r.target_rpm),
                (targets[idx].is_some(), targets[idx].unwrap_or(15))
            );
            assert!(r.power_w >= 0. && r.power_w <= 1800. + 1e-8);
            near(r.energy_j, previous[idx].energy_j + r.power_w * DT);
            if targets[idx].is_none() {
                near(r.power_w, 0.);
            }
            for x in [3. - f64::from(lengths[idx]), 3.] {
                for y in [1., 3.] {
                    let p = head.pose.point(DVec3::new(x, y, 1.) * CELL);
                    assert!(p.z >= -1e-10, "{height} {targets:?} {i} {p:?}");
                }
            }
        }
        let contacts = a.debug_contacts().unwrap();
        assert!(!contacts.truncated);
        for hit in &contacts.events {
            assert!(hit.penetration <= 1e-10 && (0.0..=DT).contains(&hit.time));
            if hit.first == axes[0].base || hit.second == axes[0].base {
                assert!((hit.point.z).abs() <= 1e-8);
                touched |= hit.normal_impulse > 0.;
            }
        }
    }
    if height >= 20 {
        assert!(!touched);
    } else {
        assert!(touched);
    }
    Ok(())
}

#[test]
fn two_horizontal_rotors_carry_offset_steel_arms_above_and_against_the_deck() {
    let mut failures = Vec::new();
    for height in [6, 8, 20] {
        for targets in [
            [None, None],
            [Some(15), None],
            [None, Some(-15)],
            [Some(15), Some(15)],
            [Some(30), Some(-30)],
            [Some(0), Some(0)],
        ] {
            if let Err(e) = replay(height, ARMS, &[targets], 180) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn long_running_horizontal_arms_and_control_changes_keep_both_pivots() {
    let cycle = [
        [Some(15), Some(15)],
        [None, None],
        [Some(-30), Some(30)],
        [Some(0), None],
        [None, Some(15)],
        [Some(30), Some(-30)],
        [Some(0), Some(0)],
        [Some(-15), Some(-15)],
    ];
    let mut failures = Vec::new();
    for (height, sequence, period) in [
        (6, &cycle[..1], 8_000),
        (8, &cycle[..], 1_000),
        (20, &cycle[..], 1_000),
    ] {
        if let Err(e) = replay(height, ARMS, sequence, period) {
            failures.push(e);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn alternating_motors_release_and_pick_up_the_arm_across_nearby_grid_sizes() {
    let controls = [
        [None, None],
        [Some(15), None],
        [Some(15), Some(-15)],
        [None, Some(30)],
        [Some(-30), Some(0)],
    ];
    let mut failures = Vec::new();
    for height in [5, 7] {
        for lengths in [[7, 5], [8, 6], [9, 7], [10, 8]] {
            if let Err(e) = replay(height, lengths, &controls, 120) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn short_forearms_can_drop_onto_the_deck_and_restart_under_load() {
    let controls = [
        [None, None],
        [Some(15), Some(15)],
        [Some(15), None],
        [Some(-15), Some(15)],
        [None, None],
        [Some(-15), Some(-15)],
    ];
    let mut failures = Vec::new();
    for height in [4, 5, 6, 7] {
        for lengths in [[8, 5], [8, 6], [9, 6], [10, 6]] {
            if let Err(e) = replay(height, lengths, &controls, 90) {
                failures.push(e);
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn long_perpendicular_arms_coast_and_restart_over_the_workshop_deck() {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -72..72 {
        for y in -64..72 {
            edit.set(IVec3::new(x, y, -1), Symbol::cube(STEEL_PANEL))
                .unwrap();
        }
    }
    for x in -33..-29 {
        for z in 0..20 {
            edit.set(
                IVec3::new(x, -3, z),
                Symbol::cube(isleward_logic::material::OAK),
            )
            .unwrap();
        }
    }
    edit.publish();
    let support = IVec3::new(-31, -3, 16);
    let base = world.spawn(model, Pose::IDENTITY).unwrap();
    world.enable_island(base, support, DVec3::ZERO).unwrap();
    let cargo = std::array::from_fn::<_, 8, _>(|i| {
        let at = DVec3::new(16. + i as f64 * 4., 8., 0.) * CELL;
        (drop_box(&mut world, at, DVec3::ZERO), at)
    });
    let side = Orientation {
        base: Face::PosY,
        spin: Spin::Deg0,
    };
    commit(&mut world, install(base, support, side));
    let a = rotor(&world, base);
    run(&mut world, a, 0, 1);
    commit(&mut world, beam(a.head, -11));
    commit(
        &mut world,
        install(a.head, IVec3::new(-10, 1, 1), Orientation::default()),
    );
    let b = rotor(&world, a.head);
    let mut forearm = beam(b.head, -13);
    for v in &mut forearm.voxels {
        v.cell = IVec3::new(v.cell.y, v.cell.x, v.cell.z);
    }
    commit(&mut world, forearm);
    assert_eq!(world.snapshots().len(), 11);
    world.set_contact_debug(true);
    let mut touched = false;
    let mut powered_motion = false;
    for targets in [
        [None, None],
        [Some(15), Some(15)],
        [None, None],
        [Some(-15), Some(15)],
        [None, None],
    ] {
        for t in 0..1600 {
            let commands = [a, b]
                .into_iter()
                .zip(targets)
                .filter(|_| t == 0)
                .map(|(r, rpm)| drive(r, rpm.is_some(), rpm.unwrap_or(15)));
            let result = world.step_commands(commands).unwrap();
            assert_eq!(result.accepted.len(), if t == 0 { 2 } else { 0 });
            assert!(result.accepted.iter().all(Result::is_ok));
            let [s, e] = [a, b].map(|r| world.snapshot(r.head).unwrap());
            vector(s.pose.point(HUB * CELL), DVec3::new(-31., -4., 17.) * CELL);
            vector(
                e.pose.point(HUB * CELL),
                s.pose.point(DVec3::new(-9., 2., 3.) * CELL),
            );
            for (head, xs, ys, rpm) in [
                (&s, [-11., 3.], [1., 3.], targets[0]),
                (&e, [1., 3.], [-13., 3.], targets[1]),
            ] {
                let r = head.rotor_head().unwrap();
                assert_eq!(
                    (r.powered, r.target_rpm),
                    (rpm.is_some(), rpm.unwrap_or(15))
                );
                assert!(r.load_n.is_finite() && r.power_w >= 0. && r.power_w <= 1800. + 1e-8);
                if r.powered {
                    powered_motion |= r.power_w > 0. && r.rpm.abs() > 1.;
                } else {
                    assert_eq!(r.power_w, 0.);
                }
                for x in xs {
                    for y in ys {
                        let p = head.pose.point(DVec3::new(x, y, 1.) * CELL);
                        assert!(p.z >= -1e-10, "tick={} {p:?}", head.tick);
                    }
                }
            }
            let contacts = e.debug_contacts().unwrap();
            assert!(!contacts.truncated);
            for hit in &contacts.events {
                if hit.first == b.head || hit.second == b.head {
                    assert!(hit.penetration <= 1e-10 && (0.0..=DT).contains(&hit.time));
                    touched |= !e.rotor_head().unwrap().powered
                        && hit.normal_impulse > 0.
                        && hit.point.z.abs() <= 1e-8;
                }
            }
            for (id, at) in cargo {
                let box_ = world.snapshot(id).unwrap();
                assert!(box_.sleeping);
                vector(box_.pose.translation, at);
            }
        }
    }
    assert!(touched && powered_motion);
}
