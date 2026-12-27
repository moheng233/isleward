use super::{Body, BroadPhase, Collider, DVec3, body};
use crate::{
    DT, Mass,
    solver::small_steps::{SmallStepConfig, SmallSteps},
};

fn cube(id: u64, center: DVec3, kg: f64, gravity: DVec3) -> Body {
    let mut b = body(id, center, kg, gravity);
    if kg > 0. {
        let half = DVec3::splat(0.5);
        b.mass = Mass::cuboid(-half, half, kg);
    }
    b
}

fn load() -> [Body; 2] {
    [
        cube(1, -DVec3::Z, 0., DVec3::ZERO),
        cube(2, DVec3::ZERO, 100., -9.81 * DVec3::Z),
    ]
}

#[test]
fn sliding_exit_requires_consistent_motion_at_every_contact() {
    let mut pair = load();
    let mut engine = SmallSteps::default();
    let mut broad = BroadPhase::default();
    broad.substep_dt = DT / engine.substeps() as f64;
    super::collect_contacts(&mut broad, &pair, &mut engine.rows);
    engine.solve(&mut pair, 0., &mut broad, true, &mut super::Report::Off);
    let group = [0, 1];
    let friction = -DVec3::X * super::FRICTION;
    for i in group {
        engine.rows[i].j = 1.;
        engine.rows[i].friction = friction;
    }
    assert!(!engine.sliding_converged(&group, &pair));
    pair[1].linear = DVec3::X;
    assert!(engine.sliding_converged(&group, &pair));
    let mobile = [cube(1, -DVec3::Z, 100., DVec3::ZERO), pair[1].clone()];
    assert!(!engine.sliding_converged(&group, &mobile));
    for invalid in [-friction, 0.5 * friction, DVec3::Y * super::FRICTION] {
        engine.rows[1].friction = invalid;
        assert!(!engine.sliding_converged(&group, &pair));
    }
    engine.rows[1].friction = friction;
    let pivot = engine.rows[0].point;
    let arm = engine.rows[1].point - pivot;
    let spin = arm.cross(DVec3::Z);
    let moving = &mut pair[1];
    moving.angular = spin;
    moving.linear = DVec3::X - spin.cross(pivot - moving.center());
    assert!(!engine.sliding_converged(&group, &pair));
    engine.rows[1].j = 0.;
    engine.rows[1].friction = DVec3::ZERO;
    assert!(engine.sliding_converged(&group, &pair));
    pair[1].angular = -spin;
    pair[1].linear = DVec3::X + spin.cross(pivot - pair[1].center());
    assert!(!engine.sliding_converged(&group, &pair));
}

#[test]
fn sliding_base_does_not_relax_a_coupled_support() {
    let [base, lower] = load();
    let mut bodies = [base, lower, cube(3, DVec3::Z, 100., -9.81 * DVec3::Z)];
    let mut engine = SmallSteps::default();
    let mut broad = BroadPhase::default();
    broad.substep_dt = DT / engine.substeps() as f64;
    super::collect_contacts(&mut broad, &bodies, &mut engine.rows);
    engine.solve(&mut bodies, 0., &mut broad, true, &mut super::Report::Off);
    let group: Vec<_> = (0..engine.rows.len()).collect();
    for c in &mut engine.rows {
        c.j = 1.;
        c.friction = -DVec3::X * super::FRICTION;
    }
    bodies[1].linear = DVec3::X;
    bodies[2].linear = 2. * DVec3::X;
    assert!(!engine.sliding_converged(&group, &bodies));
    bodies[2].linear = bodies[1].linear;
    for c in &mut engine.rows {
        if c.pair.b == 2 {
            c.friction = DVec3::ZERO;
        }
    }
    assert!(!engine.sliding_converged(&group, &bodies));
    for c in &mut engine.rows {
        if c.pair.b == 2 {
            c.j = 0.;
        }
    }
    assert!(engine.sliding_converged(&group, &bodies));
}

#[test]
fn empty_and_prescribed_scenes_expire_old_supports() {
    let mut bp = BroadPhase::default();
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    let mut pair = load();
    engine.step(&mut bp, &mut pair, DT).unwrap();
    engine.step(&mut bp, &mut [], DT).unwrap();
    assert!(engine.impulses().is_empty());
    pair[0].linear.x = 12.;
    engine.step(&mut bp, &mut pair[..1], DT).unwrap();
    assert_eq!(pair[0].center().x, 12. * DT);
    assert_eq!(engine.stats().contacts, 0);
    assert!(engine.step(&mut bp, &mut pair, -DT).is_err());
    let invalid = [
        SmallStepConfig {
            substeps: 0,
            ..Default::default()
        },
        SmallStepConfig {
            iterations: 0,
            ..Default::default()
        },
        SmallStepConfig {
            prediction_m: f64::INFINITY,
            ..Default::default()
        },
        SmallStepConfig {
            retention_m: 0.02,
            ..Default::default()
        },
        SmallStepConfig {
            contact_arc_m: 0.003,
            ..Default::default()
        },
    ];
    for config in invalid {
        assert!(SmallSteps::new(config).is_err());
    }
}

#[test]
fn tilted_box_across_tiled_ground_keeps_the_outer_support() {
    let mut base = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    base.colliders = [
        Collider::cuboid(DVec3::new(-8., -4., -0.125), DVec3::ZERO),
        Collider::cuboid(DVec3::new(0., -4., -0.125), DVec3::new(4., -0.25, 0.)),
        Collider::cuboid(DVec3::new(0., -0.25, -0.125), DVec3::new(3., 0., 0.)),
    ]
    .into();
    let mut top = body(
        2,
        DVec3::new(
            0.02210926217770432,
            -0.0655857673346876,
            0.27944652116500746,
        ),
        100.,
        DVec3::ZERO,
    );
    let half = DVec3::new(0.262, 0.18, 0.399);
    top.colliders = [Collider::cuboid(-half, half)].into();
    top.mass = Mass::cuboid(-half, half, 100.);
    top.pose.rotation = glam::DQuat::from_xyzw(
        0.10576929294627513,
        0.7011144197540232,
        0.007102550909734125,
        0.705124798069958,
    );
    let vertex = DVec3::new(half.x, -half.y, half.z);
    let depth = -top.pose.point(vertex).z;
    assert!(depth > 0.01);
    for i in [0, 1] {
        let mut bodies = [top.clone(), base.clone()];
        bodies.swap(0, i);
        let mut bp = BroadPhase::default();
        let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
        engine.step(&mut bp, &mut bodies, DT).unwrap();
        assert!(
            (engine.stats().max_penetration_m - depth).abs() < 1e-10,
            "{:?}",
            engine.stats()
        );
        assert!(bodies[i].pose.point(vertex).z > -0.5 * depth);
        assert!(engine.impulses().is_empty());
        assert_eq!(bodies[i].linear, DVec3::ZERO);
        assert_eq!(bodies[i].angular, DVec3::ZERO);
    }
}

#[test]
fn a_recess_supports_the_insert_even_when_its_corners_are_under_the_rim() {
    let mut base = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let r = 0.3125;
    base.colliders = [
        Collider::cuboid(DVec3::new(-2., -2., -1.), DVec3::new(2., 2., 0.)),
        Collider::cuboid(DVec3::new(-2., -2., 0.), DVec3::new(2., -r, 0.125)),
        Collider::cuboid(DVec3::new(-2., -r, 0.), DVec3::new(-r, 2., 0.125)),
        Collider::cuboid(DVec3::new(-r, r, 0.), DVec3::new(2., 2., 0.125)),
        Collider::cuboid(DVec3::new(r, -r, 0.), DVec3::new(2., r, 0.125)),
    ]
    .into();
    let z = 1.758468086622026;
    let mut top = body(
        2,
        DVec3::new(-0.000005, -0.00000137, z - 0.0019),
        548.,
        -9.81 * DVec3::Z,
    );
    top.pose.rotation = glam::DQuat::from_xyzw(
        3.869966115997e-7,
        -1.42090581877e-6,
        5.06038758998e-8,
        0.9999999999989144,
    )
    .normalize();
    top.colliders = [Collider::cuboid(
        DVec3::new(-r, -r, -z),
        DVec3::new(r, r, 0.125 - z),
    )]
    .into();
    for i in [0, 1] {
        let mut bodies = [top.clone(), base.clone()];
        bodies.swap(0, i);
        let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
        engine
            .step(&mut BroadPhase::default(), &mut bodies, DT)
            .unwrap();
        assert!(
            engine.impulses().iter().any(|c| c.normal.z.abs() > 0.99),
            "{:?}",
            engine.stats()
        );
        assert!(bodies[i].center().z > z - 0.001, "{:?}", bodies[i].center());
    }
}

#[test]
fn a_shallow_wall_contact_cannot_lift_an_insert_by_the_recess_depth() {
    let mut base = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    base.colliders = [
        Collider::cuboid(DVec3::new(-1., -1., -0.125), DVec3::new(1., 0., 0.)),
        Collider::cuboid(DVec3::new(-1., 0., -0.125), DVec3::new(0., 1., 0.)),
    ]
    .into();
    let mut insert = body(2, DVec3::ZERO, 548., DVec3::ZERO);
    let half = DVec3::new(0.3125, 0.3125, 0.0625);
    insert.mass = Mass::cuboid(-half, half, 548.);
    insert.colliders = [Collider::cuboid(-half, half)].into();
    for (yaw, pitch, y) in [(0., 0.007, 0.31246), (0.00013, 0.0007, 0.312480625)] {
        insert.pose.translation = DVec3::new(0.312, y, -0.060);
        insert.pose.rotation = glam::DQuat::from_rotation_z(yaw)
            * glam::DQuat::from_rotation_y(pitch)
            * glam::DQuat::from_rotation_x(0.00034);
        for i in [0, 1] {
            let mut bodies = [insert.clone(), base.clone()];
            bodies.swap(0, i);
            let mut engine = SmallSteps::default();
            engine
                .step(&mut BroadPhase::default(), &mut bodies, DT)
                .unwrap();
            assert!(
                engine.stats().max_penetration_m < 0.001,
                "yaw {yaw} side {i} {:?}",
                engine.stats()
            );
            assert!(bodies[i].center().distance(insert.center()) < 0.001);
            assert_eq!(bodies[i].linear, DVec3::ZERO);
            assert_eq!(bodies[i].angular, DVec3::ZERO);
        }
    }
}

#[test]
fn a_narrow_real_opening_is_never_closed_by_a_nearby_face() {
    let mut base = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    let edge = 0.0625 + 0.000125;
    base.colliders = [
        Collider::cuboid(DVec3::new(-1., -1., -0.125), DVec3::new(-edge, 1., 0.)),
        Collider::cuboid(DVec3::new(edge, -1., -0.125), DVec3::new(1., 1., 0.)),
    ]
    .into();
    let mut top = body(2, DVec3::Z * 0.070, 100., DVec3::ZERO);
    let half = DVec3::splat(0.0625);
    top.colliders = [Collider::cuboid(-half, half)].into();
    top.linear.z = -20.;
    let mut bodies = [base, top];
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    engine
        .step(&mut BroadPhase::default(), &mut bodies, DT)
        .unwrap();
    assert!(engine.impulses().is_empty());
    assert!((bodies[1].center().z - (0.070 - 20. * DT)).abs() < 1e-12);
}

#[test]
fn spinning_rod_hits_a_thin_wall_between_clear_endpoints() {
    let mut rod = body(1, DVec3::ZERO, 100., DVec3::ZERO);
    let half = DVec3::new(4., 0.01, 0.01);
    rod.colliders = [Collider::cuboid(-half, half)].into();
    rod.pose.rotation = glam::DQuat::from_rotation_z(-15_f64.to_radians());
    rod.angular = DVec3::Z * (10. * std::f64::consts::PI);
    let mut wall = body(2, DVec3::ZERO, 0., DVec3::ZERO);
    wall.colliders = [Collider::cuboid(
        DVec3::new(3.92, -2., -0.2),
        DVec3::new(4.045, 2., 0.2),
    )]
    .into();
    let overlap = |b: &Body, t| {
        super::overlaps(
            super::pose_at(b, t),
            &b.colliders[0],
            wall.pose,
            &wall.colliders[0],
        )
    };
    assert!(!overlap(&rod, 0.) && overlap(&rod, DT / 2.) && !overlap(&rod, DT));
    let expected = super::safe_interval(&rod, &rod.colliders[0], &wall, &wall.colliders[0], DT);
    for substeps in [1, 4] {
        let mut bodies = [rod.clone(), wall.clone()];
        let mut engine = SmallSteps::new(SmallStepConfig {
            substeps,
            ..Default::default()
        })
        .unwrap();
        engine
            .step(&mut BroadPhase::default(), &mut bodies, DT)
            .unwrap();
        let hit = engine.impulses().first().unwrap();
        assert!(
            hit.normal_impulse > 0. && (hit.time - expected).abs() < 1e-7,
            "{hit:?} {expected}"
        );
        assert!(!overlap(&bodies[0], 0.));
    }
}

#[test]
fn free_fall_integrates_each_fraction_of_gravity_once() {
    for n in [1, 4, 12] {
        let mut engine = SmallSteps::new(SmallStepConfig {
            substeps: n,
            ..Default::default()
        })
        .unwrap();
        let mut b = [load()[1].clone()];
        engine.step(&mut BroadPhase::default(), &mut b, DT).unwrap();
        let displacement = -0.5 * 9.81 * DT * DT * (1. + 1. / n as f64);
        assert!((b[0].linear.z + 9.81 * DT).abs() < 1e-14);
        assert!((b[0].center().z - displacement).abs() < 1e-14);
        assert!(engine.impulses().is_empty());
    }
}

#[test]
fn a_cached_support_can_retract_all_of_its_impulse() {
    let mut bp = BroadPhase::default();
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    let mut pair = load();
    for g in [9.81, 9.81, 4.905, 0., 9.81] {
        pair[1].gravity.z = -g;
        engine.step(&mut bp, &mut pair, DT).unwrap();
        let impulse = engine
            .impulses()
            .iter()
            .map(|c| c.normal_impulse)
            .sum::<f64>();
        assert!((impulse - g * 100. * DT).abs() < 1e-9, "{g} {impulse}");
        assert!(pair[1].linear.length() < 1e-11);
        assert!(pair[1].angular.length() < 1e-11);
        if g != 0. {
            assert!(engine.stats().warm_rows > 0);
        }
    }
    engine.step(&mut bp, &mut pair[1..], DT).unwrap();
    assert_eq!(engine.stats().warm_rows, 0);
    assert!(engine.impulses().is_empty());
    assert!((pair[1].linear.z + 0.1635).abs() < 1e-12);
}

#[test]
fn sleeping_audit_preserves_impulses_below_the_display_threshold() {
    let mut pair = load();
    pair[1] = cube(2, DVec3::ZERO, 1e-8, -9.81 * DVec3::Z);
    pair[1].mass.center.x = 0.25;
    let mut bp = BroadPhase::default();
    for tick in 1..=30 {
        bp.step(&mut pair, DT).unwrap();
        assert_eq!(pair[1].sleeping, tick == 30);
    }
    let audit = bp.step_with_audit(&mut pair, DT).unwrap();
    assert!(bp.island_stats().fixed_rows > 0);
    let mut visible = Vec::new();
    for step in audit.substeps.iter().filter(|s| s.external_dt > 0.) {
        let mut impulse = DVec3::ZERO;
        let mut torque = DVec3::ZERO;
        for row in &step.rows {
            let c = row.net;
            let j = c.normal * c.normal_impulse + c.friction_impulse;
            impulse += j;
            torque += (c.point - pair[1].center()).cross(j);
            if c.normal_impulse > super::REPORT_IMPULSE_NS {
                visible.push(c.normal_impulse);
            }
        }
        assert!(
            step.rows
                .iter()
                .any(|r| r.net.normal_impulse > 0.
                    && r.net.normal_impulse <= super::REPORT_IMPULSE_NS)
        );
        assert!((impulse + pair[1].gravity * pair[1].mass.kg * step.external_dt).length() < 1e-20);
        assert!(torque.length() < 1e-20);
    }
    let shown = bp.step_with_diagnostics(&mut pair, DT).unwrap();
    assert!(!visible.is_empty());
    assert!(shown.iter().map(|r| r.normal_impulse).eq(visible));
}

#[test]
fn sleeping_reactions_expire_through_changed_supports_but_not_through_the_floor() {
    let mut floor = load()[0].clone();
    let half = DVec3::new(8., 1., 0.5);
    floor.colliders = [Collider::cuboid(-half, half)].into();
    let g = -9.81 * DVec3::Z;
    let mut stack = vec![
        floor,
        cube(2, DVec3::ZERO, 100., g),
        cube(3, DVec3::Z, 100., g),
        cube(4, 4. * DVec3::X, 100., g),
        cube(5, 4. * DVec3::X + DVec3::Z, 100., g),
    ];
    let mut bp = BroadPhase::default();
    let mut solver = SmallSteps::default();
    let force = |solver: &SmallSteps, id| {
        solver
            .impulses()
            .iter()
            .filter(|c| c.first == 1 && c.second == id)
            .map(|c| c.normal_impulse)
            .sum::<f64>()
            / DT
    };
    for tick in 1..=32 {
        solver.step(&mut bp, &mut stack, DT).unwrap();
        assert!(stack[1..].iter().all(|b| b.sleeping == (tick >= 31)));
        if tick >= 3 {
            assert_eq!(solver.stats().solves, 0);
        }
        assert!((force(&solver, 2) - 1962.).abs() < 1e-9);
        assert!((force(&solver, 4) - 1962.).abs() < 1e-9);
    }
    assert_eq!(solver.stats().solves, 0);
    stack[1].pose.translation.x = -3.;
    solver.step(&mut bp, &mut stack, DT).unwrap();
    assert!(bp.island_stats().restored_rows > 0);
    assert!((force(&solver, 2) - 981.).abs() < 1e-9);
    assert!(stack[2].linear.abs_diff_eq(g * DT, 1e-12));
    assert!((force(&solver, 4) - 1962.).abs() < 1e-9);

    let mut hit = cube(6, DVec3::new(4., 0., 2.20), 10., DVec3::ZERO);
    hit.linear.z = -80.;
    stack.push(hit);
    solver.step(&mut bp, &mut stack, DT).unwrap();
    let floor_hit = solver
        .impulses()
        .iter()
        .find(|c| c.first == 1 && c.second == 4 && c.time > 0.)
        .unwrap();
    assert!((floor_hit.time - 0.0025).abs() < 1e-8);
    assert!((force(&solver, 4) * DT - 1962. * DT - 800.).abs() < 1e-8);
    assert!(stack[3..].iter().all(|b| b.linear.length() < 1e-10));
}

#[test]
fn isolated_reactions_follow_a_replaced_base_and_expire_when_it_moves() {
    let [floor, bottom] = load();
    let g = -9.81 * DVec3::Z;
    let mut bodies = [
        floor,
        bottom,
        cube(3, DVec3::Z, 100., g),
        cube(4, DVec3::X * 8., 1., DVec3::ZERO),
    ];
    bodies[3].linear = DVec3::X;
    let mut engine = SmallSteps::default();
    let mut broad = BroadPhase::default();
    for _ in 0..36 {
        engine.step(&mut broad, &mut bodies, DT).unwrap();
    }
    assert_eq!(broad.island_stats().isolated_substeps, engine.substeps());
    assert!(bodies[1].sleeping && bodies[2].sleeping);
    assert!(engine.impulses().iter().any(|c| c.first == 1));

    bodies[0].id = 5;
    engine.step(&mut broad, &mut bodies, DT).unwrap();
    assert!(
        engine
            .impulses()
            .iter()
            .all(|c| c.first != 1 && c.second != 1)
    );
    let load: f64 = engine
        .impulses()
        .iter()
        .filter(|c| c.first == 5 && c.second == 2)
        .map(|c| c.normal_impulse)
        .sum();
    assert!((load - 1962. * DT).abs() < 1e-9);
    for _ in 0..36 {
        engine.step(&mut broad, &mut bodies, DT).unwrap();
    }
    assert_eq!(broad.island_stats().isolated_substeps, engine.substeps());
    bodies[0].pose.translation.x = -4.;
    engine.step(&mut broad, &mut bodies, DT).unwrap();
    assert!(engine.impulses().is_empty());
    for body in &bodies[1..=2] {
        assert!(!body.sleeping);
        assert!(body.linear.abs_diff_eq(g * DT, 1e-12));
    }
}

#[test]
fn redirected_hit_reaches_a_sleeping_stack_outside_the_initial_neighbourhood() {
    let [floor, bottom] = load();
    let mut bodies = [
        floor,
        bottom,
        cube(3, DVec3::Z, 100., -9.81 * DVec3::Z),
        cube(4, 2.2 * DVec3::Z, 100., DVec3::ZERO),
        cube(5, 3.3 * DVec3::Z, 100., DVec3::ZERO),
    ];
    let mut engine = SmallSteps::new(SmallStepConfig {
        substeps: 1,
        ..Default::default()
    })
    .unwrap();
    let mut broad = BroadPhase::default();
    for _ in 0..36 {
        engine.keep_awake(4);
        engine.keep_awake(5);
        engine.step(&mut broad, &mut bodies, DT).unwrap();
    }
    assert_eq!(
        bodies.each_ref().map(|b| b.sleeping),
        [false, true, true, false, false]
    );
    assert_eq!(broad.island_stats().isolated_substeps, 1);
    bodies[4].linear.z = -60.;
    let mut reference = engine.trial();
    let mut full = BroadPhase::default();
    let mut expected = bodies.clone();
    reference.step(&mut full, &mut expected, DT).unwrap();
    engine.step(&mut broad, &mut bodies, DT).unwrap();
    assert_eq!(full.island_stats().isolated_substeps, 0);
    assert_eq!(broad.island_stats().isolated_substeps, 1);
    assert_eq!(engine.impulses(), reference.impulses());
    for (b, r) in bodies.iter().zip(&expected) {
        assert_eq!(
            (b.pose, b.linear, b.angular, b.sleeping),
            (r.pose, r.linear, r.angular, r.sleeping)
        );
    }
    let impact = engine
        .impulses()
        .iter()
        .find(|c| c.first == 1 && c.time > 0.)
        .unwrap();
    assert!((impact.time - (0.1 / 60. + 0.2 / 30.)).abs() < 1e-8);
    assert!(bodies[1..].iter().all(|b| !b.sleeping));
}

#[test]
fn common_translation_cannot_mask_existing_overlap_or_a_new_collision() {
    let mut world = [
        cube(1, DVec3::ZERO, 100., DVec3::ZERO),
        cube(2, DVec3::X * 1.1, 100., DVec3::ZERO),
    ];
    let mut bp = BroadPhase::default();
    let mut solver = SmallSteps::default();
    for b in &mut world {
        b.linear.x = 80.;
    }
    solver.step(&mut bp, &mut world, DT).unwrap();
    assert!(solver.impulses().is_empty());
    world[1].linear.x = 0.;
    solver.step(&mut bp, &mut world, DT).unwrap();
    assert!((solver.impulses()[0].time - 0.00125).abs() < 1e-8);
    assert!(world.iter().all(|b| (b.linear.x - 40.).abs() < 1e-10));
    world[1].pose.translation = world[0].pose.translation + 0.999 * DVec3::X;
    solver.reset();
    solver.step(&mut bp, &mut world, DT).unwrap();
    assert!(world[1].center().x - world[0].center().x > 0.9995);
    assert!(solver.impulses().is_empty());
}

#[test]
fn cached_geometry_cannot_bridge_a_gap_or_survive_replacement() {
    let mut bp = BroadPhase::default();
    let mut engine = SmallSteps::new(SmallStepConfig {
        substeps: 1,
        ..Default::default()
    })
    .unwrap();
    let mut pair = load();
    engine.step(&mut bp, &mut pair, DT).unwrap();
    for gap in [0.000020, 0.00025, 0.001] {
        pair[1].gravity = DVec3::ZERO;
        pair[1].pose.translation.z = gap;
        engine.step(&mut bp, &mut pair, DT).unwrap();
        assert_eq!(pair[1].center().z, gap);
        assert!(engine.impulses().is_empty());
        assert_eq!(engine.stats().contacts, 0);
    }
    pair[1].pose.translation.z = 0.;
    pair[1].gravity.z = -9.81;
    engine.step(&mut bp, &mut pair, DT).unwrap();
    assert!(engine.stats().cached_rows > 0);
    pair[1].colliders = pair[1].colliders.to_vec().into();
    engine.step(&mut bp, &mut pair, DT).unwrap();
    assert_eq!(engine.stats().cached_rows, 0);
    pair[1].id = 3;
    engine.step(&mut bp, &mut pair, DT).unwrap();
    assert_eq!(engine.stats().cached_rows, 0);
    engine.step(&mut bp, &mut pair, DT * 0.5).unwrap();
    assert_eq!(engine.stats().cached_rows, 0);
}

#[test]
fn high_speed_interception_and_second_impact_consume_the_remaining_time() {
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    let mut bp = BroadPhase::default();
    let mut bodies = [
        cube(1, -1.04 * DVec3::X, 1., DVec3::ZERO),
        cube(2, DVec3::ZERO, 1., DVec3::ZERO),
        cube(3, DVec3::X * 0.6025, 0., DVec3::ZERO),
    ];
    let half = DVec3::new(0.0625, 1., 1.);
    bodies[2].colliders = [Collider::cuboid(-half, half)].into();
    bodies[0].linear = 80. * DVec3::X;
    engine.step(&mut bp, &mut bodies, DT).unwrap();
    for (id, time) in [(1, 0.0005), (2, 0.0015)] {
        let hit = engine.impulses().iter().find(|c| c.first == id).unwrap();
        assert!((hit.time - time).abs() < 1e-8, "{hit:?}");
    }
    assert!((bodies[1].center().x - 0.04).abs() < 1e-8);
    assert!(bodies.iter().all(|b| b.linear.length() < 1e-10));
}

#[test]
fn redirected_compound_reaches_a_wall_outside_the_initial_candidate_set() {
    let mut bodies = [
        cube(1, DVec3::X * -1.04, 100., DVec3::ZERO),
        cube(2, DVec3::ZERO, 100., DVec3::ZERO),
        cube(3, DVec3::X * 0.62, 0., DVec3::ZERO),
    ];
    let half = DVec3::new(0.02, 1., 1.);
    bodies[2].colliders = [Collider::cuboid(-half, half)].into();
    bodies[1].colliders = [
        Collider::cuboid(DVec3::splat(-0.5), DVec3::new(0., 0.5, 0.5)),
        Collider::cuboid(DVec3::new(0., -0.5, -0.5), DVec3::splat(0.5)),
    ]
    .into();
    bodies[0].linear.x = 80.;
    let mut engine = SmallSteps::default();
    let mut bp = BroadPhase::default();
    let (pairs, _) = bp.nearby_pairs(
        &bodies,
        SmallStepConfig::default().prediction_m,
        DT / 4.,
        &mut Vec::new(),
        false,
    );
    assert!(pairs.iter().all(|p| p.b != 2));
    engine.step(&mut bp, &mut bodies, DT).unwrap();
    let second = engine.impulses().iter().find(|c| c.second == 3).unwrap();
    assert!((second.time - 0.003).abs() < 1e-8, "{second:?}");
    assert!((bodies[1].center().x - 0.1).abs() < 1e-8);
    assert!(bodies.iter().all(|b| b.linear.length() < 1e-10));
}

#[test]
fn loaded_chain_keeps_momentum_and_does_not_wait_for_another_tick() {
    for n in [2, 5, 25] {
        let mut bodies: Vec<_> = (0..n)
            .map(|i| cube(i + 1, i as f64 * DVec3::X, 100., DVec3::ZERO))
            .collect();
        bodies[0].linear.x = 3.;
        let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
        engine
            .step(&mut BroadPhase::default(), &mut bodies, DT)
            .unwrap();
        let speed = 3. / n as f64;
        for (i, b) in bodies.iter().enumerate() {
            assert!((b.linear - speed * DVec3::X).length() < 1e-8);
            assert!(b.angular.length() < 1e-10);
            assert!((b.center().x - i as f64 - speed * DT).abs() < 1e-10);
        }
        for i in 1..n {
            let j: f64 = engine
                .impulses()
                .iter()
                .filter(|c| c.first == i)
                .map(|c| c.normal_impulse)
                .sum();
            assert!((j - (n - i) as f64 * 100. * speed).abs() < 1e-8);
        }
    }
}

#[test]
fn a_millimetre_of_overlap_relaxes_without_kinetic_energy() {
    let mut pair = load();
    pair[1].gravity = DVec3::ZERO;
    pair[1].pose.translation.z = -0.001;
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    let mut bp = BroadPhase::default();
    for _ in 0..60 {
        engine.step(&mut bp, &mut pair, DT).unwrap();
        assert!(engine.impulses().is_empty());
        assert_eq!(pair[1].linear, DVec3::ZERO);
        assert_eq!(pair[1].angular, DVec3::ZERO);
    }
    assert!(pair[1].center().z.abs() < 1e-8, "{:?}", pair[1].pose);
}

#[test]
fn oblique_impact_respects_the_cone_and_the_resultant_moment() {
    let half = DVec3::new(3., 0.5, 3.);
    for (speed, expected) in [
        (0.5, DVec3::new(-30., 200., -40.)),
        (-2., DVec3::new(78., 200., 104.)),
    ] {
        let mut pair = [
            cube(1, DVec3::ZERO, 0., DVec3::ZERO),
            cube(2, DVec3::Y, 100., DVec3::ZERO),
        ];
        pair[0].colliders = [Collider::cuboid(-half, half)].into();
        let v = speed * DVec3::new(0.6, 0., 0.8) - 2. * DVec3::Y;
        pair[1].linear = v;
        let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
        engine
            .step(&mut BroadPhase::default(), &mut pair, DT)
            .unwrap();
        let mut applied = DVec3::ZERO;
        for c in engine.impulses() {
            assert!(c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-10);
            applied += c.normal * c.normal_impulse + c.friction_impulse;
        }
        assert!(
            applied.distance(expected) < 1e-8,
            "{speed} {applied:?} {:?}",
            pair[1].angular
        );
        assert!(pair[1].angular.length() < 1e-8);
        assert!(pair[1].linear.distance(v + applied / 100.) < 1e-10);
    }
}

#[test]
fn separated_outlets_only_transmit_compression() {
    let mut bodies = [100., 200., 100., 100.].map(|kg| cube(0, DVec3::ZERO, kg, DVec3::ZERO));
    for (i, b) in bodies.iter_mut().enumerate() {
        b.id = i as u64 + 1;
        b.pose.translation.x = i as f64;
        b.linear.x = [3., 0., 4., 0.][i];
    }
    let mut engine = SmallSteps::new(SmallStepConfig::default()).unwrap();
    engine
        .step(&mut BroadPhase::default(), &mut bodies, DT)
        .unwrap();
    let mut transmitted = [0.; 3];
    for c in engine.impulses() {
        transmitted[c.first as usize - 1] += c.normal_impulse;
    }
    for (i, j) in [200., 0., 200.].into_iter().enumerate() {
        assert!((transmitted[i] - j).abs() < 1e-8, "{transmitted:?}");
    }
}

#[test]
fn only_the_same_slow_return_can_be_rechecked_at_the_end() {
    for (speed, replace, deferred) in [(0.006, false, 1), (80., false, 0), (0.006, true, 0)] {
        let mut bp = BroadPhase::default();
        let mut engine = SmallSteps::new(SmallStepConfig {
            substeps: 1,
            ..Default::default()
        })
        .unwrap();
        let mut pair = load();
        engine.step(&mut bp, &mut pair, DT).unwrap();
        let gap = 0.000020;
        if replace {
            pair[1].colliders = pair[1].colliders.to_vec().into();
        }
        pair[1].gravity = DVec3::ZERO;
        pair[1].pose.translation.z = gap;
        pair[1].linear.z = -speed;
        engine.step(&mut bp, &mut pair, DT).unwrap();
        assert_eq!(engine.stats().deferred, deferred);
        let t = if deferred == 1 { DT } else { gap / speed };
        for c in engine.impulses() {
            assert!((c.time - t).abs() * speed < 1e-8);
        }
        let impulse: f64 = engine.impulses().iter().map(|c| c.normal_impulse).sum();
        assert!((impulse - speed * 100.).abs() < 1e-8);
        assert!(pair[1].linear.length() < 1e-10);
        engine.step(&mut bp, &mut pair, DT).unwrap();
        assert!(engine.impulses().is_empty());
    }
}

#[test]
fn repeated_supports_on_a_moving_base_balance_each_layer() {
    let velocity = DVec3::new(15., -3., 0.);
    for warm_start in [true, false] {
        let mut bp = BroadPhase::default();
        let mut engine = SmallSteps::new(SmallStepConfig {
            warm_start,
            ..Default::default()
        })
        .unwrap();
        let mut bodies = load().to_vec();
        for id in 3..=9 {
            bodies.push(cube(id, (id - 2) as f64 * DVec3::Z, 100., -9.81 * DVec3::Z));
        }
        for b in &mut bodies {
            b.linear = velocity;
        }
        for _ in 0..30 {
            engine.step(&mut bp, &mut bodies, DT).unwrap();
            assert_eq!(engine.stats().warm_rows > 0, warm_start);
            for (i, b) in bodies.iter().enumerate().skip(1) {
                let j: f64 = engine
                    .impulses()
                    .iter()
                    .filter(|c| c.second == b.id)
                    .map(|c| c.normal_impulse)
                    .sum();
                assert!((j - (9 - i) as f64 * 100. * 9.81 * DT).abs() < 1e-8);
                assert!(b.sleeping && b.linear == velocity);
                assert_eq!(b.angular, DVec3::ZERO);
            }
        }
    }
}
