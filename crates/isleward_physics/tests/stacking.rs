use glam::{DQuat, DVec2, DVec3};
use isleward_physics::{Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase};

fn cuboid(id: u64, size: DVec3, kg: f64, center: DVec3) -> Body {
    let h = size * 0.5;
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-h, h, kg),
        colliders: [Collider::cuboid(-h, h)].into(),
        gravity: if kg == 0. {
            DVec3::ZERO
        } else {
            -9.81 * DVec3::Z
        },
        prescribed: kg == 0.,
        sleeping: false,
    }
}

fn stack(size: DVec3, offset: DVec3, yaw: f64, tilt: f64, drop: f64) -> [Body; 3] {
    let floor = cuboid(1, DVec3::new(16., 16., 0.5), 0., DVec3::NEG_Z * 0.25);
    let stand = cuboid(
        2,
        size,
        1000. * size.element_product(),
        DVec3::Z * (0.5 * size.z),
    );
    let angle = tilt.to_radians();
    let rotation = DQuat::from_rotation_z(yaw.to_radians())
        * DQuat::from_rotation_y(angle)
        * DQuat::from_rotation_x(-0.31 * angle);
    let bottom = (rotation.inverse() * DVec3::Z).abs().element_sum() * 0.5;
    let center = offset + DVec3::Z * (size.z + bottom + drop);
    let mut load = cuboid(3, DVec3::ONE, 1000., center);
    load.pose.rotation = rotation;
    [floor, stand, load]
}

fn verify(mut bodies: [Body; 3]) -> f64 {
    let start = bodies[2].center().truncate();
    let mut drift = 0_f64;
    let mut ordinary = bodies.clone();
    let mut observed = BroadPhase::default();
    let mut plain = BroadPhase::default();
    let mut stable = None;
    for tick in 1..=60 * HZ {
        let report = observed.step_with_contact_debug(&mut bodies, DT).unwrap();
        plain.step(&mut ordinary, DT).unwrap();
        drift = drift.max(bodies[2].center().truncate().distance(start));
        assert!(!report.truncated);
        for (a, b) in bodies.iter().zip(&ordinary) {
            assert_eq!(a.pose, b.pose);
            assert_eq!(a.linear, b.linear);
            assert_eq!(a.angular, b.angular);
            assert_eq!(a.sleeping, b.sleeping);
        }
        if tick <= 30 * HZ {
            continue;
        }

        let mut peaks = DVec2::ZERO;
        let mut count = 0;
        for b in &bodies[1..] {
            let mut impulse = b.mass.kg * b.gravity * DT;
            let mut torque = DVec3::ZERO;
            for c in report.events.iter().chain(&report.final_contacts) {
                if c.first != b.id && c.second != b.id {
                    continue;
                }
                let j = c.normal * c.normal_impulse + c.friction_impulse;
                let applied = if c.first == b.id { -j } else { j };
                impulse += applied;
                torque += (c.point - b.center()).cross(applied);
                assert!(c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-9);
                if b.id == 3 {
                    assert_eq!(c.first, 2, "load fell off its support at tick {tick}");
                    count += usize::from(c.supporting);
                    peaks.x = peaks.x.max(c.normal_impulse);
                    peaks.y = peaks.y.max(c.friction_impulse.length());
                }
            }
            assert!(
                impulse.length() < 1e-7 && torque.length() < 1e-7,
                "{tick}: {impulse} {torque}"
            );
            assert!(
                b.angular.length() < 1e-7 && b.linear.length() < 1e-7,
                "{tick}: {b:?}"
            );
        }
        assert!(count >= 3, "{tick}: {count} supporting points");
        let centers = [bodies[1].center(), bodies[2].center()];
        let (points, expected, positions) = stable.get_or_insert((count, peaks, centers));
        assert_eq!(count, *points);
        assert!(
            peaks.abs_diff_eq(*expected, 1e-6),
            "{tick}: {peaks} != {expected}"
        );
        for (p, start) in centers.into_iter().zip(positions) {
            assert!(p.distance(*start) < 1e-5);
        }
    }

    let mut released = [bodies[0].clone(), bodies[2].clone()];
    let v = released[1].linear;
    let report = observed.step_with_contact_debug(&mut released, DT).unwrap();
    assert!(report.events.is_empty() && report.final_contacts.is_empty());
    let free = (0..4).fold(v, |v, _| v + released[1].gravity * (DT / 4.));
    assert_eq!(released[1].linear, free);
    drift
}

#[test]
fn small_interface_slips_must_not_accumulate_up_a_supported_column() {
    let mut bodies = vec![cuboid(
        1,
        DVec3::new(16., 16., 0.5),
        0.,
        DVec3::NEG_Z * 0.25,
    )];
    for i in 1..=10 {
        let mut b = cuboid(
            i + 1,
            DVec3::new(1., 0.75, 0.75),
            196.09375,
            DVec3::Z * (0.75 * (i as f64 - 0.5)),
        );
        b.pose.rotation = DQuat::from_rotation_y(2e-12);
        b.linear.x = i as f64 * 1.5e-14;
        bodies.push(b);
    }
    for release in [4, HZ / 2 + 2] {
        let mut bodies = bodies.clone();
        let mut world = BroadPhase::default();
        for _ in 0..release {
            world.step(&mut bodies, DT).unwrap();
        }
        for b in &bodies[1..] {
            assert_eq!(b.sleeping, release > HZ / 2, "tick={release} id={}", b.id);
            assert_eq!(
                (b.linear, b.angular),
                (DVec3::ZERO, DVec3::ZERO),
                "tick={release} id={}",
                b.id
            );
        }
        world.step(&mut bodies[1..], DT).unwrap();
        for b in &bodies[1..] {
            assert!(!b.sleeping && b.linear == b.gravity * DT);
        }
    }
}

#[test]
fn offset_and_rotated_boxes_stop_exchanging_corner_impacts() {
    let drift = verify(stack(
        DVec3::ONE,
        DVec3::new(0.36, 0.09, 0.),
        31.,
        0.0001,
        0.,
    ));
    assert!(drift < 0.003, "horizontal drift: {drift} m");
}

#[test]
fn heavy_crate_dropped_on_narrow_movable_post_settles() {
    verify(stack(
        DVec3::new(0.375, 0.375, 0.75),
        DVec3::new(-0.075, 0.06, 0.),
        17.,
        1.,
        0.06,
    ));
}

#[test]
fn tilted_crate_across_two_stem_sections_balances_on_actual_contacts() {
    // 工坊橡树 seed 73：以整棵树的包络算惯量，只有根块和三段树干参与碰撞。
    let floor = Body {
        colliders: [
            Collider::cuboid(DVec3::new(-12., -8., -0.5), DVec3::new(12., 8., 0.)),
            Collider::cuboid(DVec3::new(-0.625, -0.5, 0.), DVec3::new(0., 0.5, 0.625)),
        ]
        .into(),
        ..cuboid(1, DVec3::ONE, 0., DVec3::ZERO)
    };
    let root = Collider::cuboid(DVec3::new(0., 0., -0.125), DVec3::new(0.125, 0.125, 0.));
    let base = DVec3::new(-2.625, -2.625, 0.);
    let tree = Mass::cuboid(base, DVec3::new(2.75, 2.75, 5.5), 480.);
    let section = |min: DVec3, max: DVec3| Collider::cuboid(base + min / 1000., base + max / 1000.);
    let turn = DQuat::from_xyzw(0., 0.7722024002739668, 0., 0.635376622965564);
    let stem = Body {
        pose: Pose {
            translation: DVec3::new(-1.3533280177367613, -0.042, 1.258501599373426),
            rotation: turn,
        },
        mass: Mass::cuboid(root.min, root.max, 1.953125).combined(tree),
        colliders: [
            root,
            section(
                DVec3::new(2297., 2348., 0.),
                DVec3::new(2986., 2986., 1690.),
            ),
            section(
                DVec3::new(2366., 2142., 1690.),
                DVec3::new(3099., 2877., 2889.),
            ),
            section(
                DVec3::new(2266., 2211., 2889.),
                DVec3::new(3030., 2614., 4471.),
            ),
        ]
        .into(),
        ..cuboid(2, DVec3::ONE, 480., DVec3::ZERO)
    };
    let mut load = cuboid(
        3,
        DVec3::new(0.5, 0.5, 0.375),
        253.125,
        DVec3::new(0.38, 0.03, 1.5438686684524456),
    );
    load.pose.rotation = turn * DQuat::from_rotation_y(-89.5f64.to_radians());
    verify([floor, stem, load]);
}

#[test]
fn unsupported_center_of_mass_still_tips_off_the_edge() {
    let mut bodies = stack(DVec3::ONE, DVec3::X * 0.68, 31., 0., 0.);
    let mut broad = BroadPhase::default();
    for _ in 0..2 * HZ {
        broad.step(&mut bodies, DT).unwrap();
        if bodies[2].center().z < 1. && bodies[2].center().x > 1. {
            return;
        }
    }
    panic!("overhanging load failed to tip: {:?}", bodies[2].pose);
}

#[test]
fn gravity_seed_cannot_hold_a_stack_beyond_the_friction_cone() {
    let turn = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_4);
    let along = turn * DVec3::X;
    let size = DVec3::new(1.5, 1.5, 0.25);
    let mut bodies = [
        cuboid(1, DVec3::new(16., 16., 0.5), 0., -0.25 * DVec3::Z),
        cuboid(2, size, 100., 0.125 * DVec3::Z),
        cuboid(3, size, 100., 0.375 * DVec3::Z),
    ];
    for b in &mut bodies {
        b.pose.translation = turn * b.pose.translation;
        b.pose.rotation = turn;
    }
    let mut broad = BroadPhase::default();
    for tick in 1..=HZ / 2 {
        let report = broad.step_with_contact_debug(&mut bodies, DT).unwrap();
        for c in report.events.iter().chain(&report.final_contacts) {
            assert!(c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-9);
        }
        let expected = 9.81 * (1. - 0.65) * std::f64::consts::FRAC_1_SQRT_2 * tick as f64 * DT;
        for b in &bodies[1..] {
            assert!(!b.sleeping);
            assert!(
                (b.linear.dot(along) - expected).abs() < 1e-6,
                "{tick}: {b:?}"
            );
        }
    }
}
