use super::*;
use crate::{DT, Mass};

#[test]
fn coincident_ridge_rows_preserve_motion_and_resultant_impulse() {
    let solve = |split: bool, reverse: bool| {
        let mut load = body(
            2,
            DVec3::new(0.22305863361951522, 3.086904864382327, 0.5074352801814296),
            974.21875,
            DVec3::ZERO,
        );
        load.mass.inertia = DMat3::from_cols(
            DVec3::new(
                99.96126608808802,
                1.7763568394002505e-14,
                3.257116798494053e-14,
            ),
            DVec3::new(
                1.7763568394002505e-14,
                149.9545336215761,
                0.25586309486516634,
            ),
            DVec3::new(
                3.257116798494053e-14,
                0.25586309486516634,
                142.67437569567633,
            ),
        );
        load.pose.rotation = DQuat::from_xyzw(
            0.21535176640522857,
            0.012141673827139553,
            0.10389236070362315,
            0.970918417710907,
        );
        load.linear = DVec3::new(
            -0.008618024728184221,
            0.10666886866851168,
            -0.05243001110897746,
        );
        load.angular = DVec3::new(
            -0.266868210589603,
            -0.04779885785674102,
            -0.06263982373237133,
        );
        let mut bodies = [body(1, DVec3::ZERO, 0., DVec3::ZERO), load];
        let ridge = (
            DVec3::new(0.6524045247405219, 3.499999999075431, 0.25000000194640326),
            DVec3::new(0., -0.4290670935010132, 0.903272621789564),
        );
        let floor = (
            DVec3::new(
                -0.21882500312608555,
                2.8112945755479473,
                1.250102119043639e-9,
            ),
            DVec3::Z,
        );
        let mut rows: Vec<_> = [ridge, floor, ridge]
            .into_iter()
            .take(2 + usize::from(split))
            .enumerate()
            .map(|(ca, (point, normal))| Constraint {
                pair: Pair {
                    a: 0,
                    b: 1,
                    ca,
                    cb: 0,
                },
                point,
                normal,
                depth: 0.,
                j: 0.,
                friction: DVec3::ZERO,
                steady: false,
            })
            .collect();
        if reverse {
            rows.reverse();
        }
        let mut broad = BroadPhase::default();
        broad.sync(&bodies, 0.);
        let mut solver = SmallSteps::default();
        solver.rows = rows;
        solver.solve(&mut bodies, 0., &mut broad, false, &mut Report::Off);
        let rows = solver.rows;
        let mut impulses = [DVec3::ZERO; 2];
        for row in rows {
            let v = bodies[1].velocity_at(row.point);
            assert!(row.j >= 0. && row.friction.length() <= FRICTION * row.j + 1e-12);
            assert!(
                row.normal_error_mps(&bodies) < 1e-10,
                "split={split} v={v:?}"
            );
            impulses[usize::from(row.normal == DVec3::Z)] += row.normal * row.j + row.friction;
        }
        (bodies[1].linear, bodies[1].angular, impulses)
    };
    let (v, w, j) = solve(false, false);
    for reverse in [false, true] {
        for split in [false, true] {
            let (linear, angular, impulses) = solve(split, reverse);
            assert!(v.distance(linear) < 1e-10 && w.distance(angular) < 1e-10);
            for (expected, actual) in j.into_iter().zip(impulses) {
                assert!(expected.distance(actual) < 1e-8);
            }
        }
    }
}

#[test]
fn spin_about_the_contact_normal_does_not_advance_the_impact() {
    let gap = 0.0263625;
    let speed = 3.1635;
    let expected = (gap - CCD_RESERVE_M) / speed;
    for rotation in [
        DQuat::IDENTITY,
        DQuat::from_scaled_axis(DVec3::new(0.3, -0.4, 0.7)),
    ] {
        let n = rotation * DVec3::Z;
        let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        let mut load = body(2, (1. + gap) * n, 10., DVec3::ZERO);
        floor.pose.rotation = rotation;
        load.pose.rotation = rotation;
        load.linear = -speed * n;
        load.angular = 0.5 * n;
        for (a, b) in [(&floor, &load), (&load, &floor)] {
            let t = safe_interval(a, &a.colliders[0], b, &b.colliders[0], DT);
            assert!((t - expected).abs() <= 1e-13, "{t} != {expected}");
        }
    }
}

#[test]
fn rotating_impact_clock_depends_only_on_relative_motion() {
    let gap = 1. / 128.;
    let arrival = |origin, speed, reverse| {
        let mut floor = body(1, DVec3::Z * origin, 0., DVec3::ZERO);
        let mut load = body(2, DVec3::Z * (origin + 1. + gap), 10., DVec3::ZERO);
        floor.linear = DVec3::Z * speed;
        load.linear = DVec3::Z * (speed - 0.25);
        load.angular = DVec3::Y;
        let (a, b) = if reverse {
            (&load, &floor)
        } else {
            (&floor, &load)
        };
        let t = safe_interval(a, &a.colliders[0], b, &b.colliders[0], DT);
        let height = gap - 0.25 * t + 0.5 * (1. - t.cos() - t.sin());
        assert!((0.0..=RIGID_CONTACT_M).contains(&height), "{height}");
        t
    };
    for reverse in [false, true] {
        let expected = arrival(0., 0., reverse);
        // 平移量、间隙和航速都可精确表示，计时不应损失世界坐标的低位。
        for origin in [0., 524288., -524288.] {
            for speed in [-32., 0., 32.] {
                let t = arrival(origin, speed, reverse);
                assert!(
                    (t - expected).abs() <= 1e-13,
                    "{origin} {speed} {reverse}: {t} != {expected}"
                );
            }
        }
    }
}

#[test]
fn rolling_edge_reaches_both_endpoints_before_the_inelastic_solve() {
    let mut floor = body(1, -0.25 * DVec3::Z, 0., DVec3::ZERO);
    let half = DVec3::new(32., 32., 0.25);
    floor.colliders = [Collider::cuboid(-half, half)].into();
    let mut drum = body(2, 0.471982023178638 * DVec3::Z, 1., DVec3::ZERO);
    drum.pose.rotation = DQuat::from_xyzw(
        -4.278391636936238e-9,
        0.8691705497942722,
        -3.5349749313559294e-9,
        -0.4945124420783796,
    );
    drum.linear = DVec3::new(1.724727887676459, 1.907120510492785e-8, 0.10014467761587612);
    drum.angular = DVec3::new(
        -4.002021066870307e-8,
        3.6669693695214307,
        -3.4395211263201886e-9,
    );
    // 保留八棱柱截面及质心，不需要此前的支板和 87 刻载荷历史。
    let mut vertices = Vec::new();
    let mut normals = vec![DVec3::Y];
    let mut edges = Vec::new();
    let ring = [
        (3, 7),
        (-3, 7),
        (-7, 3),
        (-7, -3),
        (-3, -7),
        (3, -7),
        (7, -3),
        (7, 3),
    ];
    for (i, (x, z)) in ring.into_iter().enumerate() {
        let (xx, zz) = ring[(i + 1) % 8];
        normals.push(DVec3::new((zz - z) as f64, 0., (x - xx) as f64).normalize());
        edges.push((2 * i, 2 * i + 1));
        for y in [-4., 4.] {
            edges.push((vertices.len(), (vertices.len() + 2) % 16));
            vertices.push(DVec3::new(x as f64, y, z as f64) / 16.);
        }
    }
    let half = DVec3::new(7., 4., 7.) / 16.;
    let mut prism = Collider::cuboid(-half, half);
    prism.hull = Some(Arc::new(crate::Hull {
        vertices: vertices.into(),
        normals: normals.into(),
        edges: edges.into(),
    }));
    drum.colliders = [prism].into();
    for horizon in [0.001, 0.003, DT] {
        for (a, b) in [(&floor, &drum), (&drum, &floor)] {
            let t = safe_interval(a, &a.colliders[0], b, &b.colliders[0], horizon);
            let pose = pose_at(&drum, t);
            for y in [-0.25, 0.25] {
                let z = pose.point(DVec3::new(-0.4375, y, 0.1875)).z;
                assert!(
                    (0.0..=RIGID_CONTACT_M).contains(&z),
                    "{horizon} {t} {y} {z}"
                );
            }
        }
    }
}

#[test]
fn approaching_parallel_edges_share_the_midpoint_of_their_witnesses() {
    let cube = Collider::cuboid(DVec3::splat(-0.5), DVec3::splat(0.5));
    let angle: f64 = 0.27;
    let (sin, cos) = angle.sin_cos();
    for gap in [0., 8e-9] {
        let side = |sign: f64| {
            Shape::new(
                Pose {
                    translation: -sign * 0.5 * (cos + sin + gap) * DVec3::X,
                    rotation: DQuat::from_rotation_y(sign * angle),
                },
                &cube,
            )
        };
        let (left, right) = (side(1.), side(-1.));
        for (a, b) in [(&left, &right), (&right, &left)] {
            let plane = contact::contact_plane(a, b, DVec3::ZERO);
            let points = manifold(a, b, &plane);
            assert_eq!(points.len(), 2, "{points:?}");
            for y in [-0.5, 0.5] {
                let expected = DVec3::new(0., y, 0.5 * (cos - sin));
                assert!(
                    points.iter().any(|p| p.point.abs_diff_eq(expected, 1e-12)),
                    "{points:?}"
                );
            }
        }
    }
}

#[test]
fn nearly_vertical_side_does_not_clip_the_deeper_support_endpoint() {
    let base = Collider::cuboid(DVec3::new(-32., -32., -0.5), DVec3::new(32., 32., 0.));
    let load = Collider::cuboid(DVec3::new(-0.75, -0.5, 0.), DVec3::new(0.75, 0.5, 0.625));
    let rotation = DQuat::from_xyzw(
        1.7086598323412775e-10,
        -3.969938608212307e-6,
        4.792682602168208e-9,
        0.9999999999921199,
    );
    let offset = DVec3::new(-2.73766418708e-5, 3.724e-11, 5.9547309364e-6);
    for t in [DVec3::ZERO, DVec3::new(1.05, -1.4, 0.525)] {
        let a = Shape::new(
            Pose {
                translation: t,
                ..Pose::IDENTITY
            },
            &base,
        );
        let pose = Pose {
            rotation,
            translation: t + offset,
        };
        let b = Shape::new(pose, &load);
        for (a, b) in [(&a, &b), (&b, &a)] {
            let plane = contact::contact_plane(a, b, DVec3::ZERO);
            let points = manifold(a, b, &plane);
            assert_eq!(points.len(), 2, "{points:?}");
            for y in [-0.5, 0.5] {
                let p = pose.point(DVec3::new(-0.75, y, 0.));
                let depth = t.z - p.z;
                assert!(depth > 0. && depth < 4e-10);
                assert!(
                    points
                        .iter()
                        .any(|x| x.point.abs_diff_eq(p + depth * 0.5 * DVec3::Z, 1e-12)
                            && (x.depth - depth).abs() < 1e-12),
                    "{points:?} {p:?}"
                );
            }
        }
    }
}

#[test]
fn broad_candidate_does_not_load_a_real_gap() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z * (1. + 1.5e-8), 100., DVec3::ZERO),
    ];
    bodies[1].linear = -DVec3::Z * 1e-7;
    let mut broad = BroadPhase::default();
    assert_eq!(broad.pairs(&bodies, DT).len(), 1);
    let events = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
    assert!(events.is_empty());
    assert_eq!(bodies[1].linear, -DVec3::Z * 1e-7);
    assert!(bodies[1].pose.translation.z > 1. + 1e-8);
}

#[test]
fn debug_reads_the_whole_load_on_warm_and_cold_solves_without_mutating_motion() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., DVec3::NEG_Z * 9.81),
    ];
    for b in &mut bodies {
        b.linear = DVec3::new(0.75, 0.25, 0.);
    }
    let mut reference = bodies.clone();
    let mut observed = BroadPhase::default();
    let mut plain = BroadPhase::default();
    for tick in 0..8 {
        let report = observed.step_with_contact_debug(&mut bodies, DT).unwrap();
        let impulses = plain.step_with_diagnostics(&mut reference, DT).unwrap();
        let points = &report.final_contacts;
        assert_eq!(points.len(), 4);
        assert!(points.iter().all(|p| p.supporting), "{tick}: {points:?}");
        let carried = points.iter().map(|p| p.normal_impulse).sum::<f64>();
        assert!((carried - 100. * 9.81 * DT).abs() < 1e-9);
        assert!((carried - impulses.iter().map(|c| c.normal_impulse).sum::<f64>()).abs() < 1e-9);
        assert!(report.events.is_empty());
        for (a, b) in bodies.iter().zip(&reference) {
            assert_eq!(a.pose, b.pose);
            assert_eq!(a.linear, b.linear);
            assert_eq!(a.angular, b.angular);
            assert_eq!(a.sleeping, b.sleeping);
        }
    }
}

#[test]
fn debug_retains_ccd_impacts_without_granting_static_support() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z * 1.1, 100., DVec3::ZERO),
    ];
    bodies[1].linear = DVec3::NEG_Z * 12.;
    let mut phase = BroadPhase::default();
    let report = phase.step_with_contact_debug(&mut bodies, DT).unwrap();
    assert!(!report.truncated && !report.events.is_empty());
    assert!(report.events.iter().all(|e| e.time > 0. && e.time < DT));
    assert!(report.final_contacts.iter().all(|p| !p.supporting));
    let total: f64 = report
        .events
        .iter()
        .chain(&report.final_contacts)
        .map(|c| c.normal_impulse)
        .sum();
    assert!((total - 1200.).abs() < 1e-8);
}

#[test]
fn contact_debug_caps_final_contacts_and_marks_truncation() {
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    floor.colliders = Arc::from([Collider::cuboid(
        DVec3::new(-2048., -1., -0.5),
        DVec3::new(2048., 1., 0.5),
    )]);
    let mut bodies = Vec::with_capacity(1026);
    bodies.push(floor);
    bodies.extend((0..1025).map(|index| {
        body(
            index + 2,
            DVec3::new(index as f64 * 2., 0., 1.),
            1.,
            DVec3::NEG_Z * 9.81,
        )
    }));
    let mut broad = BroadPhase::default();
    let report = broad.step_with_contact_debug(&mut bodies, DT).unwrap();
    assert_eq!(report.final_contacts.len(), 1024);
    assert!(report.truncated);
}

#[test]
fn shallow_penetration_is_corrected_without_velocity_or_load() {
    for (depth, penetrates) in [(5e-11, false), (2e-10, true), (5e-7, true)] {
        let mut bodies = [
            body(1, DVec3::ZERO, 0., DVec3::ZERO),
            body(2, DVec3::Z * (1. - depth), 100., DVec3::ZERO),
        ];
        let [a, b] = &bodies;
        assert_eq!(
            overlaps(a.pose, &a.colliders[0], b.pose, &b.colliders[0]),
            penetrates
        );
        assert!(step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
        assert_eq!(
            bodies[1].pose.translation.z,
            if penetrates { 1. } else { 1. - depth }
        );
        assert_eq!(bodies[1].linear, DVec3::ZERO);
        assert!(!bodies[1].sleeping);
    }
}

#[test]
fn a_distant_impact_or_blocked_correction_cannot_cancel_a_local_repair() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z * (1. - 5e-7), 100., DVec3::ZERO),
        body(3, DVec3::X * 8., 0., DVec3::ZERO),
        body(4, DVec3::X * 8. + DVec3::Z * (1. - 5e-7), 100., DVec3::ZERO),
        body(5, DVec3::X * 8. + DVec3::Z * (2. - 2e-7), 0., DVec3::ZERO),
        body(6, DVec3::X * 16., 0., DVec3::ZERO),
        body(
            7,
            DVec3::X * 16. + DVec3::Z * (1. + DT * 0.875),
            100.,
            DVec3::ZERO,
        ),
    ];
    bodies[6].linear = -DVec3::Z;
    let audit = BroadPhase::default()
        .step_with_audit(&mut bodies, DT)
        .unwrap();
    assert!(audit.substeps.iter().any(|s| {
        s.time > 0.75 * DT
            && s.time < DT
            && s.sweep_pairs.is_empty()
            && s.rows
                .iter()
                .any(|r| r.net.second == 7 && r.net.normal_impulse > 0.)
    }));
    assert_eq!(bodies[1].pose.translation.z, 1.);
    assert_eq!(bodies[3].pose.translation.z, 1. - 5e-7);
    assert!(bodies[4].center().z - bodies[3].center().z > 1.);
}

#[test]
fn tilted_patch_reports_local_depth_in_both_orders() {
    let mut floor = body(1, DVec3::ZERO, 0., DVec3::ZERO);
    floor.colliders = Arc::from([Collider::cuboid(DVec3::splat(-2.), DVec3::new(2., 2., 0.5))]);
    let mut cube = body(2, DVec3::Z * 0.999, 100., DVec3::ZERO);
    let angle: f64 = 0.001;
    cube.pose.rotation = DQuat::from_rotation_y(angle);
    cube.linear = -DVec3::Z;
    for reverse in [false, true] {
        let mut bodies = [floor.clone(), cube.clone()];
        if reverse {
            bodies.reverse();
        }
        let events = settle(&mut bodies);
        assert_eq!(events.len(), 4, "{events:?}");
        for event in events {
            let x = event.point.x.signum() * 0.5;
            let depth = 0.5 - cube.center().z + 0.5 * angle.cos() + x * angle.sin();
            assert!(
                (event.penetration - depth).abs() < 1e-12,
                "{event:?} vs {depth}"
            );
            assert!((event.point.z - (0.5 - depth * 0.5)).abs() < 1e-12);
        }
    }
}

#[test]
fn eccentric_overlap_repairs_pose_not_momentum() {
    for sign in [-1., 1.] {
        let mut cube = body(2, DVec3::Z, 100., DVec3::ZERO);
        let h = DVec3::splat(0.5);
        cube.mass = Mass::cuboid(-h, h, 100.);
        cube.pose.rotation = DQuat::from_rotation_y(0.01 * sign);
        let post = body(1, DVec3::ZERO, 0., DVec3::ZERO);
        let mut bodies = [post, cube];
        let start = bodies[1].center();
        assert!(settle(&mut bodies).is_empty());
        let [base, repaired] = &bodies;
        let tilt = sign * repaired.pose.rotation.to_scaled_axis().y;
        assert!((0.0..0.009).contains(&tilt), "{repaired:?}");
        assert!((0.0..0.004).contains(&(repaired.center().z - start.z)));
        assert!(!overlaps(
            base.pose,
            &base.colliders[0],
            repaired.pose,
            &repaired.colliders[0]
        ));
        assert_eq!(repaired.linear, DVec3::ZERO);
        assert_eq!(repaired.angular, DVec3::ZERO);
        assert_eq!(base.pose, Pose::IDENTITY);
    }
}

#[test]
fn free_pair_correction_rotates_about_mass_centres_without_moving_the_combined_centre() {
    let mut bodies = [
        body(1, DVec3::ZERO, 20., DVec3::ZERO),
        body(2, DVec3::new(0.8, 0., 0.9999), 80., DVec3::ZERO),
    ];
    bodies[0].mass.center.x = -0.1;
    let center = |pair: &[Body]| pair[0].center() * 0.2 + pair[1].center() * 0.8;
    let start = center(&bodies);
    assert!(settle(&mut bodies).is_empty());
    assert!(center(&bodies).distance(start) < 1e-13);
    for b in &bodies {
        assert!(b.pose.rotation.to_scaled_axis().y > 1e-6, "{b:?}");
        assert_eq!(b.angular, DVec3::ZERO);
        assert_eq!(b.linear, DVec3::ZERO);
    }
}

#[test]
fn loaded_rest_tracks_the_moving_base_until_removal() {
    for sign in [-1., 1.] {
        let origin = DVec3::splat(sign * 1e6);
        let motion = DVec3::X * (100. * sign);
        let mut bodies = [
            body(1, origin, 0., DVec3::ZERO),
            body(2, origin + DVec3::Z, 100., -DVec3::Z * 9.81),
        ];
        bodies[0].linear = motion;
        bodies[1].linear = motion;
        let mut broad = BroadPhase::default();
        for _ in 0..60 {
            broad.step(&mut bodies, DT).unwrap();
            assert!(bodies[1].sleeping);
            assert_eq!(bodies[1].linear, motion);
            assert_eq!(bodies[1].angular, DVec3::ZERO);
            assert_eq!(bodies[1].center() - bodies[0].center(), DVec3::Z);
        }
        bodies[0].pose.translation -= DVec3::Z;
        broad.step(&mut bodies, DT).unwrap();
        assert!(!bodies[1].sleeping);
        assert_eq!(bodies[1].linear, motion - DVec3::Z * (9.81 * DT));
    }
}

fn settle(bodies: &mut [Body]) -> Vec<ContactDiagnostic> {
    settle_observed(bodies).0
}

fn settle_observed(bodies: &mut [Body]) -> (Vec<ContactDiagnostic>, Vec<bool>) {
    let mut broad = BroadPhase::default();
    broad.substep_dt = DT;
    let mut solver = SmallSteps::default();
    collect_contacts(&mut broad, bodies, &mut solver.rows);
    solver.solve(bodies, 0., &mut broad, true, &mut Report::Off);
    let state: Vec<_> = bodies.iter().map(SolverBody::of).collect();
    block::correct_pose(&solver.rows, bodies, &state);
    (solver.impulses().to_vec(), solver.balanced)
}

#[test]
fn two_supports_require_a_common_rest_velocity_in_either_order() {
    for (sign, common) in [(-1., false), (1., false), (-1., true), (1., true)] {
        let mut cargo = body(1, DVec3::Z, 100., -DVec3::Z * 9.81);
        cargo.linear = cargo.gravity * DT;
        let support = |id, x| {
            let mut deck = body(id, DVec3::X * x, 0., DVec3::ZERO);
            let h = DVec3::new(0.1875, 0.5, 0.5);
            deck.colliders = Arc::from([Collider::cuboid(-h, h)]);
            deck.linear = DVec3::X * (x * 1e-8);
            deck
        };
        let mut bodies = [support(2, 0.25 * sign), cargo, support(3, -0.25 * sign)];
        if common {
            bodies[2].linear = bodies[0].linear;
        }
        let events = settle(&mut bodies);
        assert!(events.iter().any(|c| c.first == 2));
        assert!(events.iter().any(|c| c.second == 3));
        assert_eq!(bodies[1].sleeping, common, "{:?}", bodies[1]);
        if common {
            assert_eq!(bodies[1].linear, bodies[0].linear);
        }
    }
}

#[test]
fn a_sliding_contact_prevents_rest_on_another_support() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 9.81),
        body(3, DVec3::Z * 2., 1., DVec3::ZERO),
    ];
    bodies[1].linear = bodies[1].gravity * DT;
    bodies[2].linear = DVec3::new(0.2, 0., -0.001);
    let (events, balanced) = settle_observed(&mut bodies);
    assert!(events.iter().any(|c| c.first == 1));
    assert!(events.iter().any(|c| c.second == 3));
    assert!(bodies[2].linear.x > 0.1);
    assert!(!balanced[1] && !bodies[1].sleeping);
}

#[test]
fn a_saturated_row_without_slip_allows_static_rest() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 9.81),
    ];
    bodies[1].linear = DVec3::new(0.104, 0., -9.81 * DT);
    let (events, balanced) = settle_observed(&mut bodies);
    assert!(
        events
            .iter()
            .any(|c| c.friction_impulse.length() >= REST_FRICTION_LIMIT * c.normal_impulse),
        "{events:?}"
    );
    assert!(balanced[1] && !bodies[1].sleeping, "{:?}", bodies[1]);
    assert_eq!(bodies[1].linear, DVec3::ZERO);
    assert_eq!(bodies[1].angular, DVec3::ZERO);
}

#[test]
fn weak_gravity_does_not_cancel_slow_separation() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., -DVec3::Z * 1e-8),
    ];
    bodies[1].sleeping = true;
    bodies[1].linear.z = 3e-9;
    assert!(step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
    assert!(!bodies[1].sleeping);
    assert_eq!(bodies[1].linear.z, 3e-9 - DT * 1e-8);
    assert!(bodies[1].center().z > 1.);
}

#[test]
fn reverse_pressure_chain_needs_a_loaded_path_and_balanced_tip_speed() {
    const TOP: usize = 256;
    const MID: usize = TOP / 2;
    let mut bodies = vec![body(1, DVec3::ZERO, 0., DVec3::ZERO)];
    let mut contacts = Vec::new();
    for k in 1..=TOP {
        let mut cargo = body(k as u64 + 1, DVec3::Z * k as f64, 1., -DVec3::Z * 9.81);
        if k == MID {
            let h = DVec3::new(512., 0.5, 0.5);
            cargo.colliders = Arc::from([Collider::cuboid(-h, h)]);
            cargo.mass = Mass::cuboid(-h, h, 1.);
        }
        bodies.push(cargo);
        contacts.push(Constraint {
            pair: Pair {
                a: k - 1,
                b: k,
                ca: 0,
                cb: 0,
            },
            point: DVec3::Z * (k as f64 - 0.5),
            normal: DVec3::Z,
            depth: 0.,
            j: (TOP + 1 - k) as f64 * DT * 9.81,
            friction: DVec3::ZERO,
            steady: true,
        });
    }
    let mut broad = BroadPhase::default();
    broad.sync(&bodies, DT);
    broad.substep_dt = DT;
    let mut incoming = bodies.clone();
    for b in &mut incoming {
        b.linear = b.linear_after_gravity(DT);
    }
    for (loaded, spin, supported) in [(true, 0., TOP), (false, 0., MID - 1), (true, 1e-14, 0)] {
        let group: Vec<_> = (0..TOP).rev().collect();
        incoming[MID].angular = spin * DVec3::Z;
        assert_eq!(
            support::Chains::base(&group, &contacts, &incoming, &broad),
            (spin == 0.).then_some(0)
        );
        let mut state: Vec<_> = bodies.iter().map(SolverBody::of).collect();
        let mut chains = support::Chains::default();
        chains.push(0, group);
        contacts[MID - 1].j = if loaded {
            (TOP + 1 - MID) as f64 * DT * 9.81
        } else {
            0.
        };
        bodies[MID].angular = spin * DVec3::Z;
        chains.certify(&contacts, &bodies, &mut state, &broad);
        for (k, s) in state.iter().enumerate().skip(1) {
            assert_eq!(
                matches!(s.rest, Rest::Chain(0)),
                k <= supported,
                "layer={k}"
            );
        }
    }
}

#[test]
fn weak_support_preserves_long_arm_tip_speed_and_short_arm_spin() {
    for sign in [-1., 1.] {
        for (arm, spin) in [(512., 5e-9), (0.125, 2e-8)] {
            let mut post = body(1, -DVec3::Z * 0.5, 0., DVec3::ZERO);
            let mut rod = body(2, DVec3::Z * 0.125, 100., -DVec3::Z * 1e-8);
            let h = DVec3::new(arm, 0.125, 0.125);
            let p = DVec3::new(0.0625, 0.0625, 0.5);
            post.colliders = Arc::from([Collider::cuboid(-p, p)]);
            rod.colliders = Arc::from([Collider::cuboid(-h, h)]);
            rod.mass = Mass::cuboid(-h, h, 100.);
            rod.angular.z = spin * sign;
            let mut bodies = [post, rod];
            let events = step_with_diagnostics(&mut bodies, DT).unwrap();
            assert!(!events.is_empty());
            let rod = &bodies[1];
            assert!(!rod.sleeping);
            let tip = rod.velocity_at(rod.center() + arm * DVec3::X);
            assert!(sign * (tip.y - rod.linear.y) > 0.9 * arm * spin, "{rod:?}");
        }
    }
}

#[test]
fn a_continuous_push_above_static_friction_accumulates_below_rest_speed() {
    let acceleration = DVec3::new(1e-7, 0., -1e-7);
    let mut bodies = [
        body(1, DVec3::Z, 100., acceleration),
        body(2, DVec3::ZERO, 0., DVec3::ZERO),
    ];
    for tick in 1..=8 {
        assert!(!step_with_diagnostics(&mut bodies, DT).unwrap().is_empty());
        let cargo = &bodies[0];
        assert!(!cargo.sleeping);
        assert!(cargo.linear.x > tick as f64 * DT * 3e-8, "{cargo:?}");
        assert!(cargo.linear.x < 1e-8);
    }
}

#[test]
fn small_speed_updates_still_transmit_the_full_heavy_stack_impulse() {
    let mut bodies = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 1e5, DVec3::ZERO),
        body(3, DVec3::Z * 2., 1e5, DVec3::ZERO),
    ];
    bodies[1].linear.z = -5e-8;
    bodies[2].linear.z = -5e-8;
    let events = step_with_diagnostics(&mut bodies, DT).unwrap();
    for (id, expected) in [(2, 0.01), (3, 0.005)] {
        let impulse: f64 = events
            .iter()
            .filter(|c| c.second == id)
            .map(|c| c.normal_impulse)
            .sum();
        assert!((impulse - expected).abs() < 1e-7, "{impulse}");
    }
    for c in events {
        let a = &bodies[c.first as usize - 1];
        let b = &bodies[c.second as usize - 1];
        let normal_speed = (b.velocity_at(c.point) - a.velocity_at(c.point)).dot(c.normal);
        assert!(normal_speed.abs() < 1e-12, "{normal_speed}");
    }
}

#[test]
fn convergence_samples_are_local_to_each_solve_and_do_not_affect_motion() {
    let mut original = [
        body(1, DVec3::ZERO, 0., DVec3::ZERO),
        body(2, DVec3::Z, 100., DVec3::ZERO),
    ];
    original[1].linear = DVec3::Z;
    let mut broad = BroadPhase::default();
    let reports = broad.step_with_convergence(&mut original, DT).unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].time, 0.);
    assert_eq!(reports[0].max_normal_error_mps, 0.);
    assert_eq!(reports[0].iterations, 0);
    assert!(reports[0].stopped_by_delta);

    original[1].linear = -DVec3::Z * 2.;
    let mut measured = original.clone();
    let reports = broad.step_with_convergence(&mut measured, DT).unwrap();
    let events = step_with_diagnostics(&mut original, DT).unwrap();
    assert!(!events.is_empty());
    assert_eq!(reports[0].time, events[0].time);
    assert!((reports[0].time - DT * 0.5).abs() <= RIGID_CONTACT_M / 2.);
    assert_eq!(reports.len(), 3, "{reports:?}");
    assert_eq!(reports[1].time, DT * 0.5);
    assert_eq!(reports[2].time, DT * 0.75);
    for s in reports {
        assert_eq!(s.constraints, 4);
        assert!(s.stopped_by_delta && s.last_delta_mps < SOLVER_DELTA_MPS);
        assert!(s.max_normal_error_mps < 1e-12);
    }
    for (a, b) in original.iter().zip(measured) {
        assert_eq!(a.pose, b.pose);
        assert_eq!(a.linear, b.linear);
        assert_eq!(a.angular, b.angular);
        assert_eq!(a.sleeping, b.sleeping);
    }
}

#[test]
fn repeated_small_impulses_accumulate_in_free_flight() {
    let mut b = body(1, DVec3::ZERO, 1e8, DVec3::ZERO);
    let mut broad = BroadPhase::default();
    let ticks = 3600 * crate::HZ;
    let dv = 1000. * DT / b.mass.kg;
    for _ in 0..ticks {
        b.linear.x += dv;
        broad.step(std::slice::from_mut(&mut b), DT).unwrap();
    }
    let speed = dv * ticks as f64;
    assert!((b.linear.x - speed).abs() < 1e-12);
    assert!((b.pose.translation.x - speed * (ticks + 1) as f64 * DT * 0.5).abs() < 1e-8);
    assert!(!b.sleeping);
}
