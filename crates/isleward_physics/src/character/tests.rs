use super::*;
use crate::{Hull, Mass};
use glam::DQuat;
use std::sync::Arc;

fn box_body(id: u64, min: DVec3, max: DVec3, mass: f64, prescribed: bool) -> Body {
    let inertia = DMat3::from_diagonal(DVec3::splat((mass.max(1.0) * 0.2).max(1.0e-4)));
    Body {
        id,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass {
            kg: mass,
            center: DVec3::ZERO,
            inertia,
        },
        colliders: Arc::from([Collider::cuboid(min, max)]),
        prescribed,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

fn floor() -> Body {
    box_body(
        1,
        DVec3::new(-10.0, -10.0, -0.2),
        DVec3::new(10.0, 10.0, 0.0),
        0.0,
        true,
    )
}

fn slope_45() -> Body {
    let vertices = vec![
        DVec3::new(-2.0, -1.0, 0.0),
        DVec3::new(2.0, -1.0, 0.0),
        DVec3::new(2.0, 1.0, 0.0),
        DVec3::new(-2.0, 1.0, 0.0),
        DVec3::new(-1.0, -1.0, 1.0),
        DVec3::new(3.0, -1.0, 1.0),
        DVec3::new(3.0, 1.0, 1.0),
        DVec3::new(-1.0, 1.0, 1.0),
    ];
    let normals = vec![
        DVec3::new(-1.0, 0.0, 1.0).normalize(),
        DVec3::new(1.0, 0.0, -1.0).normalize(),
        DVec3::Z,
        -DVec3::Z,
        DVec3::Y,
        -DVec3::Y,
    ];
    let edges = vec![
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let collider = Collider {
        min: DVec3::new(-2.0, -1.0, 0.0),
        max: DVec3::new(3.0, 1.0, 1.0),
        hull: Some(Arc::new(Hull {
            vertices: vertices.into_boxed_slice(),
            normals: normals.into_boxed_slice(),
            edges: edges.into_boxed_slice(),
        })),
    };
    let mut body = box_body(3, DVec3::ZERO, DVec3::ONE, 0.0, true);
    body.colliders = Arc::from([collider]);
    body
}

fn tick(c: &mut Character, bodies: &mut [Body], control: Control, dt: f64) {
    c.step(bodies, control, DVec3::new(0.0, 0.0, -9.8), dt)
        .unwrap();
}

#[test]
fn correction_requeries_unvisited_shapes_and_bodies_in_original_order() {
    let ceiling = Collider::cuboid(DVec3::new(-2., -2., 1.73), DVec3::new(2., 2., 2.));
    for shared in [false, true] {
        let mut bodies = vec![floor()];
        if shared {
            let mut shapes = bodies[0].colliders.to_vec();
            for i in 0..64 {
                let p = DVec3::Y * (10. * f64::from(i + 1));
                shapes.push(Collider::cuboid(p, p + DVec3::ONE));
            }
            shapes.push(ceiling.clone());
            bodies[0].colliders = shapes.into();
        } else {
            bodies.push(box_body(2, ceiling.min, ceiling.max, 0., true));
        }
        let mut actor = Character::new(DVec3::NEG_Z * 0.15);
        let mut broad = BroadPhase::default();
        broad.sync(&bodies, 0.);
        let mut sweep = Sweep::new(&mut broad, 0.);
        let mut contacts = Vec::new();
        sweep.contacts(&mut actor, &mut bodies, None, |_, i, _, _, hit| {
            contacts.push((i, hit.normal))
        });
        assert_eq!(
            contacts,
            [(0, DVec3::Z), (usize::from(!shared), DVec3::NEG_Z)]
        );
    }
}

#[test]
fn capsule_sees_the_union_normal_at_box_and_hull_seams_but_not_real_lips() {
    let x = DVec3::X;
    let y = DVec3::Y;
    let z = DVec3::Z;
    for slope in [false, true] {
        let (mut base, point, n) = if slope {
            (slope_45(), -1.5 * x + 0.5 * z, (z - x).normalize())
        } else {
            (box_body(1, -x - y - z, x + y, 0., true), DVec3::ZERO, z)
        };
        let half = |side: f64| {
            let mut c = base.colliders[0].clone();
            c.min.y += side;
            c.max.y += side;
            if let Some(h) = &mut c.hull {
                for p in &mut Arc::make_mut(h).vertices {
                    p.y += side;
                }
            }
            c
        };
        let tiles = [half(-1.), half(1.)];
        for offset in [-0.0625, 0.0625] {
            let start = point + (RADIUS - 0.015) * n + offset * y - RADIUS * z;
            for open in [true, false] {
                for reverse in [false, true] {
                    let mut pieces = if open {
                        vec![tiles[usize::from(offset < 0.)].clone()]
                    } else {
                        tiles.to_vec()
                    };
                    if reverse {
                        pieces.reverse();
                    }
                    base.colliders = pieces.into();
                    let mut actor = Character::new(start);
                    actor.velocity = -4. * n;
                    let bodies = std::slice::from_mut(&mut base);
                    let mut tree = BroadPhase::default();
                    tree.sync(bodies, 0.);
                    let mut sweep = Sweep::new(&mut tree, 0.);
                    actor.resolve(&mut sweep, bodies, 0.);
                    let expected = if open {
                        start + RADIUS * z - point
                    } else {
                        (RADIUS - 0.015) * n
                    };
                    let normal = expected.normalize();
                    let velocity = -4. * n + 4. * n.dot(normal) * normal;
                    let feet = start + normal * (RADIUS + SKIN - expected.length());
                    assert!(
                        actor.velocity.distance(velocity) < 1e-10,
                        "{slope} {offset} {open} {reverse}: {:?} vs {velocity:?}",
                        actor.velocity
                    );
                    assert!(actor.feet.distance(feet) < 1e-10);
                }
            }
        }
    }
}

#[test]
fn a_distant_high_speed_body_still_controls_the_original_substep_limit() {
    let mut body = floor();
    body.pose.translation = DVec3::Y * 1000.;
    body.linear = DVec3::X * 100_000.;
    let mut actor = Character::new(DVec3::ZERO);
    let result = actor.step_indexed(
        &mut BroadPhase::default(),
        &mut [body],
        Control::default(),
        DVec3::ZERO,
        crate::DT,
    );
    assert_eq!(
        result.unwrap_err(),
        "character sweep exceeds 32768 substeps"
    );
}

#[test]
fn z_up_walk_lands_and_stays_supported() {
    let mut c = Character::new(DVec3::new(0.0, 0.0, 2.0));
    let mut b = [floor()];
    for _ in 0..90 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
    }
    assert!(c.feet.z.abs() < 0.01, "{:?}", c.feet);
    assert_eq!(c.support.unwrap().body, 1);
    assert_eq!(c.eye().z, c.feet.z + EYE_HEIGHT);
}

#[test]
fn capsule_axis_is_vertical_in_world_even_under_a_rotated_lintel() {
    let pose = Pose {
        translation: DVec3::ZERO,
        rotation: DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
    };
    let lintel = Collider::cuboid(DVec3::new(-2., -1., -1.), DVec3::new(-1.75, 1., 1.));
    let mut c = Character::new(DVec3::ZERO);
    assert!(c.overlaps(pose, &lintel));
    c.feet.z = -0.05;
    assert!(!c.overlaps(pose, &lintel));
    let contact = contact(c.feet, pose, &lintel, CONTACT_MARGIN).unwrap();
    assert!(contact.normal.abs_diff_eq(-DVec3::Z, 1e-10));
    assert!(contact.depth.abs() < 1e-10);
}

#[test]
fn moving_step_does_not_preempt_the_climb_with_a_side_impulse() {
    let walk = |velocity: DVec3| {
        let mut c = Character::new(DVec3::new(0.3, -3.75, 0.));
        c.velocity = velocity;
        let mut b = [
            floor(),
            box_body(
                2,
                DVec3::new(-0.75, -1.125, 0.),
                DVec3::new(1.625, 1.25, 0.25),
                0.,
                true,
            ),
        ];
        for body in &mut b {
            body.linear = velocity;
        }
        let mut result = Vec::new();
        for frame in 0..77 {
            let direction = if (2..51).contains(&frame) {
                DVec3::Y
            } else {
                DVec3::ZERO
            };
            tick(
                &mut c,
                &mut b,
                Control {
                    direction,
                    ..Control::default()
                },
                crate::DT,
            );
            crate::solver::step(&mut b, crate::DT).unwrap();
            c.finish(&mut b).unwrap();
            assert!(c.feet.z <= 0.25 + CONTACT_MARGIN, "frame {frame}: {c:?}");
            assert!(c.velocity.z < 1e-6, "uncommanded jump at {frame}: {c:?}");
            result.push((
                b[0].pose.local(c.feet),
                c.velocity - velocity,
                c.support.map(|s| s.body),
            ));
        }
        assert_eq!(c.support.unwrap().body, 2);
        result
    };
    let reference = walk(DVec3::ZERO);
    for v in [DVec3::new(0.75, 0.25, 0.), DVec3::new(-2., -4., 0.)] {
        for (frame, ((p, u, id), &(q, w, owner))) in walk(v).into_iter().zip(&reference).enumerate()
        {
            assert!(
                p.abs_diff_eq(q, 1e-7) && u.abs_diff_eq(w, 1e-7) && id == owner,
                "frame {frame}: {p} {q} {u} {w} {id:?} {owner:?}"
            );
        }
    }
}

#[test]
fn crossing_a_supported_step_never_launches_the_player_at_the_lip() {
    for height in [crate::CELL, 2. * crate::CELL, STEP_HEIGHT] {
        for speed in [WALK_SPEED, RUN_SPEED] {
            for phase in 0..12 {
                let start = -0.6 - speed * crate::DT * f64::from(phase) / 12.;
                let mut c = Character::new(DVec3::X * start);
                let mut b = [
                    floor(),
                    box_body(
                        2,
                        DVec3::new(0., -1., 0.),
                        DVec3::new(3., 1., height),
                        1200.,
                        false,
                    ),
                ];
                b[1].mass = Mass::cuboid(b[1].colliders[0].min, b[1].colliders[0].max, 1200.);
                b[1].gravity = DVec3::NEG_Z * 9.8;
                let mut loaded = false;
                for frame in 0..25 {
                    let jump = matches!(c.stride, Stride::Crossing { .. }) && c.support.is_none();
                    tick(
                        &mut c,
                        &mut b,
                        Control {
                            direction: DVec3::X,
                            run: speed == RUN_SPEED,
                            jump,
                        },
                        crate::DT,
                    );
                    crate::solver::step(&mut b, crate::DT).unwrap();
                    c.finish(&mut b).unwrap();
                    let on_top = c.support.is_some_and(|s| s.body == 2);
                    assert!(
                        b[1].pose.local(c.feet).z <= height + CONTACT_MARGIN && (!loaded || on_top),
                        "{height}m at {speed}m/s phase {phase} frame {frame}: {c:?}"
                    );
                    loaded = on_top;
                }
                assert!(
                    loaded && c.feet.x > 0.3,
                    "{height}m at {speed}m/s phase {phase}: {c:?}"
                );
            }
        }
    }
}

#[test]
fn high_speed_motion_does_not_cross_wall_and_caps_speed() {
    let mut c = Character::new(DVec3::new(-2.0, 0.0, 0.0));
    c.velocity = DVec3::new(180.0, 0.0, 0.0);
    let wall = box_body(
        2,
        DVec3::new(0.0, -2.0, 0.0),
        DVec3::new(0.1, 2.0, 3.0),
        0.0,
        true,
    );
    let mut b = [floor(), wall];
    for _ in 0..4 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
    }
    assert!(c.feet.x <= -RADIUS + 0.02, "{:?}", c.feet);
    tick(
        &mut c,
        &mut b,
        Control {
            direction: DVec3::X,
            run: true,
            jump: false,
        },
        1.0 / 60.0,
    );
    assert!(c.velocity.truncate().length() <= RUN_SPEED + 0.1);
}

#[test]
fn can_step_on_375mm_obstacle_and_not_through_tall_wall() {
    let mut c = Character::new(DVec3::new(-0.31, 0.0, 0.0));
    let step = box_body(
        2,
        DVec3::new(0.0, -1.0, 0.0),
        DVec3::new(1.0, 1.0, STEP_HEIGHT),
        0.0,
        true,
    );
    let mut b = [floor(), step];
    c.support = Some(Support {
        body: 1,
        point: DVec3::ZERO,
        normal: DVec3::Z,
    });
    c.support_load = 10.0;
    for _ in 0..45 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                run: false,
                jump: false,
            },
            1.0 / 60.0,
        );
        if c.feet.x > 0.5 {
            break;
        }
    }
    assert!(c.feet.x > 0.4, "{:?}", c.feet);
    assert!(c.feet.z >= STEP_HEIGHT - 0.01, "{:?}", c.feet);
}

#[test]
fn convex_45_degree_slope_supports_character() {
    let mut b = [floor(), slope_45()];
    let mut c = Character::new(DVec3::new(-0.8, 0.0, 0.0));
    c.support = Some(Support {
        body: 1,
        point: DVec3::ZERO,
        normal: DVec3::Z,
    });
    c.support_load = 1.0;
    for _ in 0..60 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                run: false,
                jump: false,
            },
            1.0 / 60.0,
        );
    }
    assert!(c.feet.x > 0.0, "{:?}", c.feet);
    assert!(c.feet.z > 0.4, "{:?}", c.feet);
}

#[test]
fn can_pass_clear_doorway_but_low_lintel_blocks_capsule() {
    let door_scene = |lintel_bottom: f64| {
        let left = box_body(
            2,
            DVec3::new(-0.1, -2.0, 0.0),
            DVec3::new(0.1, -0.5, 2.2),
            0.0,
            true,
        );
        let right = box_body(
            3,
            DVec3::new(-0.1, 0.5, 0.0),
            DVec3::new(0.1, 2.0, 2.2),
            0.0,
            true,
        );
        let lintel = box_body(
            4,
            DVec3::new(-0.1, -0.5, lintel_bottom),
            DVec3::new(0.1, 0.5, 2.4),
            0.0,
            true,
        );
        [floor(), left, right, lintel]
    };
    let walk = |bodies: &mut [Body]| {
        let mut c = Character::new(DVec3::new(-2.0, 0.0, 0.0));
        for _ in 0..150 {
            tick(
                &mut c,
                bodies,
                Control {
                    direction: DVec3::X,
                    ..Control::default()
                },
                1.0 / 60.0,
            );
        }
        c
    };
    let mut clear = door_scene(2.0);
    let passed = walk(&mut clear);
    assert!(passed.feet.x > 1.0, "clear doorway: {passed:?}");

    let mut blocked = door_scene(1.6);
    let stopped = walk(&mut blocked);
    assert!(stopped.feet.x < -RADIUS + 0.05, "low lintel: {stopped:?}");
}

#[test]
fn character_walks_up_and_down_45_degree_slope() {
    let mut b = [floor(), slope_45()];
    let mut c = Character::new(DVec3::new(-1.8, 0.0, 0.0));
    for _ in 0..75 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                ..Control::default()
            },
            1.0 / 60.0,
        );
    }
    let high = c.feet;
    assert!(high.x > -0.2 && high.z > 0.75, "uphill: {c:?}");
    c = Character::new(DVec3::new(-1.5, 0.0, 0.5));
    c.support = Some(Support {
        body: 3,
        point: DVec3::new(-1.5, 0.0, 0.5),
        normal: DVec3::new(-1.0, 0.0, 1.0).normalize(),
    });
    c.support_load = 10.0;
    for _ in 0..8 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: -DVec3::X,
                ..Control::default()
            },
            1.0 / 60.0,
        );
    }
    assert!(
        c.feet.x < -1.7 && c.feet.z < 0.3,
        "downhill from {high:?}: {c:?}"
    );
    assert!(c.support.is_some(), "downhill support: {c:?}");
}

#[test]
fn slope_round_trip_continuously_climbs_reverses_descends_and_stops_at_foot() {
    let mut b = [floor(), slope_45()];
    let mut c = Character::new(DVec3::new(-3.0, 0.0, 0.0));
    let mut reached_top = false;
    for _ in 0..150 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                ..Control::default()
            },
            1.0 / 60.0,
        );
        c.finish(&mut b).unwrap();
        if c.feet.x > 0.5 && c.support.is_some() {
            reached_top = true;
            break;
        }
    }
    assert!(reached_top && c.feet.z > 0.99, "uphill: {c:?}");
    let mut reached_foot = false;
    for _ in 0..180 {
        let previous = c;
        tick(
            &mut c,
            &mut b,
            Control {
                direction: -DVec3::X,
                ..Control::default()
            },
            1.0 / 60.0,
        );
        c.finish(&mut b).unwrap();
        if previous.support.is_none() && c.support.is_none() {
            assert!(
                (c.velocity.z - previous.velocity.z + 9.8 / 60.0).abs() < 1.0e-8,
                "airborne gravity: previous={previous:?}, current={c:?}"
            );
        }
        assert!(c.feet.z > -0.01, "fell through floor: {c:?}");
        if c.feet.x < -2.5 && c.support.is_some() {
            reached_foot = true;
            break;
        }
    }
    assert!(reached_foot, "downhill: {c:?}");
    for _ in 0..60 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
        c.finish(&mut b).unwrap();
    }
    assert_eq!(c.support.unwrap().body, 1);
    assert!(
        c.feet.z.abs() < 0.01 && c.velocity.length() < 0.01,
        "foot: {c:?}"
    );
}

#[test]
fn support_point_and_normal_are_stored_in_rotated_base_local_frame() {
    let mut platform = box_body(
        1,
        DVec3::new(-2.0, -2.0, -0.2),
        DVec3::new(2.0, 2.0, 0.0),
        0.0,
        true,
    );
    platform.pose.rotation = DQuat::from_rotation_y(0.35);
    let mut c = Character::new(platform.pose.point(DVec3::ZERO));
    for _ in 0..8 {
        tick(
            &mut c,
            std::slice::from_mut(&mut platform),
            Control::default(),
            1.0 / 60.0,
        );
    }
    let support = c.support.expect("tilted platform support");
    assert_eq!(support.body, 1);
    assert!(support.normal.distance(DVec3::Z) < 1.0e-6, "{support:?}");
    assert!(support.point.z.abs() < 0.01, "{support:?}");
}

fn jump_platform(id: u64, kg: f64) -> Body {
    let lo = DVec3::new(-0.5, -0.5, 0.);
    let hi = DVec3::new(0.5, 0.5, 1.);
    let mut platform = box_body(id, lo, hi, kg, false);
    platform.mass = Mass::cuboid(lo, hi, kg);
    platform
}

fn jump_from_top(bodies: &mut [Body], x: f64, direction: DVec3) -> Character {
    let top = bodies.last().unwrap();
    let point = DVec3::new(x, 0., 1.);
    let mut c = Character::new(top.pose.point(point));
    c.support = Some(Support {
        body: top.id,
        point,
        normal: DVec3::Z,
    });
    c.support_load = 1.;
    c.step(
        bodies,
        Control {
            direction,
            jump: true,
            run: false,
        },
        DVec3::ZERO,
        crate::DT,
    )
    .unwrap();
    assert!(c.support.is_none());
    c
}

#[test]
fn jumping_from_a_stack_transfers_the_launch_impulse_once() {
    for (count, kg, x, direction) in [
        (1, 1., 0., DVec3::ZERO),
        (1, 1., 0.375, DVec3::ZERO),
        (8, 200., 0., DVec3::ZERO),
        (4, 20., 0.25, DVec3::ZERO),
        (1, 200., 0.25, DVec3::X),
        (1, 200., 0.25, -DVec3::X),
    ] {
        let mut bodies = vec![floor()];
        for i in 0..count {
            let mut b = jump_platform(2 + i as u64, kg);
            b.pose.translation.z = i as f64;
            b.sleeping = true;
            bodies.push(b);
        }
        let c = jump_from_top(&mut bodies, x, direction);
        let impulse = c.mass * c.velocity;
        assert!(
            (c.velocity.z - JUMP_SPEED).abs() < 1e-8,
            "{count} {kg} {x} {direction:?} {:?}",
            c.velocity
        );
        assert!(
            (c.feet.z - count as f64 - JUMP_SPEED * crate::DT).abs() < 1e-8,
            "{count} {kg} {x} {direction:?} {:?}",
            c.feet
        );
        assert!(
            bodies[1..count]
                .iter()
                .all(|b| b.sleeping && b.linear == DVec3::ZERO && b.angular == DVec3::ZERO)
        );
        let top = &bodies[count];
        assert!(!top.sleeping);
        assert!((kg * top.linear + impulse).length() < 1e-9);
        assert!(
            (top.mass.inertia * top.angular + DVec3::new(x, 0., 0.5).cross(impulse)).length()
                < 1e-9
        );
        let rows = crate::solver::step_with_diagnostics(&mut bodies, crate::DT).unwrap();
        let load: f64 = rows
            .iter()
            .filter(|r| r.first == 1)
            .map(|r| r.normal_impulse)
            .sum();
        assert!(
            (load - impulse.z).abs() < 1e-7,
            "{count} {kg} {x} {direction:?} {load} {impulse:?}"
        );
    }
}

#[test]
fn jump_recoil_accounts_for_free_translation_and_rotation() {
    for x in [0., 0.25] {
        let mut deck = floor();
        deck.pose.translation.z = -0.001;
        let mut bodies = [deck, jump_platform(2, 120.)];
        let c = jump_from_top(&mut bodies, x, DVec3::ZERO);
        let impulse = JUMP_SPEED / (1. / c.mass + 1. / 120. + x * x / 20.);
        assert!((c.velocity.z - impulse / c.mass).abs() < 1e-10);
        assert!((bodies[1].linear.z + impulse / 120.).abs() < 1e-10);
        assert!((bodies[1].angular.y - x * impulse / 20.).abs() < 1e-10);
    }
}

#[test]
fn a_free_stack_recoils_with_its_combined_mass() {
    for (bottom, top) in [(120., 120.), (200., 1.), (1., 200.)] {
        let mut bodies = [jump_platform(1, bottom), jump_platform(2, top)];
        bodies[1].pose.translation.z = 1.;
        let c = jump_from_top(&mut bodies, 0., DVec3::ZERO);
        let impulse = JUMP_SPEED / (1. / c.mass + 1. / (bottom + top));
        assert!(
            (c.mass * c.velocity.z - impulse).abs() < 1e-8,
            "{bottom} {top} {c:?}"
        );
        assert_eq!(bodies[0].linear, DVec3::ZERO);
        crate::solver::step(&mut bodies, crate::DT).unwrap();
        for body in &bodies {
            assert!((body.linear.z + impulse / (bottom + top)).abs() < 1e-9);
        }
    }
}

#[test]
fn jumping_on_an_overhang_allows_rotation_about_the_deck_edge() {
    let mut deck = floor();
    deck.pose.translation.x = -10.;
    let mut bodies = [deck, jump_platform(2, 120.)];
    let x = 0.375;
    let c = jump_from_top(&mut bodies, x, DVec3::ZERO);
    let pivot_inertia = 20. + 120. * 0.5_f64.powi(2);
    let impulse = JUMP_SPEED / (1. / c.mass + x * x / pivot_inertia);
    assert!((c.mass * c.velocity.z - impulse).abs() < 1e-8, "{c:?}");
    crate::solver::step(&mut bodies, crate::DT).unwrap();
    assert!(bodies[1].angular.y > 0.);
}

#[test]
fn launch_uses_both_bearings_but_not_a_side_wall_or_a_gap() {
    let left = box_body(
        1,
        DVec3::new(-0.5, -0.5, -1.),
        DVec3::new(-0.25, 0.5, 0.),
        0.,
        true,
    );
    let mut right = left.clone();
    right.id = 2;
    right.pose.translation.x = 0.75;
    let wall = box_body(
        3,
        DVec3::new(0.5, -0.5, 0.),
        DVec3::new(1., 0.5, 1.),
        0.,
        true,
    );
    let mut bodies = [left, right, wall, jump_platform(4, 120.)];
    let mut broad = BroadPhase::default();
    broad.sync(&bodies, 0.);
    let recoil = |broad: &BroadPhase, bodies: &[Body]| {
        bearing::reaction(broad, bodies, 3, DVec3::Z)
            .unwrap()
            .inverse_mass()
    };
    assert_eq!(recoil(&broad, &bodies), 0.);
    for leg in &mut bodies[..2] {
        leg.pose.translation.z = -0.001;
    }
    broad.sync(&bodies, 0.);
    assert!((recoil(&broad, &bodies) - 1. / 120.).abs() < 1e-12);
}

#[test]
fn landing_reacts_only_on_the_body_touched_by_the_capsule() {
    let mut bodies = [jump_platform(1, 40.), jump_platform(2, 120.)];
    bodies[1].pose.translation.z = 1.;
    let mut actor = Character::new(DVec3::Z * 2.);
    actor.velocity.z = -2.;
    let momentum = actor.mass * actor.velocity;
    actor.finish(&mut bodies).unwrap();
    assert_eq!(actor.support.unwrap().body, 2);
    assert_eq!(bodies[0].linear, DVec3::ZERO);
    assert_eq!(bodies[0].angular, DVec3::ZERO);
    assert_eq!(bodies[1].pose.translation, DVec3::Z);
    let after = actor.mass * actor.velocity + bodies[1].mass.kg * bodies[1].linear;
    assert!(after.abs_diff_eq(momentum, 1e-10));
    assert!(actor.velocity.abs_diff_eq(bodies[1].linear, 1e-10));
}

#[test]
fn resting_load_reaches_rapier_before_the_step_and_stops_when_the_floor_is_removed() {
    let gravity = DVec3::NEG_Z * 9.8;
    let mut top = jump_platform(2, 120.);
    top.gravity = gravity;
    let mut bodies = [floor(), top];
    let mut actor = Character::new(DVec3::Z);
    actor.support = Some(Support {
        body: 2,
        point: DVec3::Z,
        normal: DVec3::Z,
    });
    actor.support_load = 1.;
    actor
        .step(&mut bodies, Control::default(), gravity, crate::DT)
        .unwrap();
    assert!(actor.velocity.length() < 1e-10);
    assert!(actor.support.is_some());
    let load = actor.mass * gravity * crate::DT;
    assert!((bodies[1].linear * bodies[1].mass.kg).abs_diff_eq(load, 1e-10));
    assert_eq!(bodies[0].linear, DVec3::ZERO);
    bodies[1].linear = DVec3::ZERO;
    actor
        .step(&mut bodies[1..], Control::default(), gravity, crate::DT)
        .unwrap();
    assert!(actor.support.is_none());
    assert!(actor.velocity.abs_diff_eq(gravity * crate::DT, 1e-10));
}

#[test]
fn jumping_off_rotating_platform_inherits_tangential_velocity_once() {
    let mut c = Character::new(DVec3::new(0.8, 0.0, 0.0));
    let mut platform = box_body(
        1,
        DVec3::new(-2.0, -2.0, -0.2),
        DVec3::new(2.0, 2.0, 0.0),
        20.0,
        true,
    );
    platform.angular = DVec3::Z;
    c.support = Some(Support {
        body: 1,
        point: DVec3::new(0.8, 0.0, 0.0),
        normal: DVec3::Z,
    });
    c.support_load = 10.0;
    tick(
        &mut c,
        std::slice::from_mut(&mut platform),
        Control::default(),
        1.0 / 60.0,
    );
    let before_jump = c.velocity.y;
    assert!(before_jump > 0.3, "rotating surface carry: {c:?}");
    tick(
        &mut c,
        std::slice::from_mut(&mut platform),
        Control {
            jump: true,
            ..Control::default()
        },
        1.0 / 60.0,
    );
    assert!(c.support.is_none(), "jump detached: {c:?}");
    assert!(
        c.velocity.y > 0.3 && c.velocity.z > 5.0,
        "jump inherits once: {c:?}"
    );
    let after_jump = c.velocity.y;
    tick(
        &mut c,
        std::slice::from_mut(&mut platform),
        Control::default(),
        1.0 / 60.0,
    );
    assert!(
        (c.velocity.y - after_jump).abs() < 0.02,
        "unexpected second inheritance: {c:?}"
    );
}

#[test]
fn walking_off_platform_into_void_cannot_jump_from_stale_support() {
    let ledge = box_body(
        1,
        DVec3::new(-2.0, -2.0, -0.2),
        DVec3::new(0.0, 2.0, 0.0),
        0.0,
        true,
    );
    let mut b = [ledge];
    let mut c = Character::new(DVec3::new(-1.0, 0.0, 0.0));
    for _ in 0..20 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
    }
    assert!(c.support.is_some(), "initial ledge support: {c:?}");
    let mut left_ledge = false;
    for _ in 0..90 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                ..Control::default()
            },
            1.0 / 60.0,
        );
        if c.support.is_none() {
            left_ledge = true;
            break;
        }
    }
    assert!(left_ledge, "character did not leave ledge: {c:?}");
    c.velocity.z = -1.0;
    tick(
        &mut c,
        &mut b,
        Control {
            jump: true,
            ..Control::default()
        },
        1.0 / 60.0,
    );
    assert!(c.support.is_none(), "void support: {c:?}");
    assert!(c.velocity.z < 0.0, "air jump occurred: {c:?}");
}

#[test]
fn merged_box_seam_is_solid_without_false_gap() {
    let mut b = [
        box_body(
            1,
            DVec3::new(-2.0, -2.0, -0.2),
            DVec3::new(0.0, 2.0, 0.0),
            0.0,
            true,
        ),
        box_body(
            2,
            DVec3::new(0.0, -2.0, -0.2),
            DVec3::new(8.0, 2.0, 0.0),
            0.0,
            true,
        ),
    ];
    let mut c = Character::new(DVec3::new(-0.5, 0.0, 0.0));
    c.support = Some(Support {
        body: 1,
        point: DVec3::ZERO,
        normal: DVec3::Z,
    });
    c.support_load = 5.0;
    for _ in 0..60 {
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::X,
                run: false,
                jump: false,
            },
            1.0 / 60.0,
        );
        c.finish(&mut b).unwrap();
    }
    assert!(c.feet.x > 0.5, "{:?}", c.feet);
    assert!(c.support.is_some(), "character {:?}", c);
    assert_eq!(c.support.unwrap().body, 2);
}

#[test]
fn free_fall_cannot_jump_or_attach_to_cofalling_platform() {
    let mut c = Character::new(DVec3::new(0.0, 0.0, 0.0));
    c.velocity = DVec3::new(0.0, 0.0, -5.0);
    let mut b = [box_body(
        1,
        DVec3::new(-2.0, -2.0, -3.0),
        DVec3::new(2.0, 2.0, -2.0),
        10.0,
        false,
    )];
    b[0].gravity = DVec3::new(0.0, 0.0, -9.8);
    b[0].linear = c.velocity;
    tick(
        &mut c,
        &mut b,
        Control {
            jump: true,
            ..Control::default()
        },
        1.0 / 60.0,
    );
    assert!(c.support.is_none());
    assert!(c.velocity.z < -5.0);
}

#[test]
fn eccentric_contact_changes_platform_angular_velocity_both_directions() {
    for sign in [-1.0, 1.0] {
        let mut c = Character::new(DVec3::new(0.7, 0.0, 0.0));
        let mut b = [box_body(
            1,
            DVec3::new(-2.0, -2.0, -0.2),
            DVec3::new(2.0, 2.0, 0.0),
            20.0,
            false,
        )];
        b[0].linear = DVec3::new(sign * 0.2, 0.0, 0.0);
        b[0].gravity = DVec3::new(0.0, 0.0, -9.8);
        for _ in 0..20 {
            tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
        }
        c.support = Some(Support {
            body: 1,
            point: DVec3::new(0.7, 0.0, 0.0),
            normal: DVec3::Z,
        });
        c.support_load = 1.0;
        tick(
            &mut c,
            &mut b,
            Control {
                direction: DVec3::Y,
                run: false,
                jump: false,
            },
            1.0 / 60.0,
        );
        assert!(
            b[0].angular.length() > 1.0e-6,
            "sign {sign}, {:?}",
            b[0].angular
        );
        assert!(
            b[0].angular.x * sign < 0.0
                || b[0].angular.y * sign < 0.0
                || b[0].angular.z * sign < 0.0
        );
    }
}

#[test]
fn finish_after_body_solver_uses_actual_contact_and_does_not_retain_stale_support() {
    let mut c = Character::new(DVec3::new(0.0, 0.0, 0.0));
    let mut b = [floor()];
    c.support = Some(Support {
        body: 1,
        point: DVec3::ZERO,
        normal: DVec3::Z,
    });
    c.support_load = 10.0;
    c.velocity = DVec3::new(0.0, 0.0, 2.0);
    c.finish(&mut b).unwrap();
    assert!(c.support.is_none());
    c.velocity = DVec3::ZERO;
    c.finish(&mut b).unwrap();
    assert!(c.support.is_none());
}

#[test]
fn moving_platform_carries_character_and_jump_inherits_point_velocity() {
    let mut c = Character::new(DVec3::new(0.0, 0.0, 0.0));
    let mut b = [box_body(
        1,
        DVec3::new(-2.0, -2.0, -0.2),
        DVec3::new(2.0, 2.0, 0.0),
        20.0,
        true,
    )];
    b[0].linear = DVec3::new(1.5, -0.25, 0.0);
    c.support = Some(Support {
        body: 1,
        point: DVec3::new(0.0, 0.0, 0.0),
        normal: DVec3::Z,
    });
    c.support_load = 12.0;
    for _ in 0..30 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
    }
    assert!(c.velocity.x > 1.0, "{:?}", c.velocity);
    assert!(c.velocity.y < -0.1, "{:?}", c.velocity);
    tick(
        &mut c,
        &mut b,
        Control {
            jump: true,
            ..Control::default()
        },
        1.0 / 60.0,
    );
    assert!(c.velocity.x > 1.0, "{:?}", c.velocity);
    assert!(c.velocity.y < -0.1, "{:?}", c.velocity);
    assert!(c.velocity.z > 5.0, "{:?}", c.velocity);
}

#[test]
fn workshop_flight_exit_inherits_the_contact_point_velocity_only_on_the_deck() {
    let gravity = DVec3::NEG_Z * 9.81;
    for height in [0., 0.1] {
        let feet = DVec3::new(1., 0., height);
        let mut actor = Character::new(feet);
        let mut deck = floor();
        deck.linear = DVec3::new(2., -1., 0.);
        deck.angular = DVec3::Z * 1.5;
        let velocity = deck.velocity_at(feet);
        actor.fly(WorkshopControl::default(), false).unwrap();
        let mut bodies = [deck];
        let mut broad = BroadPhase::default();
        let result = actor
            .workshop_walk(&mut broad, &mut bodies, Control::default(), false, gravity)
            .unwrap();
        assert_eq!(result, Walk::Other);
        assert!(!actor.flying());
        if height == 0. {
            assert_eq!(actor.support.unwrap().body, 1);
            assert!(actor.velocity.abs_diff_eq(velocity, 1e-9));
            assert!(
                actor
                    .feet
                    .truncate()
                    .abs_diff_eq((feet + velocity * crate::DT).truncate(), 1e-9)
            );
        } else {
            assert!(actor.support.is_none());
            assert!(actor.velocity.abs_diff_eq(gravity * crate::DT, 1e-9));
        }
    }
}

#[test]
fn unsupported_stride_does_not_qualify_when_cofalling_or_launched() {
    let gravity = DVec3::NEG_Z * 9.81;
    let mut actor = Character::new(DVec3::ZERO);
    actor.support = Some(Support {
        body: 1,
        point: DVec3::ZERO,
        normal: DVec3::Z,
    });
    actor.support_load = 80. * 9.81 * crate::DT;
    let mut body = box_body(1, DVec3::splat(-2.), DVec3::new(2., 2., 0.), 500., false);
    body.gravity = gravity;
    let body = std::slice::from_mut(&mut body);
    let mut broad = BroadPhase::default();
    let forward = Control {
        direction: DVec3::X,
        ..Control::default()
    };
    let step = actor
        .workshop_walk(&mut broad, body, forward, false, gravity)
        .unwrap();
    broad.step(body, crate::DT).unwrap();
    actor.finish_indexed(&mut broad, body).unwrap();
    assert!(matches!(step, Walk::Striding { .. }));
    assert!(actor.support.is_none());
    assert_eq!(actor.departed_edge(step, &broad, body), None);
    actor.feet.x = 3.;
    assert_eq!(actor.departed_edge(step, &broad, body), Some(1));
    actor.velocity.z += 1.;
    assert_eq!(actor.departed_edge(step, &broad, body), None);
}

#[test]
fn workshop_late_jump_does_not_push_the_departed_rigid_body() {
    let mut actor = Character::new(DVec3::new(3., 0., -0.02));
    actor.velocity = DVec3::new(4., 1., -0.5);
    actor.takeoff_velocity = DVec3::new(0., 1., 0.25);
    let mut deck = box_body(1, DVec3::splat(-2.), DVec3::new(2., 2., 0.), 500., false);
    deck.linear = actor.takeoff_velocity;
    let gravity = DVec3::NEG_Z * 9.81;
    let jump = Control {
        jump: true,
        ..Control::default()
    };
    let result = actor
        .workshop_walk(
            &mut BroadPhase::default(),
            std::slice::from_mut(&mut deck),
            jump,
            true,
            gravity,
        )
        .unwrap();
    assert_eq!(result, Walk::Jumped);
    assert!(actor.support.is_none());
    assert_eq!(deck.linear, DVec3::new(0., 1., 0.25));
    assert_eq!(deck.angular, DVec3::ZERO);
    assert!(
        actor
            .velocity
            .abs_diff_eq(DVec3::new(4., 1., 4.95) + gravity * crate::DT, 1e-9)
    );
}

#[test]
fn dynamic_platform_receives_reaction_and_can_support_character() {
    let mut c = Character::new(DVec3::new(0.0, 0.0, 0.2));
    let mut b = [box_body(
        1,
        DVec3::new(-2.0, -2.0, -0.2),
        DVec3::new(2.0, 2.0, 0.0),
        20.0,
        false,
    )];
    b[0].gravity = DVec3::ZERO;
    for _ in 0..30 {
        tick(&mut c, &mut b, Control::default(), 1.0 / 60.0);
        crate::solver::step(&mut b, 1.0 / 60.0).unwrap();
        c.finish(&mut b).unwrap();
    }
    assert!(
        c.support.is_some(),
        "character {:?}, platform {:?}",
        c,
        b[0]
    );
    c.support_load = 1.0;
    c.step(
        &mut b,
        Control {
            direction: DVec3::Y,
            ..Control::default()
        },
        DVec3::new(0.0, 0.0, -9.8),
        1.0 / 60.0,
    )
    .unwrap();
    crate::solver::step(&mut b, 1.0 / 60.0).unwrap();
    c.finish(&mut b).unwrap();
    assert!(c.velocity.y > 0.0);
    assert!(b[0].linear.y < 0.0, "{:?}", b[0].linear);
    assert!(b[0].angular.length() > 1.0e-8, "{:?}", b[0].angular);
}
