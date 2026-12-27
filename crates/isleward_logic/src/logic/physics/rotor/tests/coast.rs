use super::*;
use glam::{DMat2, DVec2};
use isleward_physics::solver::articulation::advance_mixed;

const SHOULDER: State = State {
    angle: 0.19312794460285565,
    speed: 0.016181055638100267,
};
const ELBOW: State = State {
    angle: 41.006443880302086,
    speed: -0.13981316196376167,
};
const HUB: DVec3 = DVec3::new(0.25, 0.25, 0.);
const TIP: DVec3 = DVec3::new(0.375, -1.625, 0.125);
pub(super) const UNPOWERED: Drive = Drive {
    target_speed: 15. * TAU / 60.,
    available_j: 0.,
};

pub(super) fn arm(
    base_id: u64,
    id: u64,
    pivot: DVec3,
    rotation: DQuat,
    cells: impl Iterator<Item = IVec3>,
    housing: Option<Collider>,
) -> Joint {
    let mut model = disk();
    let mut edit = model.begin_edit();
    for p in cells {
        edit.set(p, Symbol::cube(STEEL_PANEL)).unwrap();
    }
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, density);
    let mut mass = geometry.mass();
    if let Some(c) = &housing {
        let kg = PartType::native(PartId::Rotor).mass_kg();
        mass = mass.combined(Mass::cuboid(c.min, c.max, kg));
    }
    Joint {
        mount: Mount {
            base_id,
            axis: rotation * DVec3::Z,
            pivot,
            limits: None,
        },
        motor: mechanisms::MOTOR,
        link: Link {
            id,
            mass,
            colliders: geometry
                .collision_tree(housing.into_iter())
                .colliders()
                .clone(),
            rest: Pose {
                translation: pivot - rotation * HUB,
                rotation,
            },
        },
    }
}

fn rig(deck: Collider) -> Ship {
    rig_on(vec![deck])
}

fn rig_on(deck: Vec<Collider>) -> Ship {
    let hull = Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass {
            kg: 730554.078125,
            center: DVec3::new(
                0.008693510555911858,
                0.6946339955347675,
                -1.0016441929638982,
            ),
            inertia: DMat3::ZERO,
        },
        colliders: deck.into(),
        prescribed: true,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    };
    let parent = arm(
        1,
        10,
        DVec3::new(-31., -4., 17.) * CELL,
        DQuat::from_mat3(&DMat3::from_cols(DVec3::Z, -DVec3::X, -DVec3::Y)).normalize(),
        (-11..3).flat_map(|x| (1..3).map(move |y| IVec3::new(x, y, 1))),
        Some(Collider::cuboid(
            DVec3::new(-11., 0., 2.) * CELL,
            DVec3::new(-7., 4., 3.) * CELL,
        )),
    );
    let child = arm(
        10,
        11,
        DVec3::new(-9., 2., 3.) * CELL,
        DQuat::IDENTITY,
        (-13..3).flat_map(|y| (1..3).map(move |x| IVec3::new(x, y, 1))),
        None,
    );
    let rig = Articulation::new(1, vec![parent, child]).unwrap();
    let stamp = Stamp {
        id: 1,
        generation: 0,
        tick: 6058,
    };
    Ship::mounted(hull, rig, stamp, &[(10, SHOULDER), (11, ELBOW)]).unwrap()
}

fn recorded_state(ship: &Ship) {
    let [a, b] = ship.members() else { panic!() };
    assert_eq!((a.id, a.mass.kg, a.colliders.len()), (10, 122.4375, 10));
    assert_eq!((b.id, b.mass.kg, b.colliders.len()), (11, 107.8125, 9));
    for (body, xyzw) in [
        (
            a,
            [
                0.449463674584955,
                -0.5458776467566608,
                0.5458776467566608,
                0.449463674584955,
            ],
        ),
        (
            b,
            [
                -0.5812086423184922,
                -0.40273628355823005,
                0.40273628355823005,
                -0.5812086423184922,
            ],
        ),
    ] {
        let delta = body.pose.rotation * DQuat::from_array(xyzw).conjugate();
        assert!(delta.to_scaled_axis().length() < 1e-14, "{delta:?}");
    }
    for (v, expected) in [
        (
            a.mass.center,
            [-0.4215160796324656, 0.25, 0.1785030627871363],
        ),
        (
            b.mass.center,
            [0.25, -0.3586956521739131, 0.14945652173913043],
        ),
        (
            a.pose.translation,
            [-3.5816654217863735, -0.5, 1.927630232243553],
        ),
        (
            b.pose.translation,
            [-3.932974065727736, -0.875, 0.9218333712558667],
        ),
        (a.linear, [0.010663828885371273, 0., 0.002085476369094274]),
        (b.linear, [-0.00459505407397735, 0., 0.0747304992388222]),
        (a.angular, [0., -0.016181055638100267, 0.]),
        (b.angular, [0., 0.12363210632566143, 0.]),
    ] {
        assert!(
            v.abs_diff_eq(DVec3::from_array(expected), 1e-14),
            "{v:?} {expected:?}"
        );
    }
    let tip = b.pose.point(TIP);
    assert!((-1e-10..0.).contains(&tip.z), "{tip:?}");
    assert!((b.velocity_at(tip).z - 0.21588535280240626).abs() < 1e-13);
}

#[test]
fn tick_6058_unpowered_arms_advance_above_the_same_deck_surface() {
    for (min, max) in [
        ([-64., -32., -4.], [-32., 0., 0.]),
        ([-72., -64., -4.], [72., 72., 0.]),
    ] {
        let deck = Collider::cuboid(DVec3::from_array(min) * CELL, DVec3::from_array(max) * CELL);
        let mut ship = rig(deck);
        recorded_state(&ship);
        ship.begin(ship.stamp()).unwrap();
        let (step, _) = advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(10, UNPOWERED), (11, UNPOWERED)],
            &mut [],
            &mut BroadPhase::default(),
            true,
        )
        .unwrap();
        assert_eq!(ship.stamp().tick, 6059);
        assert!(
            step.axes
                .iter()
                .all(|a| a.consumed_j == 0. && a.motor_impulse == 0.)
        );
        assert!(ship.members()[1].pose.point(TIP).z >= -1e-10);
    }
}

const BASE: DVec3 = DVec3::new(-31. * CELL, -4. * CELL, 17. * CELL);

// 用两梁的绝对角速写平面动能，独立于求解器的相对轴坐标。
fn planar(ship: &Ship) -> (DMat2, DVec2, DVec2, DVec2) {
    let [a, b] = ship.members() else { panic!() };
    let elbow = b.pose.point(HUB);
    let tangent = |r: DVec3| DVec2::new(-r.z, r.x);
    let arm = tangent(elbow - BASE);
    let ca = tangent(a.center() - BASE);
    let cb = tangent(b.center() - elbow);
    let spin = |body: &Body| {
        let axis = body.pose.rotation.conjugate() * DVec3::Y;
        axis.dot(body.mass.inertia * axis)
    };
    let cross = b.mass.kg * arm.dot(cb);
    let mass = DMat2::from_cols(
        DVec2::new(
            spin(a) + a.mass.kg * ca.length_squared() + b.mass.kg * arm.length_squared(),
            cross,
        ),
        DVec2::new(cross, spin(b) + b.mass.kg * cb.length_squared()),
    );
    let tip = tangent(b.pose.point(TIP) - elbow);
    (
        mass,
        DVec2::new(-a.angular.y, -b.angular.y),
        DVec2::new(arm.x, tip.x),
        DVec2::new(arm.y, tip.y),
    )
}

#[test]
fn tick_6058_slides_then_supports_both_unpowered_arms() {
    for (min, max) in [
        ([-64., -32., -4.], [-32., 0., 0.]),
        ([-72., -64., -4.], [72., 72., 0.]),
    ] {
        let mut ship = rig(Collider::cuboid(
            DVec3::from_array(min) * CELL,
            DVec3::from_array(max) * CELL,
        ));
        let mut broad = BroadPhase::default();
        for tick in 6058..6298 {
            assert_eq!(ship.stamp().tick, tick);
            assert!(ship.begin(ship.stamp()).unwrap().is_none());
            let (mass, w, x, z) = planar(&ship);
            let [a, b] = ship.members() else { panic!() };
            let elbow = b.pose.point(HUB);
            let applied = -9.81
                * DT
                * DVec2::new(
                    a.mass.kg * (a.center().x - BASE.x) + b.mass.kg * (elbow.x - BASE.x),
                    b.mass.kg * (b.center().x - elbow.x),
                );
            let momentum = mass * w + applied;
            let free = mass.inverse() * momentum;
            let (step, _) = advance_mixed(
                std::slice::from_mut(&mut ship),
                &[(10, UNPOWERED), (11, UNPOWERED)],
                &mut [],
                &mut broad,
                true,
            )
            .unwrap_or_else(|e| panic!("tick={tick} {e:?}"));
            let (end, speed, _, _) = planar(&ship);
            let tip = ship.members()[1].pose.point(TIP);
            assert!(tip.z >= -1e-10, "{tick} {tip:?}");
            assert!(
                step.axes
                    .iter()
                    .all(|a| a.consumed_j == 0. && a.motor_impulse == 0.)
            );
            let mut total = momentum.element_sum();
            let mut initial = DVec3::ZERO;
            for c in &step.contacts {
                assert_eq!((c.first, c.second), (1, 11));
                assert!(c.normal.abs_diff_eq(DVec3::Z, 1e-12));
                assert!(
                    c.normal_impulse > 0.
                        && c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-12
                );
                let j = c.normal * c.normal_impulse + c.friction_impulse;
                total -= (c.point - BASE).cross(j).y;
                if c.time == 0. {
                    initial += j;
                }
            }
            if tick == 6058 {
                let response = mass.inverse() * (z + 0.65 * x);
                let pressure = -z.dot(free) / z.dot(response);
                assert!(pressure > 0. && x.dot(free + pressure * response) < 0.);
                let expected = pressure * DVec3::new(0.65, 0., 1.);
                assert!(
                    initial.abs_diff_eq(expected, 1e-10),
                    "{initial:?} {expected:?}"
                );
                assert!(speed.x < 0. && tip.z.abs() < 1e-10);
            }
            let balance = (end * speed).element_sum() - total;
            let loss = 0.5 * (momentum.dot(free) - speed.dot(end * speed));
            assert!(balance.abs() < 1e-10, "{tick} {balance}");
            assert!(
                step.impact_j >= 0. && (loss - step.impact_j).abs() < 1e-10,
                "{tick} {loss} {}",
                step.impact_j
            );
            if tick >= 6060 {
                // 两轴均静止时，两力矩平衡唯一确定甲板合力，且该解必须在静摩擦锥内。
                let force = DMat2::from_cols(x, z).inverse() * -momentum;
                assert!(force.x.abs() < 0.65 * force.y);
                assert!(speed.length() < 1e-12 && tip.z.abs() < 1e-10);
                assert!(initial.abs_diff_eq(DVec3::new(force.x, 0., force.y), 1e-10));
            }
        }
    }
}

fn plate(left: f64, right: f64, depth: f64) -> Collider {
    Collider::cuboid(DVec3::new(left, -4., -depth), DVec3::new(right, 0., 0.))
}

#[test]
fn tick_6058_a_deck_seam_keeps_support_but_a_real_edge_does_not() {
    let edge = -5.3227485926344595 - 0.000155;
    let first = plate(edge, -4., 0.5);
    let next = plate(-8., edge, 0.25);
    let mut lower = next.clone();
    lower.max.z = -0.00002;
    for (name, seam, deck) in [
        ("edge", false, vec![first.clone()]),
        ("seam", true, vec![first.clone(), next.clone()]),
        ("reversed", true, vec![next, first.clone()]),
        (
            "gap",
            false,
            vec![first.clone(), plate(-8., edge - 0.00025, 0.25)],
        ),
        ("step", false, vec![first, lower]),
    ] {
        let mut ship = rig_on(deck);
        recorded_state(&ship);
        ship.begin(ship.stamp()).unwrap();
        let (step, _) = advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(10, UNPOWERED), (11, UNPOWERED)],
            &mut [],
            &mut BroadPhase::default(),
            true,
        )
        .unwrap_or_else(|e| panic!("{name} {e:?}"));
        let tip = ship.members()[1].pose.point(TIP);
        assert!(tip.x < edge - 0.0001, "{tip:?}");
        assert!(
            step.contacts
                .iter()
                .any(|c| c.time == 0. && c.normal_impulse > 0.)
        );
        for c in &step.contacts {
            assert!(
                c.normal.abs_diff_eq(DVec3::Z, 1e-12) && c.penetration <= 1e-10,
                "{c:?}"
            );
            assert!(seam || c.point.x >= edge - 1e-10, "{c:?}");
        }
        if seam {
            assert!(tip.z.abs() <= 1e-10, "{tip:?}");
            assert!(
                step.contacts
                    .iter()
                    .any(|c| c.point.x < edge && c.normal_impulse > 0.)
            );
        } else {
            assert!(tip.z < -1e-10, "{name} {tip:?}");
            assert!(tip.x > edge - 0.00025 && tip.z > -0.00002, "{name} {tip:?}");
            assert!(step.contacts.iter().all(|c| c.time < 0.6 * DT));
        }
    }
}

#[test]
fn tick_6058_another_block_stops_the_sliding_forearm_inside_the_tick() {
    let edge = -5.410552078540165 - 0.00012;
    let upper = DVec3::new(0.125, -1.625, 0.125);
    let wall = Collider::cuboid(
        DVec3::new(edge - 0.02, -1.25, 0.16),
        DVec3::new(edge, -0.875, 0.3),
    );
    let deck = plate(-8., -4., 0.5);
    let mut times = Vec::new();
    for separate in [false, true] {
        let mut ships = if separate {
            let arm = rig(deck.clone());
            let wall_body = Body {
                id: 12,
                colliders: vec![wall.clone()].into(),
                ..arm.hull().clone()
            };
            let wall = Ship::rigid(
                wall_body,
                Stamp {
                    id: 12,
                    ..arm.stamp()
                },
            )
            .unwrap();
            vec![arm, wall]
        } else {
            vec![rig_on(vec![deck.clone(), wall.clone()])]
        };
        recorded_state(&ships[0]);
        for s in &mut ships {
            s.begin(s.stamp()).unwrap();
        }
        let (step, _) = advance_mixed(
            &mut ships,
            &[(10, UNPOWERED), (11, UNPOWERED)],
            &mut [],
            &mut BroadPhase::default(),
            true,
        )
        .unwrap_or_else(|e| panic!("separate={separate} {e:?}"));
        let hit = step
            .contacts
            .iter()
            .find(|c| c.normal.x.abs() > 0.99 && c.normal_impulse > 0.)
            .unwrap();
        assert!((0.006..0.0075).contains(&hit.time), "{hit:?}");
        assert!(
            (hit.point.x - edge).abs() < 1e-10 && hit.penetration <= 1e-10,
            "{hit:?}"
        );
        assert!(
            step.contacts
                .iter()
                .any(|c| c.time == 0. && c.normal == DVec3::Z)
        );
        assert!(step.contacts.iter().all(|c| c.penetration <= 1e-10));
        let beam = &ships[0].members()[1];
        assert!(beam.pose.point(upper).x >= edge - 1e-10);
        assert!(beam.pose.point(TIP).z >= -1e-10);
        times.push(hit.time);
    }
    assert!((times[0] - times[1]).abs() < 1e-8, "{times:?}");
}

#[test]
fn tick_6058_with_eight_remote_landings_matches_the_isolated_arms() {
    let deck = Collider::cuboid(
        DVec3::new(-72., -64., -4.) * CELL,
        DVec3::new(72., 72., 0.) * CELL,
    );
    let mut alone = rig(deck.clone());
    let mut mixed = rig(deck);
    let mut cargo = Vec::new();
    let half = DVec3::splat(CELL);
    for id in 2..=9 {
        let arrival = (id - 1) as f64 * DT / 9.;
        cargo.push(Body {
            id,
            pose: Pose {
                translation: DVec3::new(id as f64 * 0.5, 1., CELL + (2. + 9.81 * DT) * arrival),
                rotation: DQuat::IDENTITY,
            },
            mass: Mass::cuboid(-half, half, 40.),
            colliders: vec![Collider::cuboid(-half, half)].into(),
            linear: -2. * DVec3::Z,
            angular: DVec3::ZERO,
            gravity: -9.81 * DVec3::Z,
            prescribed: false,
            sleeping: false,
        });
    }
    let drives = [(10, UNPOWERED), (11, UNPOWERED)];
    let mut broad = BroadPhase::default();
    for tick in 6058..6298 {
        for ship in [&mut alone, &mut mixed] {
            assert_eq!(ship.stamp().tick, tick);
            assert!(ship.begin(ship.stamp()).unwrap().is_none());
        }
        let (expected, _) = advance_mixed(
            std::slice::from_mut(&mut alone),
            &drives,
            &mut [],
            &mut BroadPhase::default(),
            true,
        )
        .unwrap();
        let (actual, _) = advance_mixed(
            std::slice::from_mut(&mut mixed),
            &drives,
            &mut cargo,
            &mut broad,
            false,
        )
        .unwrap_or_else(|e| panic!("tick={tick} {e:?}"));
        assert_eq!(actual.contacts, expected.contacts, "tick={tick}");
        assert_eq!(actual.impact_j, expected.impact_j);
        assert_eq!(actual.axes.len(), 2);
        for (a, b) in actual.axes.iter().zip(&expected.axes) {
            assert_eq!(a.member.id, b.member.id);
            assert_eq!(a.state.angle, b.state.angle);
            assert_eq!(a.state.speed, b.state.speed);
            assert_eq!(a.bearing.linear, b.bearing.linear);
            assert_eq!(a.bearing.angular, b.bearing.angular);
        }
        for b in &cargo {
            assert!((b.center().z - CELL).abs() < 1e-8, "tick={tick} {b:?}");
            assert!(b.linear.length() < 1e-8 && b.angular.length() < 1e-8);
        }
    }
}
