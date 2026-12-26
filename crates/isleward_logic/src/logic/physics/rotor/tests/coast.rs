use super::*;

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
const UNPOWERED: Drive = Drive {
    target_speed: 15. * TAU / 60.,
    available_j: 0.,
};

fn arm(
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
            base_id: if id == 10 { 1 } else { 10 },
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
        colliders: vec![deck].into(),
        prescribed: true,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    };
    let parent = arm(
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
