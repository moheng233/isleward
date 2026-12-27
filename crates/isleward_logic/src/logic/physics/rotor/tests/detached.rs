use super::{
    coast::{UNPOWERED, arm},
    *,
};
use crate::material::OAK;
use isleward_physics::solver::articulation::advance_mixed;

const PIVOT: DVec3 = DVec3::new(-20. * CELL, -13. * CELL, 20. * CELL);
const SWING: State = State {
    angle: 0.7343286542515101,
    speed: 0.39973422014567384,
};

fn detached() -> Ship {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -22..-18 {
        for z in 2..22 {
            edit.set(IVec3::new(x, -12, z), Symbol::cube(OAK)).unwrap();
        }
    }
    edit.publish();
    let oak = Geometry::compile(&model.snapshot(), None, density);
    let housing = Collider::cuboid(
        DVec3::new(-22., -13., 18.) * CELL,
        DVec3::new(-18., -12., 22.) * CELL,
    );
    let kg = PartType::native(PartId::Rotor).mass_kg();
    let hull = Body {
        id: 11,
        pose: Pose {
            translation: DVec3::new(
                -0.2783425605889091,
                0.37400268090980215,
                -0.09294333945697911,
            ),
            rotation: DQuat::from_xyzw(
                0.011390654115722487,
                0.0014809257688693893,
                0.08218514281712055,
                0.9965508828744334,
            ),
        },
        linear: DVec3::new(
            0.0347360574261333,
            -0.32111596084475597,
            -0.0009478541561546284,
        ),
        angular: DVec3::new(
            0.08875721884789096,
            0.007736432731623838,
            0.7881416888452175,
        ),
        mass: oak
            .mass()
            .combined(Mass::cuboid(housing.min, housing.max, kg)),
        colliders: oak
            .collision_tree([housing].into_iter())
            .colliders()
            .clone(),
        prescribed: false,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    };
    let mut joint = arm(
        11,
        10,
        PIVOT,
        DQuat::from_mat3(&DMat3::from_cols(DVec3::X, DVec3::Z, -DVec3::Y)).normalize(),
        (-11..3).flat_map(|y| (1..3).map(move |x| IVec3::new(x, y, 1))),
        None,
    );
    joint.mount.axis = -DVec3::Y;
    let rig = Articulation::new(11, vec![joint]).unwrap();
    Ship::new(
        hull,
        rig,
        Stamp {
            id: 11,
            generation: 0,
            tick: 4177,
        },
        &[(10, SWING)],
    )
    .unwrap()
}

fn deck() -> Ship {
    let min = DVec3::new(-72., -64., -4.) * CELL;
    let max = DVec3::new(72., 72., 1.) * CELL;
    let body = Body {
        id: 1,
        pose: Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(min, max, 10000.),
        colliders: vec![Collider::cuboid(min, max)].into(),
        prescribed: true,
        sleeping: false,
        gravity: -9.81 * DVec3::Z,
    };
    Ship::rigid(
        body,
        Stamp {
            id: 1,
            generation: 0,
            tick: 4177,
        },
    )
    .unwrap()
}

fn momentum(ship: &Ship) -> DVec3 {
    let head = &ship.members()[0];
    ship.hull().linear * ship.hull().mass.kg + head.linear * head.mass.kg
}

fn above_deck(body: &Body, tick: u64) {
    let up = body.pose.rotation.conjugate() * DVec3::Z;
    for c in body.colliders.iter() {
        let bottom = if let Some(h) = &c.hull {
            h.vertices
                .iter()
                .map(|v| up.dot(*v))
                .fold(f64::INFINITY, f64::min)
        } else {
            (up * c.min).min(up * c.max).element_sum()
        };
        let gap = body.pose.translation.z + bottom - CELL;
        assert!(gap >= -1e-10, "tick={tick} body={} gap={gap}", body.id);
    }
}

#[test]
fn tick_4177_detached_post_keeps_support_until_it_topples() {
    let ship = detached();
    let post = ship.hull();
    let head = &ship.members()[0];
    assert_eq!((post.mass.kg, post.colliders.len()), (141.1875, 2));
    assert_eq!((head.mass.kg, head.colliders.len()), (98.4375, 9));
    for (v, expected) in [
        (
            post.mass.center,
            [-2.5, -1.4587483399734396, 1.6699867197875167],
        ),
        (
            head.mass.center,
            [0.25, -0.25000000000000006, 0.14583333333333334],
        ),
        (
            head.pose.translation,
            [-2.4858815338980045, -1.6893915673534372, 2.018828051690657],
        ),
        (
            head.linear,
            [
                0.3926657286772131,
                -0.03734651588676316,
                0.10645484415364512,
            ],
        ),
        (
            head.angular,
            [0.15422153851953668, -0.38649413098715807, 0.77896932626134],
        ),
    ] {
        assert!(v.abs_diff_eq(DVec3::from_array(expected), 1e-14), "{v:?}");
    }
    let corner = post.pose.point(DVec3::new(-18., -12., 2.) * CELL);
    assert!((corner.z - CELL).abs() < 1e-14);
    assert!(post.velocity_at(corner).z.abs() < 1e-13);
    let rotation = DQuat::from_xyzw(
        0.6864556360859198,
        -0.20062835342301952,
        0.3033264449819183,
        0.629698333540176,
    );
    assert!(
        (head.pose.rotation * rotation.conjugate())
            .to_scaled_axis()
            .length()
            < 1e-14
    );
    let gravity = (post.mass.kg + head.mass.kg) * post.gravity * DT;
    let mut ships = [deck(), ship];
    let mut broad = BroadPhase::default();
    let mut landed = false;
    for s in &mut ships {
        s.begin(s.stamp()).unwrap();
    }
    for tick in 4177..4177 + 600 {
        let mut expected = momentum(&ships[1]) + gravity;
        let (step, _) = advance_mixed(&mut ships, &[(10, UNPOWERED)], &mut [], &mut broad, true)
            .unwrap_or_else(|e| panic!("tick={tick} {e:?}"));
        let [axis] = &step.axes[..] else { panic!() };
        assert_eq!((axis.consumed_j, axis.motor_impulse), (0., 0.));
        if tick == 4177 {
            assert!(axis.state.angle > SWING.angle);
            assert!(
                step.contacts
                    .iter()
                    .any(|c| c.first == 1 && c.second == 11 && c.normal_impulse > 0.)
            );
        }
        for c in step.contacts {
            assert!(
                (0.0..=DT).contains(&c.time) && c.penetration <= 1e-10,
                "tick={tick} {c:?}"
            );
            if c.first == 1 {
                expected += c.normal * c.normal_impulse + c.friction_impulse;
                landed |= c.second == 10 && c.normal_impulse > 0.;
            }
        }
        for s in &mut ships {
            assert_eq!(s.stamp().tick, tick + 1);
            s.begin(s.stamp()).unwrap();
        }
        let post = ships[1].hull();
        let head = &ships[1].members()[0];
        above_deck(post, tick);
        above_deck(head, tick);
        let pivot = head.pose.point(DVec3::new(0.25, 0.25, 0.));
        assert!(post.pose.point(PIVOT).distance(pivot) < 1e-12);
        assert!(momentum(&ships[1]).distance(expected) < 1e-8, "tick={tick}");
    }
    assert!(landed);
}
