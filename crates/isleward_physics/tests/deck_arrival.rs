use glam::{DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, Mass, Pose, broad_phase::BroadPhase};

const FAST: f64 = 4.;
const SLOW: f64 = 0.5;
const HIT: f64 = DT / 2.;

fn landing(lead: f64, rotation: DQuat, drift: DVec3, reverse: bool) {
    let up = rotation * DVec3::Z;
    let start = DVec3::new(-0.5, 1., 2.);
    let mut bodies = Vec::new();
    let mut add = |id, kg, x, z, half, speed| {
        bodies.push(Body {
            id,
            mass: Mass::cuboid(-half, half, kg),
            pose: Pose {
                translation: start + rotation * DVec3::new(x, 0., z),
                rotation,
            },
            linear: drift - up * speed,
            angular: DVec3::ZERO,
            prescribed: false,
            sleeping: false,
            gravity: DVec3::ZERO,
            colliders: [Collider::cuboid(-half, half)].into(),
        });
    };
    add(1, 10., 0., 0., DVec3::new(3., 0.75, 0.25), 0.);
    for (id, kg, arm, speed, time) in [(2, 30., 0.75, FAST, HIT), (4, 100., 1.75, SLOW, HIT - lead)]
    {
        for (id, x) in [(id, arm), (id + 1, -arm)] {
            add(id, kg, x, 0.5 + speed * time, DVec3::splat(0.25), speed);
        }
    }
    if reverse {
        bodies.reverse();
    }

    // 先到的慢箱只在第一段受压。快箱追上已下沉的甲板后，慢箱不再参与动量分配。
    let first = HIT - lead.max(0.);
    let intermediate = if lead > 0. { 200. * SLOW / 210. } else { 0. };
    let second = first + FAST * (HIT - first) / (FAST - intermediate);
    let last = (60. * FAST + 10. * intermediate) / 70.;
    let slow_end = if lead > 0. { intermediate } else { SLOW };
    assert!(last > SLOW && second < DT);
    let mut plain = bodies.clone();
    let mut audited = bodies.clone();
    BroadPhase::default().step(&mut plain, DT).unwrap();
    let audit = BroadPhase::default()
        .step_with_audit(&mut audited, DT)
        .unwrap();
    if lead == 0. {
        let mut mixed = bodies.clone();
        for (id, x, speed) in [(6, 0., 6.), (7, 0.51, 0.), (8, 1.02, 0.)] {
            let mut remote = bodies.iter().find(|b| b.id == 2).unwrap().clone();
            remote.id = id;
            remote.pose = Pose {
                translation: DVec3::new(x, 100., 0.),
                ..Pose::IDENTITY
            };
            remote.linear = drift + speed * DVec3::X;
            mixed.push(remote);
        }
        let mut local = mixed.clone();
        BroadPhase::default().step(&mut local, DT).unwrap();
        let extra = BroadPhase::default()
            .step_with_audit(&mut mixed, DT)
            .unwrap();
        let rows = extra.substeps.iter().flat_map(|s| &s.rows).map(|r| r.net);
        assert!(
            rows.clone()
                .any(|r| [r.first, r.second] == [7, 8] && r.normal_impulse > 0. && r.time < HIT)
        );
        assert!(
            rows.filter(|r| r.first.min(r.second) < 6).eq(audit
                .substeps
                .iter()
                .flat_map(|s| &s.rows)
                .map(|r| r.net))
        );
        for extended in [&mixed, &local] {
            for (b, other) in audited.iter().zip(extended) {
                assert_eq!(
                    (b.id, b.pose, b.linear, b.angular, b.sleeping),
                    (
                        other.id,
                        other.pose,
                        other.linear,
                        other.angular,
                        other.sleeping
                    )
                );
            }
        }
    }
    let mut impulse = [DVec3::ZERO; 6];
    for row in audit.substeps.iter().flat_map(|s| &s.rows) {
        let r = row.net;
        assert_eq!(r.first.min(r.second), 1);
        let id = r.first.max(r.second) as usize;
        let sign = if r.first == 1 { 1. } else { -1. };
        let j = sign * (r.normal * r.normal_impulse + r.friction_impulse);
        impulse[id] += j;
        impulse[1] -= j;
        if r.normal_impulse > 1e-10 {
            let time = if id < 4 { second } else { first };
            assert!((r.time - time).abs() <= DT * 1e-6, "{lead} {r:?}");
        }
    }
    for ((a, b), old) in audited.iter().zip(plain).zip(bodies) {
        assert_eq!(
            (a.linear, a.angular, a.pose, a.sleeping),
            (b.linear, b.angular, b.pose, b.sleeping)
        );
        let id = a.id as usize;
        let (speed, distance, j) = match id {
            1 => (
                last,
                intermediate * (second - first) + last * (DT - second),
                -10. * last,
            ),
            2 | 3 => (
                last,
                FAST * second + last * (DT - second),
                30. * (FAST - last),
            ),
            4 | 5 => (
                slow_end,
                SLOW * first + slow_end * (DT - first),
                100. * (SLOW - slow_end),
            ),
            _ => unreachable!(),
        };
        let delta = impulse[id].distance(j * up);
        assert!(delta <= 1e-8, "lead={lead} id={id} ΔJ={delta} Ns");
        assert!(
            a.linear.distance(drift - speed * up) <= 1e-8,
            "lead={lead} id={id} v={:?}",
            a.linear
        );
        assert!(
            a.center()
                .distance(old.center() + drift * DT - distance * up)
                <= 1e-5
        );
        assert!(a.angular.length() <= 1e-8);
    }
}

fn sweep(lead: f64) {
    for rotation in [
        DQuat::IDENTITY,
        DQuat::from_scaled_axis(DVec3::new(0.7, 0.3, -0.4)),
    ] {
        for drift in [DVec3::ZERO, DVec3::new(15., -4., 12.)] {
            for reverse in [false, true] {
                landing(lead, rotation, drift, reverse);
            }
        }
    }
}

#[test]
fn simultaneous_arrival_releases_the_slow_pair() {
    sweep(0.);
}

#[test]
fn real_leads_survive_rechecks_after_the_first_impact() {
    for dt in [DT / 8., 1e-6] {
        sweep(dt);
        sweep(-dt);
    }
}

#[test]
fn independent_landings_on_a_prescribed_deck_keep_their_own_clocks() {
    let drift = DVec3::new(-7., 12., 0.75);
    let block = |id, half, position, speed| Body {
        id,
        pose: Pose {
            translation: position,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-half, half, 100.),
        linear: drift - DVec3::Z * speed,
        angular: DVec3::ZERO,
        gravity: DVec3::ZERO,
        colliders: [Collider::cuboid(-half, half)].into(),
        sleeping: false,
        prescribed: id == 1,
    };
    let mut bodies = vec![block(1, DVec3::new(9., 1., 0.25), DVec3::ZERO, 0.)];
    for i in 0..9 {
        let speed = 0.5 * (i + 1) as f64;
        let t = if i == 0 { HIT * 0.5 } else { HIT };
        let p = DVec3::new(i as f64 * 2. - 8., 0., 0.5 + speed * t);
        bodies.push(block(2 + i, DVec3::splat(0.25), p, speed));
    }
    let simulate = |mut group: Vec<Body>| {
        let mut plain = group.clone();
        BroadPhase::default().step(&mut plain, DT).unwrap();
        let audit = BroadPhase::default()
            .step_with_audit(&mut group, DT)
            .unwrap();
        group
            .iter()
            .zip(plain)
            .skip(1)
            .map(|(b, other)| {
                assert_eq!(b.pose, other.pose);
                assert_eq!(b.linear, other.linear);
                assert_eq!(b.angular, other.angular);
                let mut first = f64::INFINITY;
                let mut impulse = 0.;
                for row in audit.substeps.iter().flat_map(|s| &s.rows) {
                    let r = row.net;
                    assert_eq!(r.first.min(r.second), 1);
                    if r.first.max(r.second) == b.id && r.normal_impulse > 0. {
                        first = first.min(r.time);
                        impulse += r.normal_impulse;
                    }
                }
                let speed = 0.5 * (b.id - 1) as f64;
                assert!((impulse - 100. * speed).abs() < 1e-8);
                assert!(b.linear.distance(drift) < 1e-8);
                assert!(first.is_finite());
                (first, impulse, b.pose, b.linear, b.angular, b.sleeping)
            })
            .collect::<Vec<_>>()
    };
    let isolated: Vec<_> = bodies[1..]
        .iter()
        .map(|b| simulate(vec![bodies[0].clone(), b.clone()])[0])
        .collect();
    assert_ne!(isolated[1].0, isolated[8].0);
    assert_eq!(simulate(bodies), isolated);
}
