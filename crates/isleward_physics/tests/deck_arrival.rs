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
