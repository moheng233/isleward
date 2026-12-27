use bootstarp_tasks::{TaskLimits, TaskScheduler};
use glam::{DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, Mass, Pose, broad_phase::BroadPhase};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const LANES: usize = 12;

struct Strike {
    time: f64,
    min_speed: f64,
    clear: bool,
    up: DVec3,
}

fn lane(k: usize, id: u64, late: bool, out: &mut Vec<Body>) -> Strike {
    let u = if k & 1 == 0 {
        DVec3::ZERO
    } else {
        DVec3::new(23., -31., 4.)
    };
    let q = DQuat::from_rotation_x((k % 9) as f64 * 0.21)
        * DQuat::from_rotation_y((k % 7) as f64 * -0.34);
    let omega = [15., 10. * std::f64::consts::PI, 52., 70.][(k / 3) % 4];
    let time = DT
        * if late {
            1. - (1 + k % 5) as f64 / 1024.
        } else {
            [0.09, 0.28, 0.5, 0.77, 0.94][(k / 2) % 5]
        };
    let center = (id as f64 * 10.) * Y + [0., 8192., -2048.][k % 3] * X;
    let l = [1.5, 2.5, 3.][(k / 5) % 3];
    let h = 0.04;
    let half = DVec3::new(l, h, h);
    let tip = -l * X - h * X;
    let pad = DVec3::splat(h);
    let mass = Mass::cuboid(-half, half, 12.).combined(Mass::cuboid(tip - pad, tip + pad, 6.));
    let rotation = q * DQuat::from_rotation_z(-omega * time);
    out.push(Body {
        id,
        pose: Pose {
            translation: center - rotation * mass.center,
            rotation,
        },
        linear: u,
        angular: omega * (q * Z),
        mass,
        colliders: [
            Collider::cuboid(-half, half),
            Collider::cuboid(tip - pad, tip + pad),
        ]
        .into(),
        gravity: DVec3::ZERO,
        sleeping: false,
        prescribed: false,
    });
    let clear = k.is_multiple_of(4);
    let radius = (l - mass.center.x) * [0.5, 0.72, 0.89][(k / 7) % 3];
    let z = if clear { 2. * h + 1e-5 } else { 0. };
    out.push(Body {
        id: id + 1,
        pose: Pose {
            translation: center + q * DVec3::new(radius, 2. * h, z),
            rotation: q,
        },
        linear: u,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(-pad, pad, 3.),
        colliders: [Collider::cuboid(-pad, pad)].into(),
        gravity: DVec3::ZERO,
        sleeping: false,
        prescribed: k % 3 == 1,
    });
    // 首撞前杆面到靶角间隙为 (r−h)sin δ + h(cos δ−1)，δ=ω(t*−t)。
    let angle = omega * time;
    let min_speed = omega * ((radius - h) * angle.cos() - h * angle.sin());
    assert!(min_speed > 0. && radius + h < l - mass.center.x);
    Strike {
        time,
        min_speed,
        clear,
        up: q * Y,
    }
}

fn energy(b: &Body, u: DVec3) -> f64 {
    let spin = b.pose.rotation.conjugate() * b.angular;
    0.5 * (b.mass.kg * (b.linear - u).length_squared() + spin.dot(b.mass.inertia * spin))
}

#[test]
fn tilted_counterweighted_rotors_keep_the_first_impact_on_parallel_clocks() {
    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 3,
        outstanding: 24,
        background_workers: 0,
        background_outstanding: 0,
    })
    .unwrap();
    let mut live = BroadPhase::default();
    live.set_executor(Some(scheduler.executor()));
    let mut audited = BroadPhase::bp2();
    let mut groups = 0;
    let mut retries = 0;
    let mut peak = 0_f64;
    for run in 0..20 {
        let mut initial = Vec::new();
        let strikes: Vec<_> = (0..LANES)
            .map(|i| {
                lane(
                    run % 10 * LANES + i,
                    2 * i as u64 + 1,
                    run >= 10,
                    &mut initial,
                )
            })
            .collect();
        if run % 2 == 1 {
            initial.reverse();
        }
        let mut a = initial.clone();
        let mut b = initial.clone();
        live.step(&mut a, DT).unwrap();
        groups += live.island_stats().groups;
        retries += live.island_stats().retries;
        let audit = audited.step_with_audit(&mut b, DT).unwrap();
        let mut first = [None; LANES];
        for step in audit.substeps {
            for row in step.rows {
                let r = row.net;
                let left = r.first.min(r.second);
                assert_eq!((left % 2, r.first.max(r.second)), (1, left + 1));
                let i = left as usize / 2;
                assert!(!strikes[i].clear, "near miss became a contact {run}:{i}");
                if r.normal_impulse > 1e-10 && first[i].is_none() {
                    first[i] = Some(step.time);
                    let n = if r.first == left { r.normal } else { -r.normal };
                    assert!(
                        n.distance(strikes[i].up) <= 1e-8,
                        "wrong face {run}:{i}: {n:?}"
                    );
                }
            }
        }
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(
                (x.pose, x.linear, x.angular, x.sleeping),
                (y.pose, y.linear, y.angular, y.sleeping),
                "parallel divergence run={run} id={}",
                x.id
            );
        }
        for p in [&mut initial, &mut a] {
            p.sort_by_key(|b| b.id);
        }
        for (i, (strike, t)) in strikes.iter().zip(first).enumerate() {
            let j = i * 2;
            let u = initial[j].linear;
            if strike.clear {
                assert!(t.is_none());
                for k in j..j + 2 {
                    assert_eq!((a[k].linear, a[k].angular), (u, initial[k].angular));
                }
                continue;
            }
            let t = t.unwrap_or_else(|| panic!("missed rotating paddle {run}:{i}"));
            let error = (strike.time - t).abs();
            peak = peak.max(error);
            assert!(
                error <= 1e-8 / strike.min_speed + 1e-12,
                "{run}:{i} {t} expected {}",
                strike.time
            );
            let e = |b: &[Body]| energy(&b[j], u) + energy(&b[j + 1], u);
            assert!(e(&a) < e(&initial));
            if !a[j + 1].prescribed {
                assert!((a[j + 1].linear - u).dot(strike.up) > 0.);
                let dp =
                    (a[j].linear - u) * a[j].mass.kg + (a[j + 1].linear - u) * a[j + 1].mass.kg;
                assert!(dp.length() < 1e-9);
            }
        }
    }
    eprintln!("rotating lanes: time_error={peak:e}s local_groups={groups} retries={retries}");
    assert!(groups > 0);
    assert_eq!(retries, 0);
}

#[test]
fn simultaneous_rotors_dispatch_and_closed_pool_replays_the_same_boundary() {
    let mut initial = Vec::new();
    for i in 0..LANES {
        let mut pair = Vec::new();
        let strike = lane(63, 1, true, &mut pair);
        assert!(!strike.clear);
        for mut b in pair {
            b.id += 2 * i as u64;
            b.pose.translation.z += i as f64 * 8.;
            initial.push(b);
        }
    }
    let mut reference = initial.clone();
    let audit = BroadPhase::default()
        .step_with_audit(&mut reference, DT)
        .unwrap();
    let scheduler = TaskScheduler::new(TaskLimits {
        workers: 3,
        ..TaskLimits::default()
    })
    .unwrap();
    let executor = scheduler.executor();
    let mut pool = Some(scheduler);
    for closed in [false, true] {
        if closed {
            drop(pool.take());
        }
        let mut states = initial.clone();
        let mut broad = BroadPhase::default();
        broad.set_executor(Some(executor.clone()));
        broad.step(&mut states, DT).unwrap();
        let work = broad.island_stats();
        assert!(work.groups >= LANES);
        assert_eq!(work.retries, usize::from(closed));
        assert_eq!(work.tasks > 0, !closed);
        assert_eq!(broad.step_stats().sweep_queries + 1, audit.substeps.len());
        for (a, b) in states.iter().zip(&reference) {
            assert_eq!(
                (a.pose, a.linear, a.angular, a.sleeping),
                (b.pose, b.linear, b.angular, b.sleeping)
            );
        }
    }
}
