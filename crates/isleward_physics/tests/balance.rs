use glam::{DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase};
use std::sync::Arc;

const G: f64 = 9.81;
const SUBSTEPS: usize = 4;
const THICKNESS: f64 = 0.125;
const ARM: f64 = 1.5;

fn block(id: u64, center: DVec3, size: DVec3, density: f64) -> Body {
    let h = size * 0.5;
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-h, h, density * size.element_product()),
        prescribed: false,
        colliders: Arc::from([Collider::cuboid(-h, h)]),
        gravity: -G * DVec3::Z,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        sleeping: false,
    }
}

fn seesaw(side: f64, right_density: f64) -> [Body; 4] {
    let mut base = block(1, -0.5 * DVec3::Z, DVec3::new(0.25, 1., 1.), 1000.);
    base.prescribed = true;
    base.gravity = DVec3::ZERO;
    base.colliders = Arc::from([
        base.colliders[0].clone(),
        Collider::cuboid(DVec3::new(-10., -10., -1.), DVec3::new(10., 10., -0.5)),
    ]);
    let plank = block(
        2,
        0.5 * THICKNESS * DVec3::Z,
        DVec3::new(4., 1., THICKNESS),
        1000.,
    );
    let z = THICKNESS + 0.5 * side;
    let size = DVec3::splat(side);
    [
        base,
        plank,
        block(3, DVec3::new(-ARM, 0., z), size, 1000.),
        block(4, DVec3::new(ARM, 0., z), size, right_density),
    ]
}

fn check_balance(mut bodies: [Body; 4]) {
    let mut broad = BroadPhase::default();
    let relative = |b: &[Body; 4]| [2, 3].map(|i| b[i].center() - b[0].center());
    let start = relative(&bodies);
    let target = bodies[0].center() + 60. * bodies[0].linear;
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    let mut drift = [0_f64; 2];
    let mut height_error = 0_f64;
    for tick in 1..=60 * HZ {
        broad.step(&mut bodies, DT).unwrap();
        for (i, pos) in relative(&bodies).into_iter().enumerate() {
            assert!(pos.is_finite(), "tick={tick}, pos={pos}");
            drift[i] = drift[i].max((pos - start[i]).truncate().length());
            height_error = height_error.max((pos.z - start[i].z).abs());
            if tick > 30 * HZ {
                low[i] = low[i].min(pos.z);
                high[i] = high[i].max(pos.z);
            }
        }
    }
    let pp_mm = [0, 1].map(|i| 1000. * (high[i] - low[i]));
    let drift_mm = drift.map(|d| 1000. * d);
    eprintln!("pp_mm={pp_mm:?}, drift_mm={drift_mm:?}, height_error_m={height_error}");
    assert!(bodies[0].center().distance(target) < 0.001);
    assert!(pp_mm.iter().all(|&p| p < 0.1) && drift_mm.iter().all(|&d| d < 1.));
    assert!(height_error < THICKNESS / 2.);
}

#[test]
fn balanced_125kg_crates() {
    check_balance(seesaw(0.5, 1000.));
}

#[test]
fn balanced_1000kg_crates() {
    check_balance(seesaw(1., 1000.));
}

#[test]
fn reversed_crates_on_translating_base() {
    let mut bodies = seesaw(1., 1000.);
    bodies.swap(2, 3);
    for (i, body) in bodies.iter_mut().enumerate() {
        body.id = i as u64 + 1;
        body.linear = DVec3::new(1., -0.5, 0.);
    }
    check_balance(bodies);
}

#[test]
fn light_bias_inside_support_remains_balanced() {
    // 增重 40% 后质心偏移 75/800 m，仍在支点半宽内。
    check_balance(seesaw(0.5, 1400.));
}

#[test]
fn tilted_edge_contact_corrects_the_intersection_inside_the_projected_patch() {
    let [_, mut plank, _, mut load] = seesaw(1., 1400.);
    plank.pose = Pose {
        translation: DVec3::new(
            4.1018946623587425e-5,
            2.385406957887909e-17,
            0.06258186422507536,
        ),
        rotation: DQuat::from_xyzw(
            4.215739204388181e-17,
            0.00032749512275261257,
            1.516236455388149e-17,
            0.999999946373471,
        ),
    };
    load.pose = Pose {
        translation: DVec3::new(1.500418688880021, -4.998880553476969e-6, 0.6241031580354851),
        rotation: DQuat::from_xyzw(
            4.998880356881348e-6,
            0.0003363924039673951,
            -1.3416669250616808e-9,
            0.9999999434075793,
        ),
    };
    let gap = |a: &Body, b: &Body| {
        let n = (b.pose.rotation * DVec3::X)
            .cross(a.pose.rotation * DVec3::Y)
            .normalize();
        let low = b.pose.point(DVec3::new(0., -0.5, -0.5));
        let high = a.pose.point(DVec3::new(2., 0., 0.0625));
        (low - high).dot(n)
    };
    assert!((gap(&plank, &load) + 9.99e-6).abs() < 1e-12);
    for i in 0..2 {
        let mut bodies = [plank.clone(), load.clone()];
        bodies.swap(0, i);
        BroadPhase::default().step(&mut bodies, DT).unwrap();
        let d = gap(&bodies[i], &bodies[1 - i]);
        assert!(d.abs() <= 1e-10, "order={i} gap={d:e}");
        assert_eq!(bodies[0].linear, bodies[1].linear);
        assert!(bodies.iter().all(|b| b.angular == DVec3::ZERO));
    }
}

#[test]
fn heavy_bias_beyond_support_tips_toward_heavier_crate() {
    // 质心偏移 600/2900 m，绕右缘净力矩约 2330 N·m。
    let mut bodies = seesaw(1., 1400.);
    let mut broad = BroadPhase::default();
    for _ in 0..HZ {
        broad.step(&mut bodies, DT).unwrap();
        let plank = bodies[1].pose;
        let right = plank.point(DVec3::new(ARM, 0., -0.5 * THICKNESS));
        let left = plank.point(DVec3::new(-ARM, 0., -0.5 * THICKNESS));
        if right.z < -THICKNESS && left.z > 0. {
            return;
        }
    }
    panic!("plank did not tip: {:?}", bodies[1].pose);
}

#[test]
fn tipping_does_not_drive_crates_or_pivot_through_the_plank() {
    let mut bodies = seesaw(1., 1400.);
    let mut broad = BroadPhase::default();
    for tick in 1..=HZ {
        broad.step(&mut bodies, DT).unwrap();
        let [base, plank, left, right] = &bodies;
        for b in [base, left, right] {
            let sign = if b.prescribed { -1. } else { 1. };
            let half = b.colliders[0].max;
            for x in [-half.x, half.x] {
                for y in [-half.y, half.y] {
                    let p = plank
                        .pose
                        .local(b.pose.point(DVec3::new(x, y, -sign * half.z)));
                    if p.x.abs() <= 2. && p.y.abs() <= 0.5 {
                        let gap = sign * p.z - 0.5 * THICKNESS;
                        assert!(gap >= -0.0001, "tick={tick}, id={}, gap={gap}, {p:?}", b.id);
                    }
                }
            }
        }
    }
}

#[test]
fn removing_support_releases_the_entire_stack() {
    let mut bodies = seesaw(1., 1000.);
    let mut broad = BroadPhase::default();
    for _ in 0..HZ {
        broad.step(&mut bodies, DT).unwrap();
    }
    let momentum = |b: &[Body]| b.iter().map(|b| b.mass.kg * b.linear).sum::<DVec3>();
    let start = [1, 2, 3].map(|i| bodies[i].center().z);
    let free = &mut bodies[1..];
    let initial = momentum(free);
    let mass: f64 = free.iter().map(|b| b.mass.kg).sum();
    let ticks = HZ / 4;
    for _ in 0..ticks {
        broad.step(free, DT).unwrap();
    }
    let t = ticks as f64 * DT;
    let dv = (momentum(free) - initial) / mass;
    assert!((dv + G * t * DVec3::Z).length() < 1e-6, "dv={dv}");
    let drop = 0.5 * G * t * (t + DT / SUBSTEPS as f64);
    for (body, z) in free.iter().zip(start) {
        assert!((z - body.center().z - drop).abs() < 1e-12, "id={}", body.id);
    }
}

#[test]
fn translating_support_survives_reordering_without_double_loading() {
    let mut bodies = seesaw(1., 1000.);
    let velocity = DVec3::new(1., -0.5, 0.);
    for b in &mut bodies {
        b.linear = velocity;
    }
    let mut broad = BroadPhase::default();
    let cold = broad.step_with_convergence(&mut bodies, DT).unwrap();
    bodies.reverse();
    let reordered = broad.step_with_convergence(&mut bodies, DT).unwrap();
    let h = DT / SUBSTEPS as f64;
    for reports in [cold, reordered] {
        assert_eq!(reports.len(), SUBSTEPS, "{reports:?}");
        for (i, s) in reports.iter().enumerate() {
            assert_eq!(s.time, i as f64 * h);
            assert_eq!(s.constraints, 12);
            assert_eq!(s.warm_rows, if i == 0 { 0 } else { 12 }, "{reports:?}");
        }
    }
    let before = bodies.clone();
    let loads = broad.step_with_diagnostics(&mut bodies, DT).unwrap();
    assert_eq!(loads.len(), SUBSTEPS * 12);
    for body in before.iter().filter(|b| !b.prescribed) {
        let mut impulse_sum = DVec3::ZERO;
        let mut torque_sum = DVec3::ZERO;
        for (i, rows) in loads.as_chunks::<12>().0.iter().enumerate() {
            let t = i as f64 * h;
            let center = body.center() + velocity * t;
            let mut total = DVec3::ZERO;
            let mut torque = DVec3::ZERO;
            for c in rows {
                let j = c.normal * c.normal_impulse + c.friction_impulse;
                let j = if c.first == body.id {
                    -j
                } else if c.second == body.id {
                    j
                } else {
                    continue;
                };
                assert_eq!(c.time, t);
                assert!(c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-12);
                total += j;
                torque += (c.point - center).cross(j);
            }
            assert!((total + body.gravity * body.mass.kg * h).length() < 1e-9);
            assert!(torque.length() < 1e-9);
            impulse_sum += total;
            torque_sum += torque;
        }
        assert!((impulse_sum + body.gravity * body.mass.kg * DT).length() < 1e-9);
        assert!(torque_sum.length() < 1e-9);
    }
    assert!(bodies.iter().all(|b| b.linear.distance(velocity) < 1e-11));
}

#[test]
fn changed_contact_rejects_the_entire_stale_seed() {
    for change in 0..6 {
        let mut bodies = seesaw(0.5, 1000.);
        let mut broad = BroadPhase::default();
        broad.step(&mut bodies, DT).unwrap();
        let mut dt = DT;
        let right = &mut bodies[3];
        match change {
            0 => right.colliders = Arc::from(right.colliders.to_vec()),
            1 => right.id += 100,
            2 => right.mass.kg *= 1.25,
            3 => right.linear.x += 2.,
            4 => right.pose.translation.y += 0.01,
            _ => dt *= 0.5,
        }
        let mut reference = bodies.clone();
        let warm = broad.step_with_convergence(&mut bodies, dt).unwrap();
        assert_eq!(warm[0].time, 0.);
        assert_eq!(warm[0].warm_rows, 0, "{change}: {warm:?}");
        for s in warm.iter().filter(|s| s.warm_rows != 0) {
            assert!(
                (1..SUBSTEPS).any(|i| s.time == i as f64 * dt / SUBSTEPS as f64),
                "{change}: {s:?}"
            );
        }
        BroadPhase::default().step(&mut reference, dt).unwrap();
        for (body, cold) in bodies.iter().zip(reference) {
            assert_eq!(body.pose, cold.pose, "{change}");
            assert_eq!(body.linear, cold.linear, "{change}");
            assert_eq!(body.angular, cold.angular, "{change}");
        }
    }
}

#[test]
fn unloading_one_group_does_not_invalidate_its_neighbour_on_the_same_deck() {
    let mut bodies = seesaw(1., 1000.);
    bodies[1] = block(2, DVec3::new(0., 0., 0.5), DVec3::ONE, 1000.);
    bodies[2] = block(3, DVec3::new(-3., 0., -0.5), DVec3::ONE, 1000.);
    bodies[3] = block(4, DVec3::new(0., 0., 1.5), DVec3::ONE, 1000.);
    let mut broad = BroadPhase::default();
    broad.step(&mut bodies, DT).unwrap();
    let reports = broad.step_with_convergence(&mut bodies[..3], DT).unwrap();
    assert_eq!(reports[0].warm_rows, 4, "{reports:?}");
    for body in &bodies[1..3] {
        assert!(body.linear.length() < 1e-10 && body.angular.length() < 1e-10);
    }
}

#[test]
fn hundredfold_top_mass_does_not_crush_the_support_stack() {
    let mut bodies = vec![block(1, -0.5 * DVec3::Z, DVec3::new(10., 10., 1.), 1.)];
    bodies[0].prescribed = true;
    bodies[0].gravity = DVec3::ZERO;
    for i in 1..=4 {
        let density = if i == 4 { 10_000. } else { 100. };
        bodies.push(block(
            i + 1,
            DVec3::Z * (i as f64 - 0.5),
            DVec3::ONE,
            density,
        ));
    }
    let mut broad = BroadPhase::default();
    let mut warm = 0;
    for _ in 0..60 * HZ {
        for s in broad.step_with_convergence(&mut bodies, DT).unwrap() {
            assert!(s.stopped_by_delta && s.max_normal_error_mps < 1e-9, "{s:?}");
            warm += s.warm_rows;
        }
        for (i, body) in bodies.iter().enumerate().skip(1) {
            let start = DVec3::Z * (i as f64 - 0.5);
            assert!(body.center().distance(start) < 1e-5, "{i}: {:?}", body.pose);
        }
    }
    assert!(warm > 0);
}
