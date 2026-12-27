use glam::{DQuat, DVec2, DVec3};
use isleward_physics::{
    Body, Collider, DT, HZ, Mass, Pose, broad_phase::BroadPhase, solver::ContactDiagnostic,
};

const G: f64 = 9.81;
const SUBSTEPS: usize = 4;
const H: f64 = DT / SUBSTEPS as f64;
const FOOT: f64 = 0.125;

fn block(id: u64, center: DVec3, size: DVec3, kg: f64) -> Body {
    let h = 0.5 * size;
    Body {
        id,
        pose: Pose {
            translation: center,
            ..Pose::IDENTITY
        },
        mass: Mass::cuboid(-h, h, kg),
        colliders: [Collider::cuboid(-h, h)].into(),
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        gravity: if kg == 0. { DVec3::ZERO } else { -G * DVec3::Z },
        prescribed: kg == 0.,
        sleeping: false,
    }
}

fn get(bodies: &[Body], id: u64) -> &Body {
    bodies.iter().find(|b| b.id == id).unwrap()
}

fn same_motion(actual: &[Body], expected: &[Body], case: &str, tick: u64) {
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(
            (a.id, a.pose, a.linear, a.angular, a.sleeping),
            (b.id, b.pose, b.linear, b.angular, b.sleeping),
            "{case} tick={tick} id={}",
            a.id
        );
    }
}

#[derive(Default)]
struct Sweep {
    live: BroadPhase,
    traced: BroadPhase,
    tick: u64,
    max_impulse: f64,
    max_torque: f64,
    max_drift: f64,
    max_speed: f64,
}

impl Sweep {
    fn step(&mut self, bodies: &mut [Body], case: &str) -> Vec<ContactDiagnostic> {
        self.tick += 1;
        let mut copy = bodies.to_vec();
        let rows = self
            .traced
            .step_with_diagnostics(&mut copy, DT)
            .unwrap_or_else(|e| panic!("{case} tick={}: {e}", self.tick));
        self.live
            .step(bodies, DT)
            .unwrap_or_else(|e| panic!("{case} tick={}: {e}", self.tick));
        same_motion(bodies, &copy, case, self.tick);
        for c in &rows {
            assert!(
                c.normal_impulse >= 0.
                    && c.friction_impulse.length() <= 0.65 * c.normal_impulse + 1e-12,
                "{case} tick={} {c:?}",
                self.tick
            );
        }
        rows
    }

    fn balanced(
        &mut self,
        bodies: &[Body],
        start: &[Body],
        rows: &[ContactDiagnostic],
        velocity: DVec3,
        case: &str,
        (impulse_limit, speed_limit): (f64, f64),
    ) {
        for b in bodies.iter().filter(|b| !b.prescribed) {
            let mut impulse = b.gravity * b.mass.kg * DT;
            let mut torque = DVec3::ZERO;
            for c in rows {
                let j = c.normal * c.normal_impulse + c.friction_impulse;
                let j = if c.first == b.id {
                    -j
                } else if c.second == b.id {
                    j
                } else {
                    continue;
                };
                impulse += j;
                let center = b.center() - (DT - c.time) * velocity;
                torque += (c.point - center).cross(j);
            }
            let speed = b.linear.distance(velocity).max(b.angular.length());
            let drift = b
                .center()
                .distance(get(start, b.id).center() + velocity * (self.tick as f64 * DT));
            self.max_impulse = self.max_impulse.max(impulse.length());
            self.max_torque = self.max_torque.max(torque.length());
            self.max_speed = self.max_speed.max(speed);
            self.max_drift = self.max_drift.max(drift);
            assert!(
                impulse.length() < impulse_limit
                    && torque.length() < impulse_limit
                    && speed < speed_limit
                    && drift < 1e-5,
                "{case} tick={} id={} impulse={impulse} torque={torque} speed={speed:e} drift={drift:e}",
                self.tick,
                b.id
            );
        }
    }

    fn report(&self, case: &str) {
        eprintln!(
            "{case} ticks={} max_J={:.3e} max_L={:.3e} max_v_or_w={:.3e} max_drift={:.3e}",
            self.tick, self.max_impulse, self.max_torque, self.max_speed, self.max_drift
        );
    }
}

fn vertical(rows: &[ContactDiagnostic], lower: u64, upper: u64) -> f64 {
    rows.iter()
        .map(|c| {
            let j = c.normal.z * c.normal_impulse + c.friction_impulse.z;
            if (c.first, c.second) == (lower, upper) {
                j
            } else if (c.first, c.second) == (upper, lower) {
                -j
            } else {
                0.
            }
        })
        .sum()
}

fn support_steps(rows: &[ContactDiagnostic]) -> [&[ContactDiagnostic]; SUBSTEPS] {
    let mut groups = rows.chunk_by(|a, b| a.time == b.time);
    let steps = std::array::from_fn(|i| {
        let group = groups.next().expect("missing support impulse");
        assert_eq!(group[0].time, i as f64 * H);
        group
    });
    assert!(groups.next().is_none());
    steps
}

fn tripod(rows: &[ContactDiagnostic], top: f64, case: &str) {
    let kg = 160. + 200. + top;
    let x = (200. * 0.625 + top * 0.6875) / kg;
    let y = (200. * 0.375 + top * 0.4375) / (kg * 0.75);
    // 三脚有限接触面允许压力中心各偏移 FOOT，不能强制中心点反力。
    let dx = FOOT;
    let dy = FOOT / 0.75;
    for (id, ratio, radius) in [(1, x + y, dx + dy), (2, 1. - x, dx), (3, 1. - y, dy)] {
        let fraction = vertical(rows, id, 10) / (kg * G * DT);
        assert!(
            (fraction - 0.5 * ratio).abs() <= 0.5 * radius + 1e-12,
            "{case} id={id} fraction={fraction}"
        );
    }
    assert_eq!(vertical(rows, 4, 10), 0., "{case}");
}

#[test]
fn three_and_four_feet_redistribute_eccentric_load_before_tipping() {
    for velocity in [
        DVec3::ZERO,
        DVec3::new(3.75, -1.875, 0.),
        DVec3::new(2.3, -0.8, 0.),
    ] {
        for side in [-1., 1.] {
            for top in [80., 400.] {
                let case = format!("feet v={velocity} side={side} top={top}");
                let mut bodies = vec![];
                for (id, x, y) in [
                    (1, 1., 0.75),
                    (2, -1., 0.75),
                    (3, 1., -0.75),
                    (4, -1., -0.75),
                ] {
                    bodies.push(block(
                        id,
                        DVec3::new(side * x, y, -0.25),
                        DVec3::new(2. * FOOT, 2. * FOOT, 0.5),
                        0.,
                    ));
                }
                bodies.push(block(
                    10,
                    DVec3::Z * 0.125,
                    DVec3::new(2.75, 2., 0.25),
                    160.,
                ));
                bodies.push(block(
                    11,
                    DVec3::new(side * 0.625, 0.375, 0.625),
                    DVec3::splat(0.75),
                    200.,
                ));
                let mut cargo = block(
                    12,
                    DVec3::new(side * 0.6875, 0.4375, 1.25),
                    DVec3::splat(0.5),
                    top,
                );
                cargo.linear = velocity;
                for b in &mut bodies {
                    b.linear = velocity;
                }
                let mut start = bodies.clone();
                start.push(cargo.clone());
                let mut sweep = Sweep::default();
                for tick in 1..=2 * HZ {
                    if tick == 9 {
                        cargo.pose.translation += 8. * DT * velocity;
                        bodies.push(cargo.clone());
                    }
                    if tick == 17 {
                        bodies
                            .iter_mut()
                            .find(|b| b.id == 4)
                            .unwrap()
                            .pose
                            .translation
                            .z -= 3.;
                    }
                    if tick == 31 {
                        bodies.reverse();
                    }
                    let rows = sweep.step(&mut bodies, &case);
                    sweep.balanced(&bodies, &start, &rows, velocity, &case, (1e-9, 1e-11));
                    if tick >= 17 {
                        tripod(&rows, top, &case);
                    }
                    if [8, 16, 30, 2 * HZ].contains(&tick) {
                        let asleep = velocity != DVec3::ZERO || tick == 2 * HZ;
                        for b in bodies.iter().filter(|b| !b.prescribed) {
                            assert_eq!(b.sleeping, asleep, "{case} tick={tick} id={}", b.id);
                        }
                    }
                }
                sweep.report(&case);
                for b in &mut bodies {
                    match b.id {
                        1 => b.pose.translation.z -= 3.,
                        4 => b.pose.translation.z += 3.,
                        _ => {}
                    }
                }
                let mut cold = bodies.clone();
                for b in &mut cold {
                    b.sleeping = false;
                }
                BroadPhase::default().step(&mut cold, DT).unwrap();
                let mut tipped = false;
                for tick in 1..=2 * HZ {
                    let rows = sweep.step(&mut bodies, &case);
                    let pallet = get(&bodies, 10);
                    if tick == 1 {
                        same_motion(&bodies, &cold, &case, sweep.tick);
                        assert_eq!(vertical(&rows, 1, 10), 0., "{case}");
                        assert!(
                            !pallet.sleeping && side * pallet.angular.y - pallet.angular.x > 0.,
                            "{case} w={}",
                            pallet.angular
                        );
                    }
                    if get(&bodies, 12).center().z < 0.75
                        && (pallet.pose.rotation * DVec3::new(side, 1., 0.)).z < -0.1
                    {
                        eprintln!("{case} tipped_tick={tick}");
                        tipped = true;
                        break;
                    }
                }
                assert!(tipped, "{case} {:?}", get(&bodies, 12).pose);
            }
        }
    }
}

#[test]
fn split_piers_carry_a_dropped_rotated_crate_across_the_gap() {
    for (side, reverse) in [(-1., true), (1., false), (-1., false), (1., true)] {
        for kg in [120., 480.] {
            for tilt in [0_f64, 1.] {
                let case = format!("gap side={side} kg={kg} tilt={tilt} reverse={reverse}");
                let mut bodies = vec![block(0, -0.25 * DVec3::Z, DVec3::new(12., 12., 0.5), 0.)];
                for (id, x) in [(1, -0.75), (2, 0.75)] {
                    bodies.push(block(
                        id,
                        DVec3::new(x, 0., 0.25),
                        DVec3::new(0.625, 0.875, 0.5),
                        125.,
                    ));
                }
                bodies.push(block(
                    3,
                    DVec3::Z * 0.625,
                    DVec3::new(2.5, 1.25, 0.25),
                    180.,
                ));
                if reverse {
                    bodies.reverse();
                }
                let mut sweep = Sweep::default();
                let initial = bodies.clone();
                for tick in 1..=HZ / 2 + 2 {
                    let rows = sweep.step(&mut bodies, &case);
                    sweep.balanced(&bodies, &initial, &rows, DVec3::ZERO, &case, (1e-7, 1e-7));
                    if tick <= HZ / 2 {
                        assert!(
                            bodies.iter().all(|b| b.prescribed || !b.sleeping),
                            "{case} tick={tick}"
                        );
                    }
                }
                assert!(
                    bodies.iter().all(|b| b.prescribed || b.sleeping),
                    "{case} before drop"
                );
                let size = DVec3::new(1.25, 0.75, 0.5);
                let rotation = DQuat::from_rotation_z(side * 0.13)
                    * DQuat::from_rotation_y(side * tilt.to_radians());
                let bottom = (rotation.inverse() * DVec3::Z).abs().dot(size) * 0.5;
                let mut load = block(
                    4,
                    DVec3::new(side * 0.375, 0.0625, 0.75 + bottom + 0.06),
                    size,
                    kg,
                );
                load.pose.rotation = rotation;
                bodies.push(load);
                let mut rest = None;
                let mut hit = false;
                for tick in 1..=60 * HZ {
                    let rows = sweep.step(&mut bodies, &case);
                    if !hit && vertical(&rows, 3, 4) > 0. {
                        assert!(
                            tick <= HZ / 4
                                && vertical(&rows, 1, 3) + vertical(&rows, 2, 3) > 180. * G * DT,
                            "{case} hit={tick}"
                        );
                        hit = true;
                    }
                    if tick <= 30 * HZ {
                        continue;
                    }
                    let mut count = [0; SUBSTEPS];
                    let mut peaks = DVec2::ZERO;
                    for (i, step) in support_steps(&rows).into_iter().enumerate() {
                        for c in step.iter().filter(|c| c.first == 4 || c.second == 4) {
                            assert!(c.first == 3 || c.second == 3, "{case} tick={tick} {c:?}");
                            count[i] += usize::from(c.normal_impulse > 0.);
                            peaks.x = peaks.x.max(c.normal_impulse);
                            peaks.y = peaks.y.max(c.friction_impulse.length());
                        }
                        assert!(
                            (vertical(step, 3, 4) - kg * G * H).abs() < 1e-7,
                            "{case} tick={tick} substep={i}"
                        );
                    }
                    let (start, points, expected) =
                        rest.get_or_insert_with(|| (bodies.clone(), count, peaks));
                    assert!(
                        count.iter().all(|&n| n >= 3)
                            && count == *points
                            && peaks.abs_diff_eq(*expected, 1e-6),
                        "{case} tick={tick} points={count:?} peaks={peaks} expected={expected}"
                    );
                    sweep.balanced(&bodies, start, &rows, DVec3::ZERO, &case, (1e-7, 1e-7));
                    for id in [1, 2] {
                        let reaction = vertical(&rows, id, 3);
                        assert!(
                            reaction > 0.
                                && (vertical(&rows, 0, id) - reaction - 125. * G * DT).abs() < 1e-7,
                            "{case} tick={tick} pier={id} reaction={reaction}"
                        );
                    }
                    assert!(
                        (vertical(&rows, 3, 4) - kg * G * DT).abs() < 1e-7
                            && get(&bodies, 4).center().z > 0.99,
                        "{case} tick={tick}"
                    );
                }
                assert!(hit, "{case}");
                sweep.report(&case);
            }
        }
    }
}

fn deck(slots: &[f64]) -> std::sync::Arc<[Collider]> {
    slots
        .iter()
        .map(|&x| {
            Collider::cuboid(
                DVec3::new(x - 0.5, -0.75, -0.25),
                DVec3::new(x + 0.5, 0.75, 0.25),
            )
        })
        .collect()
}

#[test]
fn recut_with_unchanged_bounds_releases_only_the_unsupported_branch() {
    for side in [-1., 1.] {
        for velocity in [
            DVec3::ZERO,
            DVec3::new(3.75, -1.875, 0.),
            DVec3::new(2.3, -0.8, 0.),
        ] {
            for (mass, offset) in [(20., 0.125), (400., 0.125), (80., 0.), (1000., 0.)] {
                let uniform = mass == 1000.;
                let (base_kg, height, width) = if uniform {
                    (1000., 1., 1.)
                } else {
                    (80., 0.75, 0.5)
                };
                let case = format!("recut side={side} v={velocity} mass={mass} offset={offset}");
                let mut base = block(0, -0.25 * DVec3::Z, DVec3::new(11., 1.5, 0.5), 0.);
                base.colliders = deck(&[-5., -2., 2., 5.]);
                let mut bodies = vec![base];
                for (id, x) in [(1, side * 2.), (3, -side * 2.)] {
                    bodies.push(block(
                        id,
                        DVec3::new(x, 0., 0.5 * height),
                        DVec3::splat(height),
                        base_kg,
                    ));
                    bodies.push(block(
                        id + 1,
                        DVec3::new(x + offset, 0., height + 0.5 * width),
                        DVec3::splat(width),
                        mass,
                    ));
                }
                for b in &mut bodies {
                    b.linear = velocity;
                }
                let start = bodies.clone();
                let mut sweep = Sweep::default();
                for _ in 0..HZ {
                    let rows = sweep.step(&mut bodies, &case);
                    sweep.balanced(&bodies, &start, &rows, velocity, &case, (1e-9, 1e-11));
                }
                assert!(bodies[1..].iter().all(|b| b.sleeping), "{case}");
                let stats = sweep.live.island_stats();
                eprintln!(
                    "{case} fixed={} restored={}",
                    stats.fixed_rows, stats.restored_rows
                );
                let stationary = velocity == DVec3::ZERO;
                assert_eq!(
                    stats.restored_rows,
                    if stationary { 16 * SUBSTEPS } else { 0 },
                    "{case}"
                );
                assert!(
                    stats.fixed_rows <= stats.restored_rows && stats.fixed_rows.is_multiple_of(16),
                    "{case}"
                );
                bodies[0].colliders = deck(&[-5., -side * 2., 0., 5.]);
                for tick in 1..=HZ / 4 {
                    let rows = sweep.step(&mut bodies, &case);
                    let stats = sweep.live.island_stats();
                    assert_eq!(stats.fixed_rows, 0, "{case}");
                    let reusable_steps = if stationary {
                        SUBSTEPS - usize::from(tick == 1)
                    } else {
                        0
                    };
                    assert!(
                        stats.restored_rows <= reusable_steps * 8,
                        "{case} {stats:?}"
                    );
                    for step in support_steps(&rows) {
                        assert_eq!(vertical(step, 0, 1), 0., "{case} tick={tick}");
                        assert!(
                            (vertical(step, 0, 3) - (base_kg + mass) * G * H).abs() < 1e-9,
                            "{case} tick={tick} t={}",
                            step[0].time
                        );
                    }
                    assert!(
                        (vertical(&rows, 0, 3) - (base_kg + mass) * G * DT).abs() < 1e-9,
                        "{case} tick={tick}"
                    );
                    let t = tick as f64 * DT;
                    for b in &bodies[1..] {
                        let falling = b.id <= 2;
                        let expected = if falling {
                            velocity - G * t * DVec3::Z
                        } else {
                            velocity
                        };
                        let drop = get(&start, b.id).center().z - b.center().z;
                        assert!(
                            b.sleeping != falling
                                && b.linear.distance(expected) < 1e-12
                                && b.angular.length() < 1e-12,
                            "{case} tick={tick} id={} sleeping={} v={} w={}",
                            b.id,
                            b.sleeping,
                            b.linear,
                            b.angular
                        );
                        assert!(
                            if falling {
                                (drop - 0.5 * G * t * (t + H)).abs() < 1e-12
                            } else {
                                drop.abs() < 1e-12
                            },
                            "{case} tick={tick} id={} drop={drop}",
                            b.id
                        );
                    }
                }
                sweep.report(&case);
            }
        }
    }
}
