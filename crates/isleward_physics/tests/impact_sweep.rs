use glam::{DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, Mass, Pose, broad_phase::BroadPhase};

const BAND_M: f64 = 1e-8;
const CLOCK_S: f64 = 1e-13;
const X: DVec3 = DVec3::X;

#[derive(Clone, Debug)]
struct Train {
    kg: Vec<f64>,
    speed: Vec<f64>,
    gap: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Block {
    start: usize,
    kg: f64,
    momentum: f64,
    moment: f64,
}

impl Block {
    fn speed(self) -> f64 {
        self.momentum / self.kg
    }

    fn offset(self) -> f64 {
        self.moment / self.kg
    }
}

struct Reference {
    x: Vec<f64>,
    speed: Vec<f64>,
    impulse: Vec<f64>,
    first: Vec<Option<f64>>,
    earliest: Vec<Option<f64>>,
}

impl Train {
    fn new(kg: &[f64], speed: &[f64], gaps_1024: &[u32]) -> Self {
        assert_eq!(kg.len(), speed.len());
        assert_eq!(kg.len(), gaps_1024.len() + 1);
        Self {
            kg: kg.to_vec(),
            speed: speed.to_vec(),
            gap: gaps_1024.iter().map(|&g| f64::from(g) / 1024.).collect(),
        }
    }

    // 去掉箱宽后，受压块的质心沿初始自由轨迹的加权均值运动；同刻只合并逆序的相邻块。
    fn impacts(&self, reserve: &[f64]) -> (Vec<Block>, Vec<Option<f64>>) {
        let mut offset = 0.;
        let mut blocks = Vec::new();
        for (i, &kg) in self.kg.iter().enumerate() {
            if i > 0 {
                offset += self.gap[i - 1] - reserve[i - 1];
            }
            blocks.push(Block {
                start: i,
                kg,
                momentum: kg * self.speed[i],
                moment: kg * offset,
            });
        }
        let mut first = vec![None; self.gap.len()];
        let mut now = 0.;
        loop {
            let mut next = None;
            let mut time = DT;
            for (i, pair) in blocks.windows(2).enumerate() {
                let [a, b] = [pair[0], pair[1]];
                let closing = a.momentum * b.kg - b.momentum * a.kg;
                if closing <= 0. {
                    continue;
                }
                let arrival = ((b.moment * a.kg - a.moment * b.kg) / closing).max(now);
                if arrival <= time {
                    next = Some(i);
                    time = arrival;
                }
            }
            let Some(i) = next else { break };
            let right = blocks.remove(i + 1);
            first[right.start - 1] = Some(time);
            let left = &mut blocks[i];
            left.kg += right.kg;
            left.momentum += right.momentum;
            left.moment += right.moment;
            now = time;
        }
        (blocks, first)
    }

    fn reference(&self) -> Reference {
        let (blocks, first) = self.impacts(&vec![0.; self.gap.len()]);
        // 各次追及最多提前一个接受带；刻首已传力的贴合面不贡献虚拟间隙。
        let reserve: Vec<_> = first
            .iter()
            .map(|t| if *t == Some(0.) { 0. } else { BAND_M })
            .collect();
        let (_, earliest) = self.impacts(&reserve);
        let mut x = vec![0.; self.kg.len()];
        let mut speed = vec![0.; self.kg.len()];
        let mut impulse = vec![0.; self.gap.len()];
        let mut end = self.kg.len();
        for b in blocks.iter().rev() {
            let mut p = 0.;
            for i in b.start..end {
                x[i] = i as f64 + b.offset() + DT * b.speed();
                speed[i] = b.speed();
                p += self.kg[i] * (self.speed[i] - b.speed());
                if i + 1 < end {
                    impulse[i] = p;
                    assert!(p > 0. && first[i].is_some());
                }
            }
            end = b.start;
        }
        Reference {
            x,
            speed,
            impulse,
            first,
            earliest,
        }
    }

    fn neutral_bound(&self, r: &Reference, face: usize) -> f64 {
        if self.gap[face] != 0. || r.first[face] == Some(0.) {
            return 0.;
        }
        let mut lo = face;
        let mut hi = face + 1;
        while lo > 0 && r.first[lo - 1] == Some(0.) {
            lo -= 1;
        }
        while hi < r.first.len() && r.first[hi] == Some(0.) {
            hi += 1;
        }
        let totals = |start, end| {
            (start..=end).fold((0., 0.), |(m, p), i: usize| {
                (m + self.kg[i], p + self.kg[i] * self.speed[i])
            })
        };
        let (lm, lp) = totals(lo, face);
        let (rm, rp) = totals(face + 1, hi);
        if hi == lo + 1 || lp * rm != rp * lm {
            return 0.;
        }
        // 零压力且无分离速度的退化界面：每个贴合面四点累加的 γₖ 舍入预算，仅用于刻首。
        let scale: f64 = (lo..=hi).map(|i| self.kg[i] * self.speed[i].abs()).sum();
        let eps = 4. * (hi - lo) as f64 * f64::EPSILON;
        (eps / (1. - eps) * scale).min(1e-10)
    }

    fn bodies(&self, drift: DVec3) -> Vec<Body> {
        let h = DVec3::splat(0.5);
        let mut x = 0.;
        self.kg
            .iter()
            .enumerate()
            .map(|(i, &kg)| {
                if i > 0 {
                    x += 1. + self.gap[i - 1];
                }
                Body {
                    id: i as u64 + 1,
                    pose: Pose {
                        translation: x * X,
                        ..Pose::IDENTITY
                    },
                    linear: drift + self.speed[i] * X,
                    angular: DVec3::ZERO,
                    mass: Mass::cuboid(-h, h, kg),
                    colliders: [Collider::cuboid(-h, h)].into(),
                    gravity: DVec3::ZERO,
                    prescribed: false,
                    sleeping: false,
                }
            })
            .collect()
    }
}

#[test]
fn reference_matches_closed_form() {
    let r = Train::new(&[100.; 4], &[6., 0., 0., 5.], &[6, 3, 0]).reference();
    assert_eq!(r.speed, [2., 2., 2., 5.]);
    assert_eq!(r.impulse, [400., 200., 0.]);
    assert_eq!(r.first, [Some(1. / 1024.), Some(2. / 1024.), None]);
    let r = Train::new(&[100., 300., 200.], &[4., 0., -2.], &[8, 4]).reference();
    assert_eq!(r.speed, [0.; 3]);
    assert_eq!(r.impulse, [400.; 2]);
    assert_eq!(r.first, [Some(2. / 1024.); 2]);
    let r = Train::new(&[100.; 5], &[0., -2., 5., 1., 6.], &[0; 4]).reference();
    assert_eq!(r.speed, [-1., -1., 3., 3., 6.]);
    assert_eq!(r.impulse, [100., 0., 200., 0.]);
    assert_eq!(r.first, [Some(0.), None, Some(0.), None]);
    let r = Train::new(&[100.; 4], &[6., 0., 0., -2.], &[6, 9, 16]).reference();
    assert_eq!(r.speed, [1.; 4]);
    assert_eq!(r.impulse, [500., 400., 300.]);
    assert_eq!(
        r.first,
        [Some(1. / 1024.), Some(4. / 1024.), Some(6. / 1024.)]
    );
}

#[derive(Default)]
struct Stats {
    cases: usize,
    failures: usize,
    first_failure: Option<String>,
    worst: std::collections::BTreeMap<&'static str, (f64, usize, usize)>,
    neutral: usize,
    max_bound: f64,
    max_dv: f64,
}

struct Observed {
    bodies: Vec<Body>,
    first: Vec<Option<f64>>,
    impulse: Vec<f64>,
    initial: Vec<f64>,
}

fn observe(t: &Train, r: &Reference, drift: DVec3, order: usize, id: usize) -> Observed {
    let mut bodies = t.bodies(drift);
    match order {
        0 => (),
        1 => bodies.reverse(),
        2 => bodies.sort_by_key(|b| (b.id % 2, b.id)),
        _ => unreachable!(),
    }
    let audit = BroadPhase::default()
        .step_with_audit(&mut bodies, DT)
        .unwrap_or_else(|e| panic!("case={id} {t:?}: {e}"));
    let mut first = vec![None; t.gap.len()];
    let mut impulse = vec![0.; t.gap.len()];
    let mut initial = vec![0.; t.gap.len()];
    for row in audit.substeps.iter().flat_map(|s| &s.rows) {
        let c = row.net;
        let i = c.first.min(c.second) as usize - 1;
        assert_eq!(c.first.abs_diff(c.second), 1, "case={id} {c:?}");
        assert!(t.gap[i] < 100., "cross-field contact case={id} {c:?}");
        assert!(
            c.normal_impulse.is_finite() && c.normal_impulse >= 0. && (0.0..=DT).contains(&c.time)
        );
        impulse[i] += c.normal_impulse;
        if c.normal_impulse == 0. {
            continue;
        }
        if c.time == 0. && r.first[i] != Some(0.) && t.gap[i] == 0. {
            initial[i] += c.normal_impulse;
        } else {
            first[i].get_or_insert(c.time);
        }
    }
    if initial.iter().any(|j| *j > 0.) && std::env::var_os("ISLEWARD_IMPACT_TRACE").is_some() {
        eprintln!("trace case={id} order={order} drift={drift:?} {t:?} first={first:?}");
        for s in &audit.substeps {
            let mut net = vec![0.; t.gap.len()];
            for row in &s.rows {
                let c = row.net;
                net[c.first.min(c.second) as usize - 1] += c.normal_impulse;
            }
            eprintln!("case={id} t={:.17e} J={net:?}", s.time);
        }
    }
    bodies.sort_by_key(|b| b.id);
    for b in &mut bodies {
        b.linear -= drift;
        b.pose.translation -= DT * drift;
    }
    Observed {
        bodies,
        first,
        impulse,
        initial,
    }
}

impl Stats {
    fn check(
        &mut self,
        t: &Train,
        r: &Reference,
        drift: DVec3,
        order: usize,
        base: Option<&Observed>,
    ) -> Observed {
        let id = self.cases;
        self.cases += 1;
        let mut failed = false;
        let mut check = |name: &'static str, i: usize, got: f64, want: f64, tol: f64| {
            let error = (got - want).abs();
            let peak = self.worst.entry(name).or_default();
            if error > peak.0 {
                *peak = (error, id, i + 1);
            }
            if !error.is_finite() || !tol.is_finite() || error > tol {
                failed = true;
                self.first_failure.get_or_insert_with(|| format!("case={id} order={order} drift={drift:?} {t:?} {name}[{}] got={got:.15e} want={want:.15e} tol={tol:.3e}", i+1));
            }
        };
        let observed = observe(t, r, drift, order, id);
        let Observed {
            bodies,
            first,
            impulse,
            initial,
        } = &observed;
        let mut momentum = DVec3::ZERO;
        let mut scale = 0.;
        let mut energy = 0.;
        let mut expected = 0.;
        for (i, b) in bodies.iter().enumerate() {
            assert_eq!(b.id, i as u64 + 1);
            let v = b.linear;
            check(
                "v",
                i,
                (v - r.speed[i] * X).length(),
                0.,
                if bodies.len() == 2 { 1e-8 } else { 1e-6 },
            );
            check("x", i, (b.center() - r.x[i] * X).length(), 0., 1e-5);
            check("omega", i, b.angular.length(), 0., 1e-6);
            check(
                "turn",
                i,
                b.pose.rotation.angle_between(DQuat::IDENTITY),
                0.,
                1e-6,
            );
            momentum += t.kg[i] * (v - t.speed[i] * X);
            scale += t.kg[i] * t.speed[i].abs();
            energy += 0.5 * t.kg[i] * (v.length_squared() + b.angular.length_squared() / 6.);
            expected += 0.5 * t.kg[i] * r.speed[i].powi(2);
        }
        check("p", 0, momentum.length(), 0., 1e-9 + 1e-10 * scale);
        check("E", 0, energy, expected, 1e-6);
        for i in 0..impulse.len() {
            check("J", i, impulse[i], r.impulse[i], 1e-6);
            if initial[i] > 0. {
                let limit = t.neutral_bound(r, i);
                let dv = initial[i] / t.kg[i].min(t.kg[i + 1]);
                check("J0", i, initial[i], 0., limit);
                self.neutral += 1;
                self.max_bound = self.max_bound.max(limit);
                self.max_dv = self.max_dv.max(dv);
                if std::env::var_os("ISLEWARD_IMPACT_TRACE").is_some() {
                    eprintln!(
                        "case={id} face={} J0={:.15e} bound={limit:.15e} dv={dv:.15e} first={:?} want={:?}",
                        i + 1,
                        initial[i],
                        first[i],
                        r.first[i]
                    );
                }
            }
            match (first[i], r.first[i]) {
                (Some(a), Some(b)) => {
                    let early = if a < b {
                        b - r.earliest[i].unwrap()
                    } else {
                        0.
                    };
                    check("time", i, a, b, early + CLOCK_S);
                }
                (None, None) => (),
                (a, b) => check("event", i, a.unwrap_or(-1.), b.unwrap_or(-1.), 0.),
            }
        }
        if let Some(base) = base {
            for (i, (b, control)) in bodies.iter().zip(&base.bodies).enumerate() {
                check(
                    "paired-v",
                    i,
                    (b.linear - control.linear).length(),
                    0.,
                    1e-6,
                );
                check(
                    "paired-x",
                    i,
                    (b.center() - control.center()).length(),
                    0.,
                    1e-5,
                );
                check(
                    "paired-omega",
                    i,
                    (b.angular - control.angular).length(),
                    0.,
                    1e-6,
                );
                check(
                    "paired-turn",
                    i,
                    b.pose.rotation.angle_between(control.pose.rotation),
                    0.,
                    1e-6,
                );
                assert_eq!(b.sleeping, control.sleeping, "case={id} id={}", b.id);
            }
            for i in 0..base.impulse.len() {
                check("paired-J", i, impulse[i], base.impulse[i], 1e-6);
                if let (Some(a), Some(b), Some(expected), Some(lower)) =
                    (first[i], base.first[i], r.first[i], r.earliest[i])
                {
                    check("paired-time", i, a, b, expected - lower + CLOCK_S);
                }
            }
        }
        self.failures += usize::from(failed);
        observed
    }

    fn run(&mut self, t: &Train) {
        let r = t.reference();
        let mut base = None;
        for drift in [DVec3::ZERO, 30. * X, DVec3::new(-30., 3., -7.)] {
            for order in 0..3 {
                let observed = self.check(t, &r, drift, order, base.as_ref());
                base.get_or_insert(observed);
            }
        }
    }

    fn finish(self, name: &str) {
        eprintln!(
            "{name}: {}/{} failed, neutral={} max_bound={:.3e} max_dv={:.3e}, max(error, case, id)={:?}",
            self.failures, self.cases, self.neutral, self.max_bound, self.max_dv, self.worst
        );
        if let Some(reason) = self.first_failure {
            panic!("{name} {reason}");
        }
    }
}

#[test]
fn hand_checked_active_sets() {
    let mut stats = Stats::default();
    for t in [
        Train::new(&[100.; 2], &[3., 0.], &[16]),
        Train::new(&[100.; 4], &[6., 0., 0., 5.], &[6, 3, 0]),
        Train::new(&[100., 300., 200.], &[4., 0., -2.], &[8, 4]),
        Train::new(&[100.; 5], &[0., -2., 5., 1., 6.], &[0; 4]),
        Train::new(&[100.; 4], &[8., -1., 2., -4.], &[8, 0, 12]),
        Train::new(&[100.; 6], &[-3., -2., 0., 1., 4., 5.], &[0; 5]),
        Train::new(&[100.; 4], &[6., 0., 0., -2.], &[6, 9, 16]),
        Train::new(&[100.; 4], &[6., 2., 8., 0.], &[0; 3]),
        Train::new(&[100.; 4], &[8., 0., 1., 0.], &[8, 0, 6]),
    ] {
        stats.run(&t);
    }
    stats.finish("active");
}

#[test]
fn releasing_middle_box() {
    let mut stats = Stats::default();
    let mut v = [0.; 37];
    v[17] = -2.;
    let mut gaps = [0; 36];
    gaps[0] = 12;
    gaps[35] = 24;
    let t = Train::new(&[100.; 37], &v, &gaps);
    let r = t.reference();
    assert_eq!(r.speed[0], 0.);
    assert_eq!(r.speed[1..18], [-2. / 17.; 17]);
    assert_eq!(r.speed[18..], [0.; 19]);
    stats.check(&t, &r, DVec3::ZERO, 0, None);
    stats.finish("release");
}

fn four_fronts(n: usize) -> Train {
    let mut v = vec![0.; n];
    v[0] = 6.;
    v[n / 2 - 1] = -2.;
    v[n / 2] = 2.;
    v[n - 1] = -3.;
    let mut gaps = vec![0; n - 1];
    gaps[0] = 12;
    gaps[n - 2] = 24;
    Train::new(&vec![100.; n], &v, &gaps)
}

#[test]
fn separating_then_rejoining() {
    let mut stats = Stats::default();
    let t = four_fronts(39);
    let r = t.reference();
    assert_eq!(r.speed, [3. / 39.; 39]);
    assert_eq!(r.first[18], Some(6. / 1024.));
    assert!(r.first[0] < r.first[18] && r.first[18] < r.first[37]);
    stats.check(&t, &r, DVec3::ZERO, 0, None);
    stats.finish("rejoin");
}

#[test]
fn slow_four_fronts_37() {
    let t = four_fronts(37);
    let mut stats = Stats::default();
    stats.check(&t, &t.reference(), DVec3::ZERO, 0, None);
    stats.finish("four-fronts-37");
}

#[test]
fn slow_four_fronts_64() {
    let t = four_fronts(64);
    let mut stats = Stats::default();
    stats.check(&t, &t.reference(), DVec3::ZERO, 0, None);
    stats.finish("four-fronts-64");
}

#[test]
fn independent_remote_fronts() {
    let mut stats = Stats::default();
    for t in [
        four_fronts(9),
        four_fronts(16),
        four_fronts(32),
        Train::new(
            &[100., 800., 200., 10000., 100.],
            &[8., -3., 2., 0., -4.],
            &[1, 0, 8, 16],
        ),
    ] {
        for drift in [DVec3::ZERO, 30. * X, DVec3::new(-30., 3., -7.)] {
            for order in 0..3 {
                let base = stats.check(&t, &t.reference(), drift, order, None);
                for v in [[0.; 4], [6., 0., 0., -2.]] {
                    let mut mix = t.clone();
                    mix.kg.extend([100.; 4]);
                    mix.speed.extend(v);
                    mix.gap.extend([100., 6. / 1024., 9. / 1024., 16. / 1024.]);
                    let r = mix.reference();
                    assert_eq!(r.first[t.gap.len()], None);
                    assert_eq!(
                        r.first[t.kg.len()..],
                        if v[0] == 0. {
                            [None; 3]
                        } else {
                            [Some(1. / 1024.), Some(4. / 1024.), Some(6. / 1024.)]
                        }
                    );
                    stats.check(&mix, &r, drift, order, Some(&base));
                }
            }
        }
    }
    stats.finish("remote");
}

#[test]
fn opposed_fronts_in_long_trains() {
    let mut stats = Stats::default();
    for n in [16, 32, 64, 65, 66, 80, 128] {
        for ratio in [1., 8., 100.] {
            eprintln!("opposed n={n} ratio={ratio} case={}", stats.cases);
            let kg: Vec<_> = (0..n)
                .map(|i| if i % 2 == 0 { 100. } else { 100. * ratio })
                .collect();
            let mut v = vec![0.; n];
            v[0] = 6.;
            v[n - 1] = -3.;
            let mut gaps = vec![0; n - 1];
            gaps[0] = 12;
            gaps[n - 2] = 6;
            stats.run(&Train::new(&kg, &v, &gaps));
            gaps[n - 2] = 24;
            v[n / 2 - 1] = -2.;
            v[n / 2] = 2.;
            stats.run(&Train::new(&kg, &v, &gaps));
        }
    }
    stats.finish("opposed");
}

#[test]
fn tilted_train_does_not_concentrate_moment_at_the_middle() {
    let q = DQuat::from_scaled_axis(DVec3::new(0.37, -0.91, 0.54));
    let axis = q * X;
    for n in [65, 66, 128, 256] {
        let mut speed = vec![0.; n];
        speed[0] = 3.;
        let train = Train::new(&vec![100.; n], &speed, &vec![0; n - 1]);
        for drift in [DVec3::new(13., -7., 30.), DVec3::ZERO] {
            for reverse in [false, true] {
                let mut bodies = train.bodies(DVec3::ZERO);
                for b in &mut bodies {
                    b.pose.rotation = q;
                    b.pose.translation = axis * b.pose.translation.x;
                    b.linear = drift + axis * b.linear.x;
                }
                if reverse {
                    bodies.reverse();
                }
                let log = BroadPhase::default()
                    .step_with_audit(&mut bodies, DT)
                    .unwrap();
                let mut loads = vec![0.; n - 1];
                for c in log.substeps.iter().flat_map(|s| &s.rows).map(|r| r.net) {
                    assert_eq!(c.first.abs_diff(c.second), 1);
                    loads[c.first.min(c.second) as usize - 1] += c.normal_impulse;
                }
                for b in &bodies {
                    let v = axis * (3. / n as f64);
                    assert!(
                        b.linear.distance(drift + v) <= 1e-6,
                        "n={n}, id={} v={:?}",
                        b.id,
                        b.linear
                    );
                    assert!(b.angular.length() <= 1e-8);
                    assert!(
                        b.center()
                            .distance(axis * (b.id - 1) as f64 + DT * (drift + v))
                            <= 1e-5
                    );
                }
                for (i, j) in loads.into_iter().enumerate() {
                    assert!((j - 300. * (n - 1 - i) as f64 / n as f64).abs() <= 1e-6);
                }
            }
        }
    }
}

#[test]
fn eccentric_contact_keeps_its_real_moment() {
    let q = DQuat::from_scaled_axis(DVec3::new(0.37, -0.91, 0.54));
    let train = Train::new(&[100., 100.], &[3., 0.], &[8]);
    for reverse in [false, true] {
        let mut bodies = train.bodies(DVec3::ZERO);
        bodies[0].pose.translation.y += 0.9375;
        for b in &mut bodies {
            b.pose.rotation = q;
            b.pose.translation = q * b.pose.translation;
            b.linear = q * b.linear;
        }
        if reverse {
            bodies.reverse();
        }
        let momentum = |b: &Body| 100. * (b.center().cross(b.linear) + b.angular / 6.);
        let before: DVec3 = bodies.iter().map(momentum).sum();
        BroadPhase::default().step(&mut bodies, DT).unwrap();
        let after: DVec3 = bodies.iter().map(momentum).sum();
        assert!(bodies.iter().all(|b| b.angular.dot(q * DVec3::Z) < -0.1));
        assert!(before.distance(after) <= 1e-8);
    }
}

fn random_sweep(seed: u64, count: usize, name: &str) {
    let mut state = seed;
    let mut draw = |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 32) * n) >> 32) as usize
    };
    let mut stats = Stats::default();
    for _ in 0..count {
        let n = 3 + draw(11);
        let kg: Vec<_> = (0..n)
            .map(|_| [100., 200., 800., 10000.][draw(4)])
            .collect();
        let speed: Vec<_> = (0..n).map(|_| draw(17) as f64 - 8.).collect();
        let gap: Vec<_> = (1..n)
            .map(|_| [0, 0, 0, 1, 2, 4, 8, 16, 24, 48][draw(10)])
            .collect();
        stats.run(&Train::new(&kg, &speed, &gap));
    }
    stats.finish(name);
}

#[test]
fn nearby_loads_keep_the_first_impact_consistent_across_drift_and_order() {
    let mut stats = Stats::default();
    stats.run(&Train::new(
        &[
            200., 200., 200., 200., 100., 100., 10000., 800., 800., 200., 200.,
        ],
        &[-3., -5., 0., -6., 0., -2., -1., 2., -8., 0., -4.],
        &[48, 8, 24, 0, 24, 0, 1, 16, 0, 48],
    ));
    stats.finish("nearby_loads");
}

#[test]
fn heterogeneous_gaps() {
    random_sweep(0x0ac7_1fe5, 1024, "heterogeneous");
}

#[test]
fn held_out_gaps() {
    random_sweep(0xde93_5a71, 512, "held-out");
}
