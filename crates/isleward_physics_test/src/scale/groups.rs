use crate::{
    Case, Checks, Tier,
    generated::Sequence,
    world::{World, cuboid},
};
use glam::{DQuat, DVec3};
use isleward_physics::{Body, DT};

const SEED: u64 = 20261226;
const WAVES: [(f64, f64); 3] = [(1. / 256., 2.), (2. / 256., 4.), (3. / 256., 6.)];
const J_NS: f64 = 1e-6;

pub(super) fn register(out: &mut Vec<Case>) {
    for (n, tier) in [
        (100, Tier::Full),
        (1000, Tier::Stress),
        (10000, Tier::Stress),
    ] {
        out.push(Case::new(
            "PVS-SCALE-002",
            format!("n={n},seed={SEED}"),
            tier,
            move |c| run(c, n),
        ));
    }
}

struct Group {
    first: u64,
    center: DVec3,
    axis: DVec3,
    width: f64,
    drift: DVec3,
    time: f64,
    speed: f64,
    mass: [f64; 5],
}

impl Group {
    fn new(i: usize, rng: &mut Sequence) -> Self {
        let cell = DVec3::new((i % 20) as f64, (i / 20 % 10) as f64, (i / 200) as f64);
        let mut jitter = || rng.draw(9) as f64 * 0.25 - 1.;
        let center = 12. * cell + DVec3::new(jitter(), jitter(), jitter());
        let axis = [DVec3::X, DVec3::Y, DVec3::Z][rng.draw(3)] * [-1., 1.][rng.draw(2)];
        let drift = DVec3::new(
            rng.draw(61) as f64 - 30.,
            rng.draw(61) as f64 - 30.,
            7. + rng.draw(24) as f64,
        );
        let (time, speed) = WAVES[i % WAVES.len()];
        Self {
            first: 5 * i as u64 + 1,
            center,
            axis,
            width: 0.5 + 0.25 * rng.draw(5) as f64,
            drift,
            time,
            speed,
            mass: std::array::from_fn(|_| super::kg(rng)),
        }
    }

    fn bodies(&self) -> [Body; 5] {
        std::array::from_fn(|k| {
            let inward = [1., 0., 0., 0., -1.][k] * self.speed;
            let x = (k as f64 - 2.) * self.width - inward * self.time;
            cuboid(
                self.first + k as u64,
                DVec3::splat(self.width * 0.5),
                self.mass[k],
                self.center + x * self.axis,
                self.drift + inward * self.axis,
            )
        })
    }

    fn clock_error(&self) -> f64 {
        1e-8 / self.speed + 1e-13
    }

    fn check(&self, c: &mut Checks, bodies: &[Body], impact: &Impact) {
        c.scalar(
            "first-J[s]",
            self.first,
            impact.time.unwrap_or(f64::NAN),
            self.time,
            self.clock_error(),
        );
        let left = self.mass[0] * self.speed;
        let right = self.mass[4] * self.speed;
        let total = self.mass.iter().sum::<f64>();
        let u = (left - right) / total;
        let center = self.center + self.drift * DT + self.axis * u * (DT - self.time);
        let mut prefix = 0.;
        let mut momentum = DVec3::ZERO;
        let mut energy = 0.;
        for (k, b) in bodies.iter().enumerate() {
            assert_eq!(b.id, self.first + k as u64);
            let v = b.linear - self.drift;
            let p = center + self.axis * (k as f64 - 2.) * self.width;
            c.vector("position[m]", b.id, b.center(), p, 1e-5);
            c.vector("v[m/s]", b.id, v, self.axis * u, 1e-6);
            c.vector("omega[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-6);
            c.scalar(
                "turn[rad]",
                b.id,
                b.pose.rotation.angle_between(DQuat::IDENTITY),
                0.,
                1e-6,
            );
            c.require("moving", b.id, !b.sleeping);
            momentum += self.mass[k] * v;
            let w = b.pose.rotation.conjugate() * b.angular;
            energy += 0.5 * (self.mass[k] * v.length_squared() + w.dot(b.mass.inertia * w));
            prefix += self.mass[k];
            if let Some(&j) = impact.impulses.get(k) {
                // 每个截面左侧的初始相对动量只有左端入射量。
                let expected = left - prefix * u;
                assert!(expected > 0.);
                c.vector("J[Ns]", b.id, j, expected * self.axis, J_NS);
            }
        }
        c.vector(
            "p[kg.m/s]",
            self.first,
            momentum,
            (left - right) * self.axis,
            1e-9 + 1e-10 * (left + right),
        );
        c.scalar("E[J]", self.first, energy, 0.5 * total * u * u, 1e-6);
    }
}

#[derive(Clone, Default)]
struct Impact {
    time: Option<f64>,
    impulses: [DVec3; 4],
}

fn simulate(c: &mut Checks, groups: &[Group]) -> (Vec<Body>, Vec<Impact>) {
    let mut bodies: Vec<_> = groups.iter().flat_map(Group::bodies).collect();
    let f = World::default().step(c, &mut bodies);
    let first = groups[0].first;
    let mut impacts = vec![Impact::default(); groups.len()];
    let mut previous = 0.;
    for row in f.audit.substeps.iter().flat_map(|s| &s.rows) {
        let r = &row.net;
        let a = r.first.min(r.second);
        let b = r.first.max(r.second);
        let at = format_args!("{a}:{b}@{}", r.time);
        if a < first || b >= first + bodies.len() as u64 || b != a + 1 || a.is_multiple_of(5) {
            c.require("group-adjacency", at, false);
            continue;
        }
        if r.normal_impulse == 0. && r.friction_impulse == DVec3::ZERO {
            continue;
        }
        c.require("event-order", at, (previous..=DT).contains(&r.time));
        previous = r.time;
        c.require("positive-Jn", at, r.normal_impulse > 0.);
        let index = (a - first) as usize;
        let impact = &mut impacts[index / 5];
        let time = *impact.time.get_or_insert(r.time);
        c.scalar("simultaneous[s]", at, r.time, time, 0.);
        let sign = if r.first == a { 1. } else { -1. };
        c.vector(
            "contact-axis",
            at,
            sign * r.normal,
            groups[index / 5].axis,
            1e-8,
        );
        impact.impulses[index % 5] += sign * (r.normal * r.normal_impulse + r.friction_impulse);
    }
    let (packs, tail) = bodies.as_chunks::<5>();
    assert!(tail.is_empty() && packs.len() == groups.len());
    for ((g, hit), local) in groups.iter().zip(&impacts).zip(packs) {
        g.check(c, local, hit);
    }
    (bodies, impacts)
}

fn run(c: &mut Checks, n: usize) {
    let mut rng = Sequence(SEED);
    let groups: Vec<_> = (0..n / 5).map(|i| Group::new(i, &mut rng)).collect();
    let (all, hits) = simulate(c, &groups);
    assert_eq!(all.len(), n);
    let (packs, tail) = all.as_chunks::<5>();
    assert!(tail.is_empty());
    for ((g, hit), local) in groups.iter().zip(hits).zip(packs) {
        let (alone, isolated) = simulate(c, std::slice::from_ref(g));
        let reference = &isolated[0];
        c.scalar(
            "iso-time[s]",
            g.first,
            hit.time.unwrap_or(f64::NAN),
            reference.time.unwrap_or(f64::NAN),
            g.clock_error(),
        );
        for (k, j) in hit.impulses.iter().enumerate() {
            c.vector(
                "iso-J[Ns]",
                g.first + k as u64,
                *j,
                reference.impulses[k],
                J_NS,
            );
        }
        for (a, b) in local.iter().zip(alone) {
            assert_eq!(a.id, b.id);
            c.vector("iso-position[m]", a.id, a.center(), b.center(), 1e-5);
            c.vector("iso-v[m/s]", a.id, a.linear, b.linear, 1e-6);
            c.vector("iso-omega[rad/s]", a.id, a.angular, b.angular, 1e-6);
            c.scalar(
                "iso-turn[rad]",
                a.id,
                a.pose.rotation.angle_between(b.pose.rotation),
                0.,
                1e-6,
            );
            c.require("iso-sleep", a.id, a.sleeping == b.sleeping);
        }
    }
}
