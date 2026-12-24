use crate::{Case, Checks, Tier, cube, once, world::Frame};
use glam::DVec3;
use isleward_physics::{Body, DT};

const X: DVec3 = DVec3::X;
const TIME_S: f64 = 1e-8 / 3. + 1e-13;
const IMPULSE_NS: f64 = 1e-6;
const OMEGA_RAD_S: f64 = 1e-6;
const MOMENTUM: f64 = 1e-9 + 1e-10 * 300.;
const ENERGY_J: f64 = 1e-6;

#[derive(Clone, Copy)]
struct Chain {
    n: usize,
    gap: f64,
    ratio: f64,
    speed: f64,
    order: &'static str,
}

impl Chain {
    fn params(self) -> String {
        format!(
            "n={},gap={},r={},u={},order={}",
            self.n, self.gap, self.ratio, self.speed, self.order
        )
    }

    fn bodies(self) -> Vec<Body> {
        let mut bodies: Vec<_> = (0..self.n)
            .map(|i| {
                let kg = if i % 2 == 0 { 100. } else { 100. * self.ratio };
                let x = if i == 0 { -self.gap } else { i as f64 };
                let v = self.speed + if i == 0 { 3. } else { 0. };
                cube(i as u64 + 1, kg, X * x, X * v)
            })
            .collect();
        match self.order {
            "asc" => (),
            "desc" => bodies.reverse(),
            "even" => bodies.sort_by_key(|b| (b.id % 2, b.id)),
            _ => unreachable!(),
        }
        bodies
    }
}

struct Local {
    bodies: Vec<Body>,
    impulses: Vec<f64>,
    times: Vec<Option<f64>>,
}

fn observe(c: &mut Checks, frame: Frame, chain: Chain, remote: &str) -> Local {
    let n = chain.n;
    let mut bodies: Vec<_> = frame
        .after
        .into_iter()
        .filter(|b| b.id <= n as u64)
        .collect();
    bodies.sort_by_key(|b| b.id);
    assert_eq!(bodies.len(), n);
    let mut impulses = vec![0.; n - 1];
    let mut times = vec![None; n - 1];
    let mut far = None;
    for row in frame.contacts {
        let a = row.first.min(row.second);
        let b = row.first.max(row.second);
        assert!(
            row.normal_impulse.is_finite()
                && row.normal_impulse >= 0.
                && (0.0..=DT).contains(&row.time)
        );
        if (a, b) == (1001, 1002) {
            if row.normal_impulse > 0. {
                far.get_or_insert(row.time);
            }
            continue;
        }
        if b != a + 1 || b > n as u64 {
            c.require("adjacent-local-or-remote", format_args!("{a}:{b}"), false);
            continue;
        }
        let i = a as usize - 1;
        impulses[i] += row.normal_impulse;
        if row.normal_impulse > 0. {
            times[i].get_or_insert(row.time);
        }
    }
    match remote {
        "none" | "static" => c.require("no-remote-impulse", remote, far.is_none()),
        _ => {
            let fraction = remote.parse::<f64>().unwrap();
            let actual = far.unwrap_or(f64::NAN) / DT;
            c.scalar("remote-time/DT", remote, actual, fraction, 1e-6);
            c.require(
                "strict-remote-time",
                remote,
                (actual - fraction).abs() < 1e-6,
            );
        }
    }
    Local {
        bodies,
        impulses,
        times,
    }
}

fn absolute(c: &mut Checks, local: &Local, chain: Chain) {
    let n = chain.n;
    let mass = 100. * (n.div_ceil(2) as f64 + (n / 2) as f64 * chain.ratio);
    let u = 300. / mass;
    let mut momentum = DVec3::ZERO;
    let mut energy = 0.;
    let mut tail = mass;
    for (i, b) in local.bodies.iter().enumerate() {
        assert_eq!(b.id, i as u64 + 1);
        let v = b.linear - X * chain.speed;
        let w = b.pose.rotation.conjugate() * b.angular;
        let kg = b.mass.kg;
        c.vector("v[m/s]", b.id, v, u * X, if n <= 2 { 1e-8 } else { 1e-6 });
        c.vector("omega[rad/s]", b.id, w, DVec3::ZERO, OMEGA_RAD_S);
        momentum += kg * v;
        energy += 0.5 * (kg * v.length_squared() + w.dot(b.mass.inertia * w));
        tail -= kg;
        if i + 1 == n {
            continue;
        }
        c.scalar("J[Ns]", b.id, local.impulses[i], tail * u, IMPULSE_NS);
        c.scalar(
            "first-J[s]",
            b.id,
            local.times[i].unwrap_or(f64::NAN),
            chain.gap / 3.,
            TIME_S,
        );
    }
    c.vector("p[kg.m/s]", "system", momentum, 300. * X, MOMENTUM);
    c.scalar(
        "E[J]",
        "system",
        energy,
        300_f64.powi(2) / (2. * mass),
        ENERGY_J,
    );
}

fn isolation(c: &mut Checks, chain: Chain, remote: &'static str) {
    let base = once(c, chain.bodies());
    let reference = observe(c, base, chain, "none");
    if remote == "none" {
        return absolute(c, &reference, chain);
    }
    let mut bodies = chain.bodies();
    let far = DVec3::Y * 100.;
    let (speed, f) = if remote == "static" {
        (0., 0.5)
    } else {
        (3., remote.parse().unwrap())
    };
    bodies.push(cube(1001, 100., far, X * speed));
    bodies.push(cube(1002, 100., far + X * (1. + 3. * DT * f), DVec3::ZERO));
    let run = once(c, bodies);
    let actual = observe(c, run, chain, remote);
    for (a, b) in actual.bodies.iter().zip(&reference.bodies) {
        assert_eq!(a.id, b.id);
        c.vector("iso-v[m/s]", a.id, a.linear, b.linear, 1e-6);
        c.vector(
            "iso-position[m]",
            a.id,
            a.pose.translation,
            b.pose.translation,
            1e-5,
        );
        c.scalar(
            "iso-turn[rad]",
            a.id,
            a.pose.rotation.angle_between(b.pose.rotation),
            0.,
            1e-6,
        );
        c.vector("iso-omega[rad/s]", a.id, a.angular, b.angular, OMEGA_RAD_S);
        c.require("iso-sleep", a.id, a.sleeping == b.sleeping);
    }
    for k in 0..chain.n - 1 {
        c.scalar(
            "iso-J[Ns]",
            k + 1,
            actual.impulses[k],
            reference.impulses[k],
            IMPULSE_NS,
        );
        c.scalar(
            "iso-time[s]",
            k + 1,
            actual.times[k].unwrap_or(f64::NAN),
            reference.times[k].unwrap_or(f64::NAN),
            TIME_S,
        );
    }
    absolute(c, &actual, chain);
    absolute(c, &reference, chain);
}

fn standard(n: usize) -> Chain {
    Chain {
        n,
        gap: 0.,
        ratio: 1.,
        speed: 0.,
        order: "asc",
    }
}

pub(crate) fn register(out: &mut Vec<Case>) {
    out.push(Case::new("PVS-FREE-001", "n=1", Tier::Quick, |c| {
        let frame = once(c, standard(1).bodies());
        c.require("free", 1, frame.contacts.is_empty());
        c.vector(
            "position[m]",
            1,
            frame.after[0].center(),
            X * 3. * DT,
            1e-12,
        );
        c.vector("v[m/s]", 1, frame.after[0].linear, 3. * X, 1e-8);
    }));
    for n in [2, 65, 66] {
        for order in ["asc", "desc"] {
            let chain = Chain {
                order,
                ..standard(n)
            };
            out.push(Case::new(
                "PVS-CHAIN-001",
                chain.params(),
                Tier::Quick,
                move |c| {
                    let frame = once(c, chain.bodies());
                    let local = observe(c, frame, chain, "none");
                    absolute(c, &local, chain);
                },
            ));
        }
    }
    for n in [65, 66] {
        for remote in ["none", "static", "0.5"] {
            out.push(Case::new(
                "PVS-ISO-001",
                format!("n={n},remote={remote}"),
                Tier::Quick,
                move |c| isolation(c, standard(n), remote),
            ));
        }
    }
}

#[test]
fn momentum_alone_cannot_certify_a_pair() {
    let chain = standard(2);
    let mut c = Checks::default();
    let frame = once(&mut c, chain.bodies());
    let mut local = observe(&mut c, frame, chain, "none");
    absolute(&mut c, &local, chain);
    assert!(!c.failed());
    local.bodies[0].linear += 0.01 * X;
    local.bodies[1].linear -= 0.01 * X;
    assert!((local.bodies[0].linear + local.bodies[1].linear - 3. * X).length() < 1e-12);
    absolute(&mut c, &local, chain);
    assert!(c.failed());
}
