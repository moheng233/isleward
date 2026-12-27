mod cycles;
mod groups;

use crate::{
    Case, Checks, Tier, cube,
    generated::Sequence,
    once,
    statics::SLEEP_WARMUP,
    world::{World, cuboid},
};
use glam::DVec3;
use isleward_physics::{Body, DT, broad_phase::BroadPhase};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const G: f64 = 9.81;
const GAP: f64 = 1. / 64.;
const SEED: u64 = 20261224;

pub fn register(out: &mut Vec<Case>) {
    groups::register(out);
    cycles::register(out);
    for (nx, ny, nz) in [(5, 5, 4), (10, 10, 10), (25, 20, 20)] {
        let n = nx * ny * nz;
        for mode in ["broad", "sparse", "dense"] {
            out.push(Case::new(
                "PVS-SCALE-001",
                format!("mode={mode},n={n},seed={SEED}"),
                Tier::Stress,
                move |c| match mode {
                    "broad" => broad(c, n),
                    "sparse" => sparse(c, n),
                    "dense" => dense(c, nx, ny, nz),
                    _ => unreachable!(),
                },
            ));
        }
    }
    out.push(Case::new(
        "PVS-SOAK-001",
        format!("ticks=216000,seed={SEED}"),
        Tier::Soak,
        loading,
    ));
}

fn kg(rng: &mut Sequence) -> f64 {
    [25., 50., 100., 200.][rng.draw(4)]
}

fn pairs(n: usize) -> Vec<Body> {
    let mut rng = Sequence(SEED);
    let mut bodies = Vec::with_capacity(n);
    for i in 0..n / 2 {
        let p = DVec3::new(
            rng.draw(20) as f64,
            3. * (i % 100) as f64,
            3. * (i / 100) as f64,
        );
        let v = (rng.draw(61) as f64 - 30.) * Y;
        bodies.push(cube(2 * i as u64 + 1, kg(&mut rng), p, v + 3. * X));
        bodies.push(cube(2 * i as u64 + 2, kg(&mut rng), p + (1. + GAP) * X, v));
    }
    bodies
}

fn broad(c: &mut Checks, n: usize) {
    let bodies = pairs(n);
    let mut tree = BroadPhase::default();
    c.require("instant-no-pair", n, tree.pairs(&bodies, 0.).is_empty());
    let mut seen = vec![false; n / 2];
    for p in tree.pairs(&bodies, DT) {
        assert_eq!((p.a % 2, p.b, p.ca, p.cb), (0, p.a + 1, 0, 0));
        c.require("unique", p.a, !std::mem::replace(&mut seen[p.a / 2], true));
    }
    for (k, present) in seen.into_iter().enumerate() {
        c.require("swept-pair", k, present);
    }
}

fn sparse(c: &mut Checks, n: usize) {
    let f = once(c, pairs(n));
    let mut pulses = vec![0.; n / 2];
    let t = GAP / 3.;
    for row in &f.contacts {
        let a = row.first.min(row.second);
        let b = row.first.max(row.second);
        assert_eq!((a % 2, b), (1, a + 1));
        c.scalar("first-J[s]", a, row.time, t, 1e-8 / 3. + 1e-13);
        pulses[a as usize / 2] += row.normal_impulse;
    }
    let (pairs, tail) = f.before.as_chunks::<2>();
    assert!(tail.is_empty() && pairs.len() == n / 2);
    for (i, pair @ [a, b]) in pairs.iter().enumerate() {
        let speed = 3. * a.mass.kg / (a.mass.kg + b.mass.kg);
        let v = b.linear + speed * X;
        c.scalar("J[Ns]", a.id, pulses[i], b.mass.kg * speed, 1e-6);
        for old in pair {
            let body = &f.after[old.id as usize - 1];
            let p = old.center() + t * old.linear + (DT - t) * v;
            c.vector("position[m]", body.id, body.center(), p, 1e-5);
            c.vector("v[m/s]", body.id, body.linear, v, 1e-8);
            c.vector("omega[rad/s]", body.id, body.angular, DVec3::ZERO, 1e-8);
        }
    }
}

fn floor(extent: f64, v: DVec3) -> Body {
    let mut b = cuboid(1, DVec3::new(extent, extent, 0.25), 0., -0.25 * Z, v);
    b.prescribed = true;
    b
}

fn cargo(id: u64, mass: f64, p: DVec3, v: DVec3) -> Body {
    let mut b = cube(id, mass, p, v);
    b.gravity = -G * Z;
    b
}

fn dense(c: &mut Checks, nx: usize, ny: usize, nz: usize) {
    let mut rng = Sequence(SEED);
    let mut bodies = vec![floor(nx.max(ny) as f64, DVec3::ZERO)];
    let mut total = 0.;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = DVec3::new(
                    x as f64 - (nx - 1) as f64 * 0.5,
                    y as f64 - (ny - 1) as f64 * 0.5,
                    z as f64 + 0.5,
                );
                let m = kg(&mut rng);
                total += m;
                bodies.push(cargo(bodies.len() as u64 + 1, m, p, DVec3::ZERO));
            }
        }
    }
    let mut world = World::default();
    for _ in 0..SLEEP_WARMUP + 2 {
        let f = world.step(c, &mut bodies);
        let load: f64 = f
            .contacts
            .iter()
            .filter(|e| e.first == 1 || e.second == 1)
            .map(|e| e.normal_impulse)
            .sum();
        c.scalar("base-J[Ns]", 1, load, G * DT * total, 1e-6);
        for (old, b) in f.before.iter().zip(&bodies).skip(1) {
            c.vector("position[m]", b.id, b.center(), old.center(), 1e-5);
            c.vector("v[m/s]", b.id, b.linear, DVec3::ZERO, 1e-6);
            c.vector("omega[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-6);
            if c.tick > SLEEP_WARMUP {
                c.require("asleep", b.id, b.sleeping);
            }
        }
    }
    bodies.remove(0);
    let f = world.step(c, &mut bodies);
    c.require("no-stale-support", 1, f.contacts.is_empty());
    for b in &bodies {
        c.require("awake", b.id, !b.sleeping);
        c.vector("released-v[m/s]", b.id, b.linear, -G * DT * Z, 1e-8);
    }
}

fn loading(c: &mut Checks) {
    let v = 30. * X;
    let mut world = World::default();
    let mut bodies = vec![floor(4., v), cargo(2, 100., 0.5 * Z, v)];
    let mut rng = Sequence(SEED);
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for minute in 0..60 {
        if minute % 2 == 0 {
            let start = bodies[1].center() + Z;
            bodies.push(cargo(3 + minute, kg(&mut rng), start, v));
        } else {
            bodies.pop().unwrap();
        }
        let total: f64 = bodies.iter().map(|b| b.mass.kg).sum();
        for i in 0..3600 {
            let f = world.step(c, &mut bodies);
            let mut base = 0.;
            let mut top = 0.;
            for e in &f.contacts {
                let pair = (e.first.min(e.second), e.first.max(e.second));
                match pair {
                    (1, 2) => base += e.normal_impulse,
                    (2, id) if bodies.get(2).is_some_and(|b| b.id == id) => top += e.normal_impulse,
                    _ => c.require("support-switch", format_args!("{pair:?}"), false),
                }
            }
            c.scalar("base-J[Ns]", 1, base, total * G * DT, 1e-6);
            c.scalar("top-J[Ns]", 2, top, (total - 100.) * G * DT, 1e-6);
            let deck = bodies[0].center() + 0.25 * Z;
            c.vector("route[m]", 1, deck, (c.tick as f64 * DT) * v, 1e-5);
            for (k, b) in bodies[1..].iter().enumerate() {
                let relative = b.center() - deck;
                c.vector("drift[m]", b.id, relative, (k as f64 + 0.5) * Z, 1e-3);
                c.vector("relative-v[m/s]", b.id, b.linear, v, 1e-6);
                c.vector("omega[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-6);
                if k == 0 {
                    min = min.min(relative.z);
                    max = max.max(relative.z);
                    c.scalar("peak-to-peak[m]", 2, max - min, 0., 0.0001);
                }
                if i >= 1 {
                    c.require("sleep-deadline", b.id, b.sleeping);
                }
            }
        }
    }
    c.require("ticks", c.tick, c.tick == 216000);
}
