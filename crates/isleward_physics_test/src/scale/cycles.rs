use super::{G, SEED, Z, cargo, floor, kg};
use crate::{
    Case, Checks, Tier,
    generated::Sequence,
    metamorphic::check_warm,
    traverse,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World},
};
use glam::DVec3;
use isleward_physics::{Collider, DT};

const PERIOD: usize = 120;
const REISSUE: usize = 40;
const UNLOAD: usize = 61;
const LOWER: usize = 81;
const CATCH: usize = 6;
const TRAY: f64 = 100.;
const U: DVec3 = DVec3::new(30., 0., 0.);

pub(super) fn register(out: &mut Vec<Case>) {
    for (tier, ticks) in [(Tier::Full, 1200), (Tier::Soak, 36000)] {
        out.push(Case::new(
            "PVS-SOAK-002",
            format!("ticks={ticks},seed={SEED}"),
            tier,
            move |c| run(c, ticks),
        ));
    }
}

// 取连续落高，半隐式积分恰在第 n 刻最后一个子步的中点触地。
fn height(n: usize) -> f64 {
    0.5 * G * (n as f64 * DT).powi(2)
}

#[derive(Clone, Copy, Default)]
struct Fall {
    gap: f64,
    down: f64,
    impact: f64,
}

impl Fall {
    fn at(t: usize, n: usize) -> Self {
        let speed = t as f64 * G * DT;
        match t.cmp(&n) {
            std::cmp::Ordering::Less => Self {
                gap: height(n) - 0.5 * (t as f64 * DT + SUBSTEP_DT) * speed,
                down: speed,
                impact: 0.,
            },
            std::cmp::Ordering::Equal => Self {
                impact: speed,
                ..Self::default()
            },
            std::cmp::Ordering::Greater => Self::default(),
        }
    }

    fn resting(self) -> bool {
        self.down == 0. && self.impact == 0.
    }
}

fn reactions(c: &mut Checks, f: &Frame, initial: [f64; 2], hit: [f64; 2], speed: f64, warm: bool) {
    c.require("hud-complete", 1, !f.hud_truncated);
    check_warm(c, f, |k| if k == 0 { warm } else { initial[0] > 0. });
    for s in &f.solves {
        c.scalar(
            "normal-residual[m/s]",
            s.time,
            s.max_normal_error_mps,
            0.,
            1e-8,
        );
    }

    let level = |a: u64, b: u64| match (a.min(b), a.max(b)) {
        (1, 2) => 0,
        (2, id) if f.after.get(2).is_some_and(|b| b.id == id) => 1,
        pair => panic!("unexpected support {pair:?}"),
    };
    let mut steady = [[DVec3::ZERO; 2]; SUBSTEPS];
    let mut collision = [DVec3::ZERO; 2];
    for r in &f.contacts {
        let k = level(r.first, r.second);
        let j = r.normal * r.normal_impulse + r.friction_impulse;
        let up = if r.first < r.second { j } else { -j };
        c.scalar("penetration[m]", k, r.penetration.max(0.), 0., 1e-8);
        if let Some(substep) = (0..SUBSTEPS).find(|&i| r.time == i as f64 * SUBSTEP_DT) {
            c.require("initial-load-source", k, initial[k] > 0.);
            steady[substep][k] += up;
        } else {
            c.require("impact-source", k, hit[k] > 0.);
            if speed > 0. {
                c.scalar(
                    "impact-time[s]",
                    k,
                    r.time,
                    DT - 0.5 * SUBSTEP_DT,
                    1e-8 / speed + 1e-13,
                );
            }
            collision[k] += up;
        }
    }
    let mut present = [false; 2];
    for r in &f.final_contacts {
        present[level(r.first, r.second)] = true;
    }
    for k in 0..2 {
        for (i, row) in steady.iter().enumerate() {
            c.vector(
                "substep-J[Ns]",
                format_args!("{i}/{k}"),
                row[k],
                initial[k] / SUBSTEPS as f64 * Z,
                1e-6,
            );
        }
        c.vector(
            "steady-J[Ns]",
            k,
            steady.iter().map(|row| row[k]).sum(),
            initial[k] * Z,
            1e-6,
        );
        c.vector("impact-J[Ns]", k, collision[k], hit[k] * Z, 1e-6);
        c.require("support-set", k, present[k] == (initial[k] + hit[k] > 0.));
    }
}

fn run(c: &mut Checks, ticks: usize) {
    let mut world = World::default();
    let mut bodies = vec![floor(4., U), cargo(2, TRAY, 0.5 * Z, U)];
    let mut rng = Sequence(SEED);
    let mut previous = [0.; 2];
    let mut range = [(f64::INFINITY, f64::NEG_INFINITY); 2];
    let mut elevation = 0.;
    for cycle in 0..ticks / PERIOD {
        let land = 6 * (1 + rng.draw(4));
        let mass = kg(&mut rng);
        let start = bodies[1].center() + (1. + height(land)) * Z;
        bodies.push(cargo(3 + cycle as u64, mass, start, U));
        for t in 1..=PERIOD {
            if t == UNLOAD {
                bodies.pop().unwrap();
            }
            if t == REISSUE || t == LOWER {
                let dz = if t == LOWER { height(CATCH) } else { 0. };
                elevation -= dz;
                let old = &bodies[0].colliders[0];
                bodies[0].colliders = [Collider::cuboid(old.min - dz * Z, old.max - dz * Z)].into();
            }
            let tray = if t < LOWER {
                Fall::default()
            } else {
                Fall::at(t + 1 - LOWER, CATCH)
            };
            let load = Fall::at(t, land);
            let top = if t < UNLOAD && load.resting() {
                mass * G * DT
            } else {
                0.
            };
            let base = if tray.resting() { TRAY * G * DT } else { 0. };
            let initial = [base + top, top];
            let hit = [TRAY * tray.impact + mass * load.impact, mass * load.impact];
            // 撞击晚于最后一次子步起始，新增载荷下一刻才参与稳态初猜。
            let warm = t != REISSUE && base > 0. && initial == previous;
            previous = initial;
            let f = traverse::step(c, &mut world, &mut bodies);
            let speed = tray.impact + load.impact;
            reactions(c, &f, initial, hit, speed, warm);
            let deck = bodies[0].center() + 0.25 * Z;
            c.vector("route[m]", 1, deck, c.tick as f64 * DT * U, 1e-5);
            for (k, b) in bodies[1..].iter().enumerate() {
                let fall = [tray, load][k];
                let p = b.center() - deck - (elevation + k as f64 + 0.5) * Z;
                c.vector("drift[m]", b.id, p, fall.gap * Z, 1e-5);
                c.vector("v[m/s]", b.id, b.linear, U - fall.down * Z, 1e-8);
                c.vector("omega[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-8);
                c.vector(
                    "turn[rad]",
                    b.id,
                    b.pose.rotation.to_scaled_axis(),
                    DVec3::ZERO,
                    1e-6,
                );
                let w = b.pose.rotation.conjugate() * b.angular;
                let energy =
                    0.5 * (b.mass.kg * (b.linear - U).length_squared() + w.dot(b.mass.inertia * w));
                let expected = 0.5 * b.mass.kg * fall.down.powi(2);
                c.scalar(
                    "relative-K[J]",
                    b.id,
                    energy,
                    expected,
                    1e-9 + 1e-10 * expected,
                );
                if speed == 0. {
                    c.require("sleep-state", b.id, b.sleeping == fall.resting());
                }
                if fall.resting() {
                    let (min, max) = &mut range[k];
                    *min = min.min(p.z);
                    *max = max.max(p.z);
                    c.scalar("peak-to-peak[m]", b.id, *max - *min, 0., 1e-4);
                }
            }
        }
    }
    c.require("ticks", c.tick, c.tick == ticks);
}
