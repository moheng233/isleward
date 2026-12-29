use super::*;
use crate::statics::SLEEP_WARMUP;
use std::f64::consts::FRAC_1_SQRT_2 as S;

#[cfg(test)]
mod tests;

const N: DVec3 = DVec3::new(S, 0., S);
const DOWN: DVec3 = DVec3::new(S, 0., -S);
const MASS: f64 = 3.5 * CELL * CELL * CELL * 1000.;
const CROSS: usize = 3;
const ARRIVAL_STEP: usize = (CROSS - 1) * SUBSTEPS + SUBSTEPS / 2;
const ARRIVAL: f64 = DT * 0.5;
const BAND: f64 = 1e-8;
const OPEN_TICKS: usize = 4;
const STOP_TICK: usize = 9;

#[derive(Clone, Copy, PartialEq)]
enum Deck {
    Joined,
    Split,
    Reverse,
    Missing,
}

pub(super) fn register(out: &mut Vec<Case>) {
    for (kind, deck) in [
        ("joined", Deck::Joined),
        ("split", Deck::Split),
        ("reverse", Deck::Reverse),
        ("missing", Deck::Missing),
    ] {
        for moving in [false, true] {
            out.push(Case::new(
                "PVS-TOE-001",
                format!("deck={kind},moving={moving}"),
                if deck == Deck::Split && !moving {
                    Tier::Quick
                } else {
                    Tier::Full
                },
                move |c| run(c, deck, if moving { U } else { O }),
            ));
        }
    }
}

fn speed(slice: usize) -> f64 {
    0.5 + slice as f64 * G * SUBSTEP_DT * S * (1. - MU)
}

fn distance(slices: usize) -> f64 {
    (1..=slices).map(speed).sum::<f64>() * SUBSTEP_DT
}

fn start() -> DVec3 {
    -distance(ARRIVAL_STEP) * DOWN - 0.5 * CELL * Y
}

fn scene(deck: Deck, u: DVec3) -> Vec<Body> {
    let cube = Symbol::cube(1);
    let ramp = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
    let mut bank = Vec::new();
    let mut floor = Vec::new();
    for y in -1..1 {
        for x in -2..0 {
            for z in -1..-x {
                bank.push((IVec3::new(x, y, z), if z == -x - 1 { ramp } else { cube }));
            }
        }
        for x in 0..3 {
            floor.push((IVec3::new(x, y, -1), cube));
        }
    }
    let fixed = |id, cells| {
        let g = geometry(cells);
        Body {
            id,
            mass: g.mass(),
            colliders: g.colliders().into(),
            pose: Pose::IDENTITY,
            linear: u,
            angular: O,
            gravity: O,
            prescribed: true,
            sleeping: false,
        }
    };
    if deck == Deck::Joined {
        bank.append(&mut floor);
    }
    let mut bodies = vec![fixed(1, bank)];
    if matches!(deck, Deck::Split | Deck::Reverse) {
        bodies.push(fixed(2, floor));
    }
    // 后斜底和前平底各自有面积，避免把孤立尖角的某条法线当作唯一真值。
    let g = geometry([
        (
            IVec3::NEG_X,
            Symbol::from_geometry(Shape::RampDownXNeg as u8, 1),
        ),
        (IVec3::ZERO, cube),
        (IVec3::new(-1, 0, 1), cube),
        (IVec3::Z, cube),
    ]);
    bodies.push(Body {
        id: 3,
        mass: g.mass(),
        colliders: g.colliders().into(),
        pose: Pose {
            translation: start(),
            rotation: DQuat::IDENTITY,
        },
        linear: u + speed(0) * DOWN,
        angular: O,
        gravity: -G * Z,
        prescribed: false,
        sleeping: false,
    });
    if deck == Deck::Reverse {
        bodies.reverse();
    }
    bodies
}

fn clearance(c: &mut Checks, pose: Pose, origin: DVec3, floor: bool, t: f64) {
    let mut depth = 0_f64;
    for y in [0., 1.] {
        for (x, z) in [(-1., 1.), (0., 0.), (1., 0.), (1., 2.), (-1., 2.)] {
            let p = pose.point(DVec3::new(x, y, z) * CELL) - origin;
            depth = depth.max(-p.dot(N));
            if floor {
                depth = depth.max(-p.z);
            }
        }
    }
    c.scalar("toe-penetration[m]", t, depth, 0., 1e-10);
}

fn reactions(c: &mut Checks, frame: &Frame, deck: Deck, u: DVec3, expected: [DVec3; 2]) {
    let k = c.tick;
    let i = frame.before.iter().position(|b| b.id == 3).unwrap();
    let mut net = [O; 2];
    let mut moment = [O; 2];
    let mut first = [f64::INFINITY; 2];
    for view in boundaries(frame) {
        let s = view.step;
        let t = (k - 1) as f64 * DT + s.time;
        for states in [&s.fit_from, &s.before, &s.after, &s.path] {
            if let Some(m) = states.get(i) {
                clearance(c, m.pose, u * t, deck != Deck::Missing, s.time);
            }
        }
        for (phase, row) in view
            .iter()
            .flat_map(|phase| phase.committed().map(move |(_, row)| (phase, row)))
        {
            let r = row.net;
            let (base, sign) = if r.second == 3 {
                (r.first, 1.)
            } else {
                (r.second, -1.)
            };
            let n = sign * r.normal;
            let flat = n.z > n.dot(N);
            let j = usize::from(flat);
            let axis = if flat { Z } else { N };
            let p = r.point - u * t;
            let q = phase.before[i].pose.local(r.point);
            c.require(
                "toe-owner",
                t,
                (r.first == 3 || r.second == 3)
                    && base == if flat && deck != Deck::Joined { 2 } else { 1 },
            );
            c.vector("toe-normal", t, n, axis, 1e-10);
            c.scalar("toe-surface[m]", t, p.dot(axis), 0., BAND);
            c.scalar("toe-runner[m]", t, q.dot(axis), 0., BAND);
            let side = if flat { 1. } else { -1. };
            c.require(
                "toe-footprint",
                t,
                side * p.x >= -BAND
                    && (-BAND..=CELL + BAND).contains(&(side * q.x))
                    && (-BAND..=CELL + BAND).contains(&q.y),
            );
            c.require("toe-active", t, expected[j] != O && r.normal_impulse > 0.);
            if flat && k == CROSS && !first[j].is_finite() {
                let incoming = speed(ARRIVAL_STEP) * DOWN;
                c.scalar(
                    "toe-arrival-gap[m]",
                    t,
                    (s.time - ARRIVAL) * incoming.z,
                    0.,
                    BAND,
                );
                c.require("toe-impact", t, phase.kind == PhaseKind::Impact);
                c.vector(
                    "toe-incoming[m/s]",
                    t,
                    phase.before[i].linear - u,
                    incoming,
                    1e-8,
                );
                c.vector(
                    "toe-outgoing[m/s]",
                    t,
                    phase.solved[i].linear - u,
                    incoming.x * (1. - MU) * X,
                    1e-8,
                );
            }
            first[j] = first[j].min(s.time);
            let exchange = sign * (r.normal * r.normal_impulse + r.friction_impulse);
            net[j] += exchange;
            moment[j] += (r.point - phase.before[i].center).cross(exchange);
        }
    }
    for (j, name) in ["ramp", "floor"].into_iter().enumerate() {
        if expected[j] != O {
            let at = if j == 1 && k == CROSS { ARRIVAL } else { 0. };
            c.scalar("toe-first[s]", name, first[j], at, DT * 1e-6);
        }
        c.vector("toe-J[Ns]", name, net[j], expected[j], MASS * 1e-8);
        c.vector(
            "toe-L[Nms]",
            name,
            moment[j],
            O,
            MASS * 1e-8 * 2. * CELL + BAND * expected[j].length(),
        );
    }
}

fn run(c: &mut Checks, deck: Deck, u: DVec3) {
    let mut bodies = scene(deck, u);
    let mut world = World::default();
    let i = bodies.iter().position(|b| b.id == 3).unwrap();
    let center = CELL * DVec3::new(2. / 21., 0.5, 23. / 21.);
    c.vector("toe-centroid[m]", 3, bodies[i].mass.center, center, 1e-12);
    c.scalar("toe-mass[kg]", 3, bodies[i].mass.kg, MASS, 1e-12);
    let mut p = start();
    let mut v = speed(0) * DOWN;
    let missing = deck == Deck::Missing;
    let ramp_cop = center.x - center.dot(N) * (N - MU * DOWN).x;
    let floor_cop = center.x + MU * center.z;
    let open_end = p.x + S * distance(OPEN_TICKS * SUBSTEPS);
    c.require(
        "toe-ramp-support",
        ramp_cop,
        ramp_cop > -CELL && open_end + ramp_cop < 0.,
    );
    c.require(
        "toe-flat-support",
        floor_cop,
        center.x > 0. && floor_cop < CELL,
    );
    let ticks = match (missing, u == O) {
        (true, _) => OPEN_TICKS,
        (false, true) => STOP_TICK + SLEEP_WARMUP,
        (false, false) => STOP_TICK,
    };
    for k in 1..=ticks {
        let mut expected = [O; 2];
        for slice in (k - 1) * SUBSTEPS + 1..=k * SUBSTEPS {
            if slice <= ARRIVAL_STEP || missing {
                expected[0] += MASS * G * SUBSTEP_DT * S * (N - MU * DOWN);
                v = speed(slice) * DOWN;
            } else {
                let brake = v.x.min(MU * G * SUBSTEP_DT);
                expected[1] += MASS * (G * SUBSTEP_DT * Z - brake * X);
                v -= brake * X;
            }
            p += v * SUBSTEP_DT;
            if slice == ARRIVAL_STEP && !missing {
                expected[1] += MASS * -v.z * (Z - MU * X);
                v = v.x * (1. - MU) * X;
            }
        }
        let f = step(c, &mut world, &mut bodies);
        reactions(c, &f, deck, u, expected);
        let b = &bodies[i];
        let position = b.center() - u * (k as f64 * DT);
        c.vector("toe-center[m]", 3, position, p + center, 1e-8);
        c.vector("toe-v[m/s]", 3, b.linear - u, v, 1e-8);
        c.vector("toe-w[rad/s]", 3, b.angular, O, 1e-8);
        c.vector(
            "toe-angle[rad]",
            3,
            b.pose.rotation.to_scaled_axis(),
            O,
            1e-8,
        );
        if missing && k >= CROSS {
            c.require("toe-open-drop", 3, position.z < center.z && !b.sleeping);
        }
        if k == STOP_TICK {
            c.require("toe-braked", 3, v == O && b.sleeping == (u != O));
        }
    }
    if !missing {
        c.require("toe-sleep", 3, bodies[i].sleeping);
    }
}
