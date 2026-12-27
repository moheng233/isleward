use super::*;
use crate::statics::SLEEP_WARMUP;
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId};

const TOP: f64 = 6. * CELL;
const EDGE: f64 = 6. * CELL;
const KICK: usize = 31;
const DEADLINE: usize = 600;
const WINDOW: usize = 3600;

pub(super) fn register(out: &mut Vec<Case>) {
    out.push(Case::new(
        "PVS-ROLLOFF-002",
        "kick=true",
        Tier::Full,
        relative,
    ));
    for moving in [false, true] {
        for kick in [false, true] {
            out.push(Case::new(
                "PVS-ROLLOFF-001",
                format!("moving={moving},kick={kick}"),
                Tier::Full,
                move |c| run(c, if moving { U } else { O }, kick),
            ));
        }
    }
}

fn platform(u: DVec3) -> Body {
    let insert = |kind| {
        let orientation = Orientation {
            base: Face::PosZ,
            spin: Spin::Deg0,
        };
        let tile = Symbol::new(StateId::for_orientation(kind, orientation), MaterialId(1));
        assert!(isleward_physics::topology::connected(
            Symbol::cube(1),
            tile,
            IVec3::X
        ));
        tile
    };
    let ramp = insert(ShapeKind::Ramp);
    let corner = insert(ShapeKind::InnerCorner);
    let mut cells = Vec::new();
    for x in -6..6 {
        for y in -4..4 {
            for z in 0..6 {
                let tile = match (x, z) {
                    (2, 5) => ramp,
                    (5, 5) => corner,
                    _ => Symbol::cube(1),
                };
                cells.push((IVec3::new(x, y, z), tile));
            }
        }
    }
    let g = geometry(cells);
    Body {
        id: 2,
        pose: Pose::IDENTITY,
        mass: g.mass(),
        colliders: g.colliders().into(),
        gravity: -G * Z,
        linear: u,
        angular: O,
        prescribed: false,
        sleeping: false,
    }
}

fn gap_to_ground(drum: &Body, ground: f64) -> f64 {
    let n = (drum.pose.rotation.conjugate() * Z).abs();
    // 八边形是 7×7 截面四角各截去两格，不能用包围盒判定腾空。
    let radius = CELL * (3.5 * (n.x + n.z) - 2. * n.x.min(n.z) + 2. * n.y);
    drum.center().z - radius - ground
}

fn distance(a: &[DVec3], b: &[DVec3]) -> f64 {
    let directed = |s: &[DVec3], t: &[DVec3]| {
        s.iter()
            .map(|p| {
                t.iter()
                    .map(|q| p.distance(*q))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0., f64::max)
    };
    directed(a, b).max(directed(b, a))
}

struct Rest {
    center: DVec3,
    rotation: DQuat,
    supports: Vec<DVec3>,
}

fn bearing(c: &mut Checks, f: &Frame, pair: (u64, u64), loaded: bool, start: &mut Option<Rest>) {
    let (from, to) = pair;
    let deck = &f.before[0];
    let i = if to == 2 { 1 } else { 2 };
    let b = &f.before[i];
    let after = &f.after[i];
    assert_eq!(b.id, to);
    let extra = if loaded {
        f.before[2].mass.kg * G * DT * Z
    } else {
        O
    };
    let reaction = b.mass.kg * G * DT * Z + extra;
    let expected_moment = (f.before[2].center() - b.center()).cross(extra);
    let mut moment = O;
    let mut supports = Vec::new();
    for r in &f.contacts {
        if (r.first, r.second) != pair {
            continue;
        }
        let p = r.point - deck.linear * r.time;
        let j = r.normal * r.normal_impulse + r.friction_impulse;
        moment += (p - b.center()).cross(j);
        if r.normal_impulse > 1e-10 {
            supports.push(p - deck.center());
        }
    }
    c.vector(
        "bearing-J[Ns]",
        to,
        impulse(f, from, to),
        reaction,
        1e-10 + 1e-10 * reaction.length(),
    );
    c.vector("bearing-L[Nms]", to, moment, expected_moment, 1e-9);
    c.vector("bearing-v[m/s]", to, after.linear, deck.linear, 1e-8);
    c.vector("bearing-w[rad/s]", to, after.angular, O, 1e-8);
    c.require("asleep", to, after.sleeping);
    let shown: Vec<_> = f
        .final_contacts
        .iter()
        .filter(|r| (r.first, r.second) == pair && r.supporting)
        .map(|r| r.point - f.after[0].center())
        .collect();
    c.require(
        "visible-loads",
        to,
        !shown.is_empty() && !supports.is_empty() && !f.hud_truncated,
    );
    c.scalar(
        "support-handoff[m]",
        to,
        distance(&supports, &shown),
        0.,
        1e-8,
    );
    let base = start.get_or_insert_with(|| Rest {
        center: b.center() - deck.center(),
        rotation: b.pose.rotation,
        supports: supports.clone(),
    });
    c.scalar(
        "support-switch[m]",
        to,
        distance(&supports, &base.supports),
        0.,
        1e-5,
    );
    c.vector(
        "bearing-drift[m]",
        to,
        after.center() - f.after[0].center(),
        base.center,
        1e-8,
    );
    let delta = after.pose.rotation * base.rotation.conjugate();
    c.scalar(
        "bearing-angle[rad]",
        to,
        delta.to_scaled_axis().length(),
        0.,
        1e-8,
    );
}

#[derive(Default)]
struct Events {
    ramp: Option<f64>,
    corner: Option<f64>,
    flight: Option<usize>,
    landing: Option<usize>,
}

impl Events {
    fn observe(&mut self, c: &mut Checks, f: &Frame, tick: usize) {
        let drum = &f.after[2];
        for sub in &f.audit.substeps {
            let t = (tick - 1) as f64 * DT + sub.time;
            for row in &sub.rows {
                let r = row.net;
                if r.normal_impulse <= 1e-10 {
                    continue;
                }
                match (r.first, r.second) {
                    (2, 3) => {
                        let p = sub.before[1].pose.local(r.point);
                        let q = sub.before[2].pose.local(r.point) - drum.mass.center;
                        let on_edge = |x: f64, z: f64| {
                            (q.x - x * CELL).abs() <= 1e-5 && (q.z - z * CELL).abs() <= 1e-5
                        };
                        if (p.z - TOP).abs() > 1e-5 {
                            continue;
                        }
                        if (2. * CELL..3. * CELL).contains(&p.x) && on_edge(1.5, -3.5) {
                            self.ramp.get_or_insert(t);
                        }
                        if (5. * CELL..EDGE).contains(&p.x) && on_edge(3.5, -1.5) {
                            self.corner.get_or_insert(t);
                        }
                    }
                    (1, 3) if self.landing.is_none() => {
                        self.landing = Some(tick);
                        c.require(
                            "flight-before-impact",
                            t,
                            self.flight.is_some_and(|k| k < tick),
                        );
                        c.require("landing-spin", t, sub.before[2].angular.y > 1.);
                        c.scalar(
                            "landing-height[m]",
                            t,
                            r.point.z - sub.before[0].center.z,
                            0.25,
                            1e-8,
                        );
                        let impact: f64 = sub
                            .rows
                            .iter()
                            .map(|r| r.net)
                            .filter(|r| (r.first, r.second) == (1, 3))
                            .map(|r| r.normal_impulse)
                            .sum();
                        c.require(
                            "landing-J[Ns]",
                            format_args!("{t}:{impact}"),
                            impact > 4. * drum.mass.kg * G * DT,
                        );
                    }
                    _ => (),
                }
            }
        }
        let clearance = gap_to_ground(drum, f.after[0].center().z + 0.25);
        if self.landing.is_none()
            && self.flight.is_none()
            && f.audit
                .substeps
                .iter()
                .flat_map(|s| &s.rows)
                .all(|r| r.net.first != 3 && r.net.second != 3)
            && (1e-8..TOP).contains(&clearance)
            && f.after[1].pose.local(drum.center()).x > EDGE
            && drum.linear.z < f.after[0].linear.z
        {
            self.flight = Some(tick);
            c.require(
                "successive-edges",
                tick,
                self.ramp.zip(self.corner).is_some_and(|(x, y)| x < y),
            );
        }
    }
}

fn scene(c: &mut Checks, u: DVec3) -> (World, [Body; 3]) {
    let mut deck = cuboid(1, DVec3::new(32., 32., 0.25), 0., -0.25 * Z, u);
    deck.prescribed = true;
    // 首条棱距原点 2.625 格；换棱后前进 2√2 格，分别压过斜坡、内角镶板。
    let mut wheel = drum(3, (1.125 * X + 0.125 * Y + 9.5 * Z) * CELL);
    wheel.linear = u;
    let mut bodies = [deck, platform(u), wheel];
    let mut world = World::default();
    if u == O {
        for _ in 0..SLEEP_WARMUP {
            step(c, &mut world, &mut bodies);
        }
        for b in &bodies[1..] {
            c.require("initial-sleep", b.id, b.sleeping);
        }
    }
    (world, bodies)
}

fn launch(wheel: &mut Body) {
    wheel.linear += 2.5 * X;
    wheel.angular += 5. * Y;
    wheel.sleeping = false;
}

fn last_balance(f: &Frame) -> &[bool] {
    &f.audit
        .substeps
        .iter()
        .rev()
        .find(|s| !s.balanced.is_empty())
        .expect("missing support audit")
        .balanced
}

fn relative(c: &mut Checks) {
    let (mut a, mut rest) = scene(c, O);
    let (mut b, mut moving) = scene(c, U);
    let mut quiet = [0; 3];
    for tick in 1..=DEADLINE {
        if tick == KICK {
            launch(&mut rest[2]);
            launch(&mut moving[2]);
        }
        let left = step(c, &mut a, &mut rest);
        let right = step(c, &mut b, &mut moving);
        let (fixed, carried) = (last_balance(&left), last_balance(&right));
        for (i, (x, y)) in rest.iter().zip(&moving).enumerate() {
            c.vector(
                "rolloff-p[m]",
                x.id,
                y.center() - tick as f64 * DT * U,
                x.center(),
                1e-5,
            );
            c.vector("rolloff-v[m/s]", x.id, y.linear - U, x.linear, 1e-6);
            c.vector(
                "rolloff-q[rad]",
                x.id,
                (y.pose.rotation * x.pose.rotation.conjugate()).to_scaled_axis(),
                O,
                1e-6,
            );
            c.vector("rolloff-w[rad/s]", x.id, y.angular, x.angular, 1e-6);
            c.require("rolloff-rest", x.id, fixed[i] == carried[i]);
            if x.prescribed || tick < KICK || tick == DEADLINE {
                c.require(
                    "rolloff-sleep",
                    x.id,
                    x.sleeping != x.prescribed && x.sleeping == y.sleeping,
                );
                continue;
            }
            if tick == KICK {
                c.require("rolloff-wake", x.id, !x.sleeping);
            }
            // 移动基座立即复用相对平衡，静止托板还须等高速滚筒离开预测接触岛。
            quiet[i] = if y.sleeping { quiet[i] + 1 } else { 0 };
            let linked = i == 1
                && left.before[2].angular.length() >= std::f64::consts::FRAC_PI_2
                && crate::statics::predicted_contact(&left.before[1..], 0.02);
            if linked {
                c.require("rolloff-active-island", x.id, !x.sleeping);
            }
            let pending = !x.sleeping
                && y.sleeping
                && (quiet[i] as f64 * DT < 0.5 || linked)
                && x.linear == O
                && x.angular == O
                && y.linear == U
                && y.angular == O;
            c.require("rolloff-sleep", x.id, x.sleeping == y.sleeping || pending);
        }
        for (i, j) in [(1, 2), (1, 3), (2, 3)] {
            let scale = rest[j as usize - 1].mass.kg;
            c.vector(
                "rolloff-j[Ns]",
                format_args!("{i}:{j}"),
                impulse(&right, i, j),
                impulse(&left, i, j),
                scale * 1e-6,
            );
        }
    }
}

fn run(c: &mut Checks, u: DVec3, kick: bool) {
    let (mut world, mut bodies) = scene(c, u);
    let mut events = Events::default();
    let mut lower = None;
    let mut upper = None;
    for tick in 1..=DEADLINE + WINDOW {
        if kick && tick == KICK {
            launch(&mut bodies[2]);
            lower = None;
            upper = None;
        }
        let f = step(c, &mut world, &mut bodies);
        if !kick || tick < KICK {
            bearing(c, &f, (1, 2), true, &mut lower);
            bearing(c, &f, (2, 3), false, &mut upper);
            c.require(
                "no-bypass",
                3,
                f.contacts.iter().all(|r| (r.first, r.second) != (1, 3)),
            );
            continue;
        }
        if events.landing.is_none() {
            events.observe(c, &f, tick);
        }
        if events.landing.is_some() {
            c.require(
                "no-stale-load",
                2,
                f.contacts.iter().all(|r| (r.first, r.second) != (2, 3))
                    && f.final_contacts
                        .iter()
                        .all(|r| (r.first, r.second) != (2, 3)),
            );
            bearing(c, &f, (1, 2), false, &mut lower);
        }
        if tick >= DEADLINE {
            c.require("landed-by-deadline", 3, events.landing.is_some());
            bearing(c, &f, (1, 3), false, &mut upper);
            c.scalar(
                "drum-clearance[m]",
                3,
                gap_to_ground(&bodies[2], bodies[0].center().z + 0.25),
                0.,
                1e-8,
            );
        }
    }
    let warmup = if u == O { SLEEP_WARMUP } else { 0 };
    c.require("window-complete", 2, c.tick == warmup + DEADLINE + WINDOW);
}
