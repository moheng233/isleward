use crate::{
    Case, Checks, Tier,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cube, cuboid, landing_time, once},
};
use glam::{DMat3, DQuat, DVec3};
use isleward_physics::{Body, Collider, DT, Mass};
use std::{collections::BTreeMap, sync::Arc};

const X: DVec3 = DVec3::X;
const Z: DVec3 = DVec3::Z;
const ZERO: DVec3 = DVec3::ZERO;
const M: f64 = 1e-5;
const MPS: f64 = 1e-6;
const RAD: f64 = 1e-6;
const RAD_S: f64 = 1e-6;
const NS: f64 = 1e-6;
const NMS: f64 = 1e-6;
const TIME_S: f64 = 1e-8 / 3. + 1e-13;

type Pair = (u64, u64);

fn pair(a: u64, b: u64) -> Pair {
    (a.min(b), a.max(b))
}

fn turn(a: DQuat, b: DQuat) -> f64 {
    let delta = a * b.conjugate();
    2. * delta.xyz().length().atan2(delta.w.abs())
}

fn spin(b: &Body) -> DVec3 {
    let r = b.pose.rotation;
    r * (b.mass.inertia * (r.conjugate() * b.angular))
}

#[derive(Default)]
struct Hit {
    first: f64,
    impulse: DVec3,
    friction: DVec3,
    moment: DVec3,
}

struct State {
    bodies: BTreeMap<u64, Body>,
    hits: BTreeMap<Pair, Hit>,
}

fn observe(c: &mut Checks, frame: &Frame, expected: &[Pair], back: Map) -> State {
    for row in frame.audit.substeps.iter().flat_map(|s| &s.rows) {
        let key = pair(row.net.first, row.net.second);
        c.require(
            "allowed-contact",
            format_args!("{key:?}"),
            expected.contains(&key),
        );
    }
    let mut hits = BTreeMap::new();
    for row in &frame.contacts {
        let key = pair(row.first, row.second);
        c.require(
            "valid-event",
            format_args!("{key:?}"),
            row.normal_impulse > 0.
                && row.normal_impulse.is_finite()
                && row.friction_impulse.is_finite()
                && (0.0..=DT).contains(&row.time),
        );
        // 对较大 ID 计冲量，以其刻初质心为固定矩心；共移只在事件的实际时刻消去。
        let sign = if row.second == key.1 { 1. } else { -1. };
        let start = frame.before.iter().find(|b| b.id == key.1).unwrap();
        let r = back.point(row.point, row.time) - back.point(start.center(), 0.);
        let jt = sign * (back.q * row.friction_impulse);
        let j = sign * row.normal_impulse * (back.q * row.normal) + jt;
        let hit = hits.entry(key).or_insert_with(|| Hit {
            first: row.time,
            ..Hit::default()
        });
        hit.first = hit.first.min(row.time);
        hit.impulse += j;
        hit.friction += jt;
        hit.moment += r.cross(j);
    }
    for key in expected {
        c.require(
            "required-event",
            format_args!("{key:?}"),
            hits.contains_key(key),
        );
    }
    c.require("event-set", "pairs", hits.len() == expected.len());
    let bodies: BTreeMap<_, _> = frame
        .after
        .iter()
        .map(|b| (b.id, back.body(b, DT)))
        .collect();
    c.require("unique-ids", "bodies", bodies.len() == frame.before.len());
    State { bodies, hits }
}

fn compare(c: &mut Checks, a: &State, b: &State, local: impl Fn(u64) -> bool) {
    for (&id, expected) in &b.bodies {
        if !local(id) {
            continue;
        }
        let actual = &a.bodies[&id];
        c.vector("diff-v[m/s]", id, actual.linear, expected.linear, MPS);
        c.vector(
            "diff-omega[rad/s]",
            id,
            actual.angular,
            expected.angular,
            RAD_S,
        );
        c.vector("diff-spin[Nms]", id, spin(actual), spin(expected), NMS);
        c.vector(
            "diff-position[m]",
            id,
            actual.center(),
            expected.center(),
            M,
        );
        c.scalar(
            "diff-turn[rad]",
            id,
            turn(actual.pose.rotation, expected.pose.rotation),
            0.,
            RAD,
        );
        c.require("diff-sleep", id, actual.sleeping == expected.sleeping);
    }
    for (&key, expected) in &b.hits {
        if !local(key.0) || !local(key.1) {
            continue;
        }
        let Some(actual) = a.hits.get(&key) else {
            continue;
        };
        let at = format!("{key:?}");
        c.scalar("diff-first[s]", &at, actual.first, expected.first, TIME_S);
        c.vector("diff-J[Ns]", &at, actual.impulse, expected.impulse, NS);
        c.vector("diff-Jt[Ns]", &at, actual.friction, expected.friction, NS);
        c.vector("diff-moment[Nms]", &at, actual.moment, expected.moment, NMS);
    }
}

fn translation(c: &mut Checks, b: &Body, start: DVec3, v: DVec3) {
    c.vector("abs-v[m/s]", b.id, b.linear, v, MPS);
    c.vector("abs-position[m]", b.id, b.center(), start + v * DT, M);
    c.vector("abs-omega[rad/s]", b.id, b.angular, ZERO, RAD_S);
    c.scalar(
        "abs-turn[rad]",
        b.id,
        turn(b.pose.rotation, DQuat::IDENTITY),
        0.,
        RAD,
    );
}

fn axial(c: &mut Checks, s: &State, key: Pair, j: DVec3, time: f64) {
    reaction(c, s, key, j, ZERO, time);
}

fn reaction(c: &mut Checks, s: &State, key: Pair, j: DVec3, moment: DVec3, time: f64) {
    let Some(hit) = s.hits.get(&key) else { return };
    let at = format!("{key:?}");
    c.scalar("abs-first[s]", &at, hit.first, time, TIME_S);
    c.vector("abs-J[Ns]", &at, hit.impulse, j, NS);
    c.vector("abs-Jt[Ns]", &at, hit.friction, ZERO, NS);
    c.vector("abs-moment[Nms]", &at, hit.moment, moment, NMS);
}

fn remote(c: &mut Checks, n: u64, structure: bool) {
    let u = if structure { 3. } else { 80. };
    let far = DVec3::Y * 100.;
    let run = |c: &mut Checks, present: bool, impact: bool| {
        let mut bodies: Vec<_> = (0..n)
            .map(|k| cube(k + 1, 100., X * k as f64, ZERO))
            .collect();
        let mut expected: Vec<_> = (1..n).map(|k| (k, k + 1)).collect();
        let mut world = World::default();
        let mut target = cube(1002, 100., far + X * (1. + u * DT * 0.5), ZERO);
        target.prescribed = true;
        let blocker = target.colliders[0].clone();
        if structure {
            let offset = DVec3::Y * 3.;
            target.colliders =
                [Collider::cuboid(offset + blocker.min, offset + blocker.max)].into();
        }
        if present {
            bodies.extend([cube(1001, 100., far, ZERO), target]);
        }
        let idle = world.step(c, &mut bodies);
        c.require("preload-idle", n, idle.contacts.is_empty());
        bodies[0].linear = X * 3.;
        if present {
            bodies[n as usize].linear = X * u;
            if impact {
                expected.push((1001, 1002));
                if structure {
                    let target = bodies.last_mut().unwrap();
                    target.colliders = [target.colliders[0].clone(), blocker].into();
                }
            }
        }
        let f = world.step(c, &mut bodies);
        let s = observe(c, &f, &expected, Map::IDENTITY);
        if impact {
            axial(c, &s, (1001, 1002), X * (100. * u), 0.5 * DT);
            c.vector("remote-stop[m/s]", 1001, s.bodies[&1001].linear, ZERO, 1e-8);
            c.vector(
                "remote-stop[m]",
                1001,
                s.bodies[&1001].center(),
                far + 0.5 * DT * u * X,
                M,
            );
        } else if present {
            translation(c, &s.bodies[&1001], far, X * u);
        }
        s
    };
    let base = run(c, false, false);
    let changed = run(c, true, true);
    let check = |c: &mut Checks, s: &State| {
        let v = X * (3. / n as f64);
        for k in 1..=n {
            translation(c, &s.bodies[&k], X * (k - 1) as f64, v);
            if k < n {
                axial(c, s, (k, k + 1), (n - k) as f64 * 100. * v, 0.);
            }
        }
    };
    compare(c, &changed, &base, |id| id <= n);
    check(c, &changed);
    if structure {
        let clear = run(c, true, false);
        compare(c, &clear, &base, |id| id <= n);
        check(c, &clear);
    }
    check(c, &base);
}

const DECK_HITS: [Pair; 3] = [(1, 2), (1, 3), (1, 4)];
const SITES: [f64; 3] = [0., -16., 16.];
const DRIFT: DVec3 = DVec3::new(2., -1., 0.5);

fn deck(prescribed: bool, drift: DVec3, outer: f64) -> Vec<Body> {
    let mut ship = cuboid(1, DVec3::new(18., 2., 0.5), 1000., -0.5 * Z, drift);
    ship.prescribed = prescribed;
    let mut bodies = vec![ship];
    for (i, x) in SITES.into_iter().enumerate() {
        let u = if i == 0 { 3. } else { outer };
        bodies.push(cube(i as u64 + 2, 100., x * X + 0.5 * Z, drift - u * Z));
    }
    bodies
}

fn descent(prescribed: bool, outer: f64) -> f64 {
    if prescribed {
        0.
    } else {
        100. * (3. + 2. * outer) / (1000. + 3. * 100.)
    }
}

fn deck_solution(c: &mut Checks, s: &State, drift: DVec3, prescribed: bool, outer: f64) {
    let w = descent(prescribed, outer);
    c.require("all-loaded", outer, w < outer.min(3.));
    let v = drift - w * Z;
    translation(c, &s.bodies[&1], -0.5 * Z, v);
    for (i, x) in SITES.into_iter().enumerate() {
        let id = i as u64 + 2;
        let u = if i == 0 { 3. } else { outer };
        translation(c, &s.bodies[&id], x * X + 0.5 * Z, v);
        axial(c, s, (1, id), 100. * (u - w) * Z, 0.);
    }
}

fn coupling(c: &mut Checks, drift: DVec3, prescribed: bool) {
    let [low, high] = [1.5, 4.5];
    let [a, b] = [low, high].map(|u| {
        let f = once(c, deck(prescribed, drift, u));
        observe(c, &f, &DECK_HITS, Map::IDENTITY)
    });
    let dv = (descent(prescribed, low) - descent(prescribed, high)) * Z;
    if prescribed {
        compare(c, &b, &a, |id| id <= 2);
    }
    c.vector(
        "response-v[m/s]",
        2,
        b.bodies[&2].linear - a.bodies[&2].linear,
        dv,
        MPS,
    );
    if let (Some(left), Some(right)) = (a.hits.get(&(1, 2)), b.hits.get(&(1, 2))) {
        c.vector(
            "response-J[Ns]",
            2,
            right.impulse - left.impulse,
            100. * dv,
            NS,
        );
    }
    deck_solution(c, &a, drift, prescribed, low);
    deck_solution(c, &b, drift, prescribed, high);
}

fn permutation(c: &mut Checks, kind: &str) {
    let mut initial = deck(false, ZERO, 1.5);
    // 每对刚体都接触两条有间隙的支承面，反转叶序也会交换同一对内的接触顺序。
    let half = DVec3::new(2., 0.125, 0.5);
    initial[0].colliders = SITES
        .into_iter()
        .flat_map(|x| [-0.25, 0.25].map(|y| DVec3::new(x, y, 0.)))
        .map(|center| Collider::cuboid(center - half, center + half))
        .collect();
    initial[0].mass = initial[0]
        .colliders
        .iter()
        .map(|p| Mass::cuboid(p.min, p.max, 1000. / 6.))
        .fold(Mass::default(), Mass::combined);
    let [base, changed] = [false, true].map(|reorder| {
        let mut world = World::default();
        let mut bodies = initial.clone();
        if kind == "bvh" {
            let mut preload = bodies.clone();
            for b in &mut preload {
                b.linear = ZERO;
            }
            if reorder {
                preload.reverse();
            }
            let idle = world.step(c, &mut preload);
            c.require("preload-idle", kind, idle.contacts.is_empty());
        } else if reorder && kind == "bodies" {
            bodies.reverse();
        } else if reorder {
            Arc::make_mut(&mut bodies[0].colliders).reverse();
        }
        let f = world.step(c, &mut bodies);
        for key in DECK_HITS {
            let mut sides = [false; 2];
            for row in &f.audit.substeps[0].rows {
                if pair(row.net.first, row.net.second) == key {
                    sides[0] |= row.net.point.y < 0.;
                    sides[1] |= row.net.point.y > 0.;
                }
            }
            c.require("both-rails", key.1, sides == [true; 2]);
        }
        observe(c, &f, &DECK_HITS, Map::IDENTITY)
    });
    compare(c, &changed, &base, |_| true);
    for s in [&base, &changed] {
        deck_solution(c, s, ZERO, false, 1.5);
    }
}

pub(crate) fn check_warm(c: &mut Checks, f: &Frame, expected: impl Fn(usize) -> bool) {
    for k in 0..SUBSTEPS {
        let t = k as f64 * SUBSTEP_DT;
        let warm = f.solves.iter().any(|s| s.time == t && s.warm_rows > 0);
        c.require("warm-at-substep", k, warm == expected(k));
    }
    for s in &f.solves {
        c.require(
            "no-late-warm",
            s.time,
            s.warm_rows == 0 || (0..SUBSTEPS).any(|k| s.time == k as f64 * SUBSTEP_DT),
        );
    }
}

fn cache(c: &mut Checks, kind: &str) {
    let half = DVec3::new(4., 2., 0.5);
    let mut base = cuboid(1, half, 1000., -0.5 * Z, DRIFT);
    base.prescribed = true;
    let old = base.colliders.clone();
    let g = -9.81 * Z;
    let mut load = cube(2, 100., 0.5 * Z, DRIFT);
    load.gravity = g;
    let mut bodies = vec![base, load];
    let mut world = World::default();
    for tick in 1..=4 {
        if tick == 3 {
            match kind {
                "incremental" => bodies.reverse(),
                "reissue" => bodies[0].colliders = old.to_vec().into(),
                "partition" | "hole" => {
                    let radius = if kind == "hole" { 1. } else { 0. };
                    let edge = X * (half.x + radius);
                    bodies[0].colliders = [
                        Collider::cuboid(-half, half - edge),
                        Collider::cuboid(-half + edge, half),
                    ]
                    .into();
                }
                "new-id" => bodies[1].id += 1 << 32,
                _ => unreachable!(),
            }
        }
        let removed = tick >= 3 && kind == "hole";
        let id = bodies.iter().find(|b| !b.prescribed).unwrap().id;
        let expected = if removed { vec![] } else { vec![(1, id)] };
        let original = if tick >= 3 && matches!(kind, "reissue" | "partition") {
            c.require(
                "new-version",
                kind,
                !Arc::ptr_eq(&old, &bodies[0].colliders),
            );
            let mut unchanged = bodies.clone();
            unchanged[0].colliders = old.clone();
            Some(once(c, unchanged))
        } else {
            None
        };
        let rebuilt = once(c, bodies.clone());
        let updated = world.step(c, &mut bodies);
        check_warm(c, &rebuilt, |k| !removed && k > 0);
        check_warm(c, &updated, |k| {
            !removed && (k > 0 || tick == 2 || tick == 4)
        });
        let a = observe(c, &updated, &expected, Map::IDENTITY);
        let b = observe(c, &rebuilt, &expected, Map::IDENTITY);
        compare(c, &a, &b, |_| true);
        if let Some(f) = original {
            let unchanged = observe(c, &f, &expected, Map::IDENTITY);
            compare(c, &a, &unchanged, |_| true);
        }
        let t = tick as f64 * DT;
        let fall = if removed { (tick - 2) as f64 * DT } else { 0. };
        let position = 0.5 * Z + DRIFT * t + 0.5 * fall * (fall + SUBSTEP_DT) * g;
        for s in [&a, &b] {
            let load = &s.bodies[&id];
            c.require("support-sleep", id, load.sleeping != removed);
            c.vector("abs-load-v[m/s]", id, load.linear, DRIFT + fall * g, 1e-8);
            c.vector("abs-load-position[m]", id, load.center(), position, M);
            c.vector("abs-load-omega[rad/s]", id, load.angular, ZERO, RAD_S);
            if !removed {
                // 矩心固定在刻初，四段等大支撑冲量的平均作用时刻为首末段起点的中点。
                let j = -100. * g * DT;
                let moment = 0.5 * (DT - SUBSTEP_DT) * DRIFT.cross(j);
                reaction(c, s, (1, id), j, moment, 0.);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Map {
    q: DMat3,
    local: DMat3,
    shift: DVec3,
    boost: DVec3,
}

impl Map {
    const IDENTITY: Self = Self {
        q: DMat3::IDENTITY,
        local: DMat3::IDENTITY,
        shift: ZERO,
        boost: ZERO,
    };

    fn inverse(self) -> Self {
        let q = self.q.transpose();
        Self {
            q,
            local: self.local.transpose(),
            shift: -(q * self.shift),
            boost: -(q * self.boost),
        }
    }

    fn point(self, p: DVec3, t: f64) -> DVec3 {
        self.q * p + self.shift + t * self.boost
    }

    fn axial(self, v: DVec3) -> DVec3 {
        self.q.determinant().signum() * (self.q * v)
    }

    fn body(self, original: &Body, t: f64) -> Body {
        let mut b = original.clone();
        if self == Self::IDENTITY {
            return b;
        }
        b.pose.translation = self.point(original.pose.translation, t);
        // 反射同时作用于世界和局部基，只有合成后的正旋转转成四元数。
        let r = self.q * DMat3::from_quat(original.pose.rotation) * self.local.transpose();
        b.pose.rotation = DQuat::from_mat3(&r).normalize();
        b.angular = self.axial(original.angular);
        b.gravity = self.q * original.gravity;
        b.linear = self.q * original.linear + self.boost;
        b.mass.center = self.local * original.mass.center;
        b.mass.inertia = self.local * original.mass.inertia * self.local.transpose();
        b.colliders = original
            .colliders
            .iter()
            .map(|p| {
                assert!(p.hull.is_none());
                let a = self.local * p.min;
                let b = self.local * p.max;
                Collider::cuboid(a.min(b), a.max(b))
            })
            .collect();
        b
    }
}

fn verify_map(c: &mut Checks, map: Map, b: &Body) {
    let eps = 1e-11;
    let id = b.id;
    for t in [0., DT] {
        let f = map.body(b, t);
        let back = map.inverse().body(&f, t);
        c.vector(
            "map-center[m]",
            id,
            f.center(),
            map.point(b.center(), t),
            eps,
        );
        c.vector("map-spin[Nms]", id, spin(&f), map.axial(spin(b)), eps);
        c.vector(
            "map-v[m/s]",
            id,
            f.linear,
            map.q * b.linear + map.boost,
            eps,
        );
        c.vector("map-g[m/s2]", id, f.gravity, map.q * b.gravity, eps);
        c.vector(
            "roundtrip-origin[m]",
            id,
            back.pose.translation,
            b.pose.translation,
            eps,
        );
        c.scalar(
            "roundtrip-turn[rad]",
            id,
            turn(back.pose.rotation, b.pose.rotation),
            0.,
            eps,
        );
        c.vector("roundtrip-v[m/s]", id, back.linear, b.linear, eps);
        c.vector("roundtrip-omega[rad/s]", id, back.angular, b.angular, eps);
        c.vector("roundtrip-g[m/s2]", id, back.gravity, b.gravity, eps);
        c.require(
            "roundtrip-local",
            id,
            back.mass == b.mass && back.colliders == b.colliders,
        );
        for axis in [X, DVec3::Y, Z] {
            c.vector(
                "map-inertia[kg*m2]",
                id,
                f.mass.inertia * (map.local * axis),
                map.local * (b.mass.inertia * axis),
                eps,
            );
        }
        for (p, mapped) in b.colliders.iter().zip(f.colliders.iter()) {
            for x in [p.min.x, p.max.x] {
                for y in [p.min.y, p.max.y] {
                    for z in [p.min.z, p.max.z] {
                        let local = DVec3::new(x, y, z);
                        let q = map.local * local;
                        c.require(
                            "mapped-corner",
                            id,
                            (q.cmpeq(mapped.min) | q.cmpeq(mapped.max)).all(),
                        );
                        let world = b.pose.point(local);
                        c.vector(
                            "map-corner[m]",
                            id,
                            f.pose.point(q),
                            map.point(world, t),
                            eps,
                        );
                        c.vector(
                            "map-point-v[m/s]",
                            id,
                            f.velocity_at(f.pose.point(q)),
                            map.q * b.velocity_at(world) + map.boost,
                            eps,
                        );
                    }
                }
            }
        }
    }
}

fn transformed(c: &mut Checks, map: Map) {
    let mut base = cuboid(1, DVec3::new(4., 3., 0.5), 1000., -0.5 * Z, DRIFT);
    base.prescribed = true;
    let g = -9.81 * Z;
    let gap = (3. - g.z * DT) * (0.5 * DT);
    let time = landing_time(gap, 3., -g.z);
    let start = DVec3::new(0.5, -0.25, gap);
    let mut load = cube(2, 100., start, DRIFT + 2.5 * X - 3. * Z);
    let lower = Collider::cuboid(DVec3::new(-0.75, -0.5, 0.), DVec3::new(0.75, 0.5, 0.75));
    let upper = Collider::cuboid(
        DVec3::new(0.125, 0.125, 0.75),
        DVec3::new(0.625, 0.375, 1.25),
    );
    load.mass =
        Mass::cuboid(lower.min, lower.max, 60.).combined(Mass::cuboid(upper.min, upper.max, 40.));
    load.colliders = [lower, upper].into();
    load.gravity = g;
    load.pose.rotation = DQuat::from_rotation_z(0.42);
    load.angular = 0.5 * Z;
    let initial = [base, load];
    for b in &initial {
        verify_map(c, map, b);
    }
    let [original, moved] = [Map::IDENTITY, map].map(|transform| {
        let bodies = initial.iter().map(|b| transform.body(b, 0.)).collect();
        let f = once(c, bodies);
        let s = observe(c, &f, &[(1, 2)], transform.inverse());
        translation(c, &s.bodies[&1], -0.5 * Z, DRIFT);
        if let Some(hit) = s.hits.get(&(1, 2)) {
            c.scalar("abs-first[s]", 2, hit.first, time, TIME_S);
            c.require(
                "sliding-impact",
                2,
                hit.impulse.z > 0. && hit.friction.x < 0.,
            );
            let v = initial[1].linear + g * DT + hit.impulse / initial[1].mass.kg;
            c.vector("abs-impulse-v[m/s]", 2, s.bodies[&2].linear, v, 1e-8);
        }
        s
    });
    compare(c, &moved, &original, |_| true);
}

pub(crate) fn register(out: &mut Vec<Case>) {
    const CASE: &str = "PVS-META-001";
    for n in [8, 66] {
        for (name, structure) in [("fast", false), ("structure", true)] {
            out.push(Case::new(
                CASE,
                format!("kind={name},n={n}"),
                Tier::Full,
                move |c| remote(c, n, structure),
            ));
        }
    }
    for (kind, drift, prescribed) in [
        ("static", ZERO, true),
        ("moving", DRIFT, true),
        ("free", DRIFT, false),
    ] {
        out.push(Case::new(
            CASE,
            format!("kind={kind}"),
            Tier::Full,
            move |c| coupling(c, drift, prescribed),
        ));
    }
    for kind in ["bodies", "leaves", "bvh"] {
        out.push(Case::new(
            CASE,
            format!("kind={kind}"),
            Tier::Full,
            move |c| permutation(c, kind),
        ));
    }
    for kind in ["incremental", "reissue", "partition", "hole", "new-id"] {
        out.push(Case::new(
            CASE,
            format!("kind={kind}"),
            Tier::Full,
            move |c| cache(c, kind),
        ));
    }
    let boost = DVec3::new(30., -7., 2.);
    let shift = DVec3::new(-6., 3., -4.);
    let rotation = DMat3::from_quat(DQuat::from_scaled_axis(DVec3::new(0.3, -0.4, 0.7)));
    let mirror = DMat3::from_diagonal(DVec3::new(-1., 1., 1.));
    for (kind, map) in [
        (
            "boost",
            Map {
                boost,
                ..Map::IDENTITY
            },
        ),
        (
            "rigid",
            Map {
                q: rotation,
                shift,
                ..Map::IDENTITY
            },
        ),
        (
            "mirror",
            Map {
                q: mirror,
                local: mirror,
                ..Map::IDENTITY
            },
        ),
        (
            "mixed",
            Map {
                q: rotation * mirror,
                local: mirror,
                shift,
                boost,
            },
        ),
    ] {
        out.push(Case::new(
            CASE,
            format!("kind={kind}"),
            Tier::Full,
            move |c| transformed(c, map),
        ));
    }
}
