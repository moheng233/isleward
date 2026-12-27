use crate::{Case, Checks, Tier, world::cuboid};
use glam::{DQuat, DVec3};
use isleward_physics::{
    Body, Collider, DT, Mass, Pose,
    solver::{
        articulation::{Articulation, GroupStep, Joint, Ship, Stamp, advance_group},
        revolute::{Drive, Link, Motor, Mount, State},
    },
};

const DECK: u64 = 1;
const POST: u64 = 2;
const LENGTH: [f64; 10] = [0.875, 0.625, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
const ANGLE: [f64; 10] = [
    0.62, -0.26, 0.5, -0.38, -0.48, 0.24, -0.48, 0.24, -0.12, 0.24,
];
const G: f64 = 9.81;
const MU: f64 = 0.65;
const DROP: f64 = 0.125;
const TICKS: usize = 600;
const OFF: Drive = Drive {
    target_speed: std::f64::consts::FRAC_PI_2,
    available_j: 0.,
};

pub(super) fn register(out: &mut Vec<Case>) {
    for (n, tier) in [
        (2, Tier::Quick),
        (3, Tier::Quick),
        (4, Tier::Full),
        (10, Tier::Stress),
    ] {
        out.push(Case::new(
            "PVS-PENDULUM-001",
            format!("arms={n},ticks={TICKS}"),
            tier,
            move |c| drop_chain(c, n),
        ));
    }
}

fn pivot(i: usize) -> DVec3 {
    if i == 0 {
        DVec3::new(0., -0.1875, 1.)
    } else {
        DVec3::new(LENGTH[i - 1], -0.1875, 0.)
    }
}

fn scene(n: usize) -> [Ship; 2] {
    let stamp = |id| Stamp {
        id,
        generation: 0,
        tick: 0,
    };
    let mut deck = cuboid(
        DECK,
        DVec3::new(12., 12., 0.25),
        1.,
        -0.25 * DVec3::Z,
        DVec3::ZERO,
    );
    deck.prescribed = true;
    let mut post = cuboid(
        POST,
        DVec3::new(0.25, 0.0625, 1.25),
        160.,
        (1.25 + DROP) * DVec3::Z,
        DVec3::ZERO,
    );
    post.gravity = -G * DVec3::Z;
    let mut joints = Vec::new();
    let mut states = Vec::new();
    for i in 0..n {
        let id = POST + 1 + i as u64;
        let min = DVec3::new(-0.0625, -0.0625, -0.125);
        let max = DVec3::new(LENGTH[i] + 0.0625, 0.0625, 0.125);
        joints.push(Joint {
            mount: Mount {
                base_id: id - 1,
                axis: DVec3::Y,
                pivot: pivot(i),
                limits: None,
            },
            motor: Motor {
                max_torque: 360.,
                loss_w_per_nm2: 0.001,
            },
            link: Link {
                id,
                rest: Pose {
                    translation: pivot(i),
                    ..Pose::IDENTITY
                },
                mass: Mass::cuboid(min, max, 80. * (max.x - min.x)),
                colliders: [Collider::cuboid(min, max)].into(),
            },
        });
        states.push((
            id,
            State {
                angle: ANGLE[i],
                speed: 0.,
            },
        ));
    }
    let rig = Articulation::new(POST, joints).unwrap();
    [
        Ship::rigid(deck, stamp(DECK)).unwrap(),
        Ship::new(post, rig, stamp(POST), &states).unwrap(),
    ]
}

#[derive(Default)]
struct Totals {
    momentum: DVec3,
    angular_z: f64,
    energy: f64,
}

fn totals(ship: &Ship, dv: DVec3) -> Totals {
    let mut sum = Totals::default();
    for b in std::iter::once(ship.hull()).chain(ship.members()) {
        let v = b.linear + dv;
        let w = b.pose.rotation.conjugate() * b.angular;
        let spin = b.mass.inertia * w;
        let p = b.mass.kg * v;
        sum.momentum += p;
        sum.angular_z += (b.center().cross(p) + b.pose.rotation * spin).z;
        sum.energy += 0.5 * (p.dot(v) + w.dot(spin));
    }
    sum
}

fn check_chain(c: &mut Checks, ship: &Ship, step: &GroupStep, swung: &mut [bool]) {
    assert_eq!(step.axes.len(), swung.len());
    assert_eq!(ship.members().len(), swung.len());
    let mut base = ship.hull();
    for (i, (arm, axis)) in ship.members().iter().zip(&step.axes).enumerate() {
        let id = POST + i as u64 + 1;
        c.require("link-id", id, arm.id == id && axis.member.id == id);
        c.require(
            "unpowered",
            id,
            axis.consumed_j == 0.
                && axis.motor_impulse == 0.
                && axis.loss_j == 0.
                && axis.braking_j == 0.,
        );
        let p = base.pose.point(pivot(i));
        c.vector("pivot[m]", id, arm.pose.translation, p, 1e-11);
        c.vector(
            "pivot-speed[m/s]",
            id,
            arm.velocity_at(p),
            base.velocity_at(p),
            1e-10,
        );
        let rotation = base.pose.rotation * DQuat::from_rotation_y(axis.state.angle);
        let error = arm.pose.rotation * rotation.conjugate();
        c.scalar(
            "relative-angle[rad]",
            id,
            error.to_scaled_axis().length(),
            0.,
            1e-11,
        );
        c.vector(
            "relative-speed[rad/s]",
            id,
            arm.angular - base.angular,
            base.pose.rotation * DVec3::Y * axis.state.speed,
            1e-10,
        );
        if c.tick < 10 {
            c.scalar("free-angle[rad]", id, axis.state.angle, ANGLE[i], 1e-11);
        }
        swung[i] |= (axis.state.angle - ANGLE[i]).abs() > 0.01;
        base = arm;
    }
    for b in std::iter::once(ship.hull()).chain(ship.members()) {
        let up = b.pose.rotation.conjugate() * DVec3::Z;
        let shape = &b.colliders[0];
        let low = b.pose.translation.z + (up * shape.min).min(up * shape.max).element_sum();
        c.scalar("deck-penetration[m]", b.id, low.min(0.), 0., 1e-10);
        if c.tick < 10 {
            let speed = -G * DT * c.tick as f64;
            c.vector("free-speed[m/s]", b.id, b.linear, speed * DVec3::Z, 1e-10);
            c.vector("free-spin[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-10);
        }
    }
}

#[derive(Default)]
struct Landing {
    post: bool,
    arm: bool,
    shared: bool,
    tipped: bool,
    stuck: bool,
    slid: bool,
}

impl Landing {
    fn check_end_contact(&mut self, c: &mut Checks, body: &Body, point: DVec3, impulse: DVec3) {
        let v = body.velocity_at(point);
        let slip = v.truncate();
        let friction = impulse.truncate();
        let limit = MU * impulse.z;
        c.scalar("support-speed[m/s]", body.id, v.z, 0., 1e-10);
        if friction.length() + 1e-10 < limit {
            c.scalar("sticking[m/s]", body.id, slip.length(), 0., 1e-10);
            self.stuck = true;
        }
        // 不归一化微滑速度。冲量与点速各自的误差预算按另一项的量纲传播。
        let speed = slip.length();
        c.scalar(
            "friction-direction[J]",
            body.id,
            (speed * friction + limit * slip).length(),
            0.,
            speed * 1e-10 + 2. * limit * 1e-10,
        );
        self.slid |= speed > 1e-6 && limit > 1e-10;
    }

    fn check(&mut self, c: &mut Checks, step: &GroupStep, ships: &[Ship; 2]) -> (DVec3, f64) {
        let deck = ships[0].hull();
        let mut impulse = DVec3::ZERO;
        let mut torque = DVec3::ZERO;
        let mut first = None;
        for hit in &step.contacts {
            let id = if hit.first == DECK {
                hit.second
            } else {
                hit.first
            };
            c.require(
                "contact",
                id,
                (0.0..=DT).contains(&hit.time)
                    && (0.0..=1e-10).contains(&hit.penetration)
                    && hit.normal_impulse > 0.,
            );
            c.scalar(
                "friction-normal[N.s]",
                id,
                hit.normal.dot(hit.friction_impulse),
                0.,
                1e-10,
            );
            c.require(
                "friction-cone",
                id,
                hit.friction_impulse.length() <= MU * hit.normal_impulse + 1e-10,
            );
            if hit.first != DECK && hit.second != DECK {
                continue;
            }
            let sign = if hit.first == DECK { 1. } else { -1. };
            c.vector("deck-normal", id, sign * hit.normal, DVec3::Z, 1e-10);
            c.scalar("deck-point[m]", id, hit.point.z, 0., 1e-10);
            let j = sign * (hit.normal * hit.normal_impulse + hit.friction_impulse);
            impulse += j;
            torque += (hit.point - deck.center()).cross(j);
            // 段内接触后还会再次受冲量，只有刻末接触能与最终刚体点速直接比较。
            if hit.time == DT {
                let body = std::iter::once(ships[1].hull())
                    .chain(ships[1].members())
                    .find(|b| b.id == id)
                    .unwrap();
                self.check_end_contact(c, body, hit.point, j);
            }
            if !self.post {
                // 机构每刻先施加整刻重力。前九刻位移为 45gΔt²，第十刻匀速到达甲板。
                c.require("first-impact", id, id == POST && c.tick == 10);
                c.scalar(
                    "first-impact[s]",
                    id,
                    hit.time,
                    (DROP - 45. * G * DT * DT) / (10. * G * DT),
                    1e-10,
                );
            }
            self.post |= id == POST;
            self.arm |= id > POST;
            let (t, other, p) = *first.get_or_insert((hit.time, id, hit.point));
            self.shared |= hit.time == t && id != other && hit.point.distance(p) > 0.01;
            if hit.time != t {
                first = Some((hit.time, id, hit.point));
            }
        }
        let load = step.roots.iter().find(|r| r.id == DECK).unwrap().external;
        c.vector("deck-impulse[N.s]", DECK, load.linear, -impulse, 1e-9);
        c.vector(
            "deck-angular-impulse[N.m.s]",
            DECK,
            load.angular,
            -torque,
            1e-9,
        );
        (impulse, torque.z)
    }
}

fn drop_chain(c: &mut Checks, n: usize) {
    let mut ships = scene(n);
    let drives: Vec<_> = ships[1].members().iter().map(|b| (b.id, OFF)).collect();
    let mass = std::iter::once(ships[1].hull())
        .chain(ships[1].members())
        .map(|b| b.mass.kg)
        .sum::<f64>();
    let arrival_momentum = mass * 10. * G * DT;
    let mut landing = Landing::default();
    let mut swung = vec![false; n];
    for s in &mut ships {
        s.begin(s.stamp()).unwrap();
    }
    c.record_group(&ships, &GroupStep::default());
    for tick in 1..=TICKS {
        c.tick = tick;
        let before = totals(&ships[1], -G * DT * DVec3::Z);
        let step = advance_group(&mut ships, &drives).unwrap();
        for s in &mut ships {
            c.require("stamp", s.hull().id, s.stamp().tick == tick as u64);
            s.begin(s.stamp()).unwrap();
        }
        c.record_group(&ships, &step);
        check_chain(c, &ships[1], &step, &mut swung);
        let up = ships[1].hull().pose.rotation * DVec3::Z;
        landing.tipped |= up.z < std::f64::consts::FRAC_1_SQRT_2;
        let (j, torque_z) = landing.check(c, &step, &ships);
        let after = totals(&ships[1], DVec3::ZERO);
        c.vector(
            "momentum[kg.m/s]",
            POST,
            after.momentum,
            before.momentum + j,
            1e-9 + 1e-10 * arrival_momentum,
        );
        // 重力和沿甲板法线的支撑纠位均不改变绕竖直轴的角动量。
        c.scalar(
            "angular-momentum-z[N.m.s]",
            POST,
            after.angular_z,
            before.angular_z + torque_z,
            1e-9 + 1e-10 * arrival_momentum * 2.5,
        );
        c.require("impact-loss", POST, step.impact_j >= 0.);
        c.scalar(
            "kinetic-energy[J]",
            POST,
            after.energy + step.impact_j,
            before.energy,
            1e-6,
        );
    }
    c.require("post-landed", n, landing.post);
    c.require("post-tipped", n, landing.tipped);
    c.require("arm-landed", n, landing.arm);
    c.require("shared-support", n, landing.shared);
    c.require("stick-observed", n, landing.stuck);
    c.require("slide-observed", n, landing.slid);
    for (i, moved) in swung.iter().enumerate() {
        c.require("swing", i, *moved);
    }
}
