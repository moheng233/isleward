mod dynamic;
mod impact;
mod stack;
mod support;

use crate::{
    Case, Checks, Tier,
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cube, cuboid, landing_time, once},
};
use glam::{DQuat, DVec3};
use isleward_physics::{Body, DT, solver::ContactDiagnostic};
use std::fmt::Display;

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const G: f64 = 9.81;
const J_NS: f64 = 1e-6;

pub(crate) fn register(out: &mut Vec<Case>) {
    impact::register(out);
    support::register(out);
    stack::register(out);
    dynamic::register(out);
}

fn weighted(mut b: Body) -> Body {
    b.gravity = -G * Z;
    b
}

fn fixed(mut b: Body) -> Body {
    b.prescribed = true;
    b
}

fn pair(row: &ContactDiagnostic) -> (u64, u64) {
    (row.first.min(row.second), row.first.max(row.second))
}

fn pressure(f: &Frame, a: u64, b: u64) -> f64 {
    f.contacts
        .iter()
        .filter(|r| pair(r) == (a, b))
        .map(|r| r.normal_impulse)
        .sum()
}

fn impulse(row: &ContactDiagnostic, on: u64) -> DVec3 {
    let j = row.normal * row.normal_impulse + row.friction_impulse;
    if row.first == on {
        return -j;
    }
    assert_eq!(row.second, on);
    j
}

fn translate(c: &mut Checks, b: &Body, start: DVec3, v: DVec3) {
    motion(c, b, start + v * DT, v);
}

fn accelerate(c: &mut Checks, b: &Body, start: DVec3, acceleration: DVec3) {
    let v = acceleration * DT;
    motion(c, b, start + 0.5 * (DT + SUBSTEP_DT) * v, v);
}

fn motion(c: &mut Checks, b: &Body, end: DVec3, v: DVec3) {
    c.vector("v[m/s]", b.id, b.linear, v, 1e-6);
    c.vector("omega[rad/s]", b.id, b.angular, O, 1e-6);
    c.vector("position[m]", b.id, b.center(), end, 1e-5);
    c.scalar(
        "turn[rad]",
        b.id,
        b.pose.rotation.angle_between(DQuat::IDENTITY),
        0.,
        1e-6,
    );
}

#[derive(Clone, Copy, Default)]
struct Load {
    j: DVec3,
    moment: DVec3,
}

impl Load {
    fn add(&mut self, row: &ContactDiagnostic, on: u64, origin: DVec3) {
        let j = impulse(row, on);
        self.j += j;
        self.moment += (row.point - origin).cross(j);
    }

    fn check(self, c: &mut Checks, at: impl Display + Copy, kg: f64, first_moment: DVec3, dv: f64) {
        let j = kg * dv * Z;
        let moment = first_moment.cross(dv * Z);
        c.vector("cut-J[Ns]", at, self.j, j, J_NS + 1e-10 * j.length());
        c.vector(
            "cut-L[Nms]",
            at,
            self.moment,
            moment,
            1e-6 + 1e-10 * moment.length(),
        );
    }
}
