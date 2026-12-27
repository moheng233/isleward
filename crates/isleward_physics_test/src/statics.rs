mod balance;
mod geometry;
mod orient;
mod replay;
mod terrain;
pub(crate) mod variation;

pub(crate) use geometry::{check_advance, predicted_contact};
pub(crate) use replay::observe;

use crate::{
    Case, Checks, Tier,
    world::{Frame, World},
};
use glam::DVec3;
use isleward_physics::{Body, DT};

pub(crate) const SLEEP_WARMUP: usize = 35;

#[derive(Clone, Copy, Debug)]
struct Site {
    a: usize,
    b: usize,
    p: DVec3,
    n: DVec3,
    dims: [u8; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Verdict {
    Stable,
    Unstable,
}

struct Fixture {
    name: &'static str,
    bodies: Vec<Body>,
    expected: Verdict,
    remove: Option<u64>,
}

pub(super) fn register(out: &mut Vec<Case>) {
    orient::register(out);
    replay::register(out);
    variation::register(out);
}

fn confirm(c: &mut Checks, bodies: &[Body], expected: Verdict, dims: Option<[u8; 2]>) -> bool {
    let sites = match geometry::contacts(bodies) {
        Ok(s) => s,
        Err(reason) => {
            c.undecided(reason);
            return false;
        }
    };
    if let Some(pair) = dims {
        c.require(
            "exposed-dimensions",
            format_args!("{pair:?} actual={sites:?}"),
            sites.iter().any(|s| s.dims == pair),
        );
    }
    for (i, b) in bodies.iter().enumerate().filter(|(_, b)| !b.prescribed) {
        c.require(
            "reference-touch",
            b.id,
            sites.iter().any(|s| s.a == i || s.b == i),
        );
    }
    match balance::certify(bodies, &sites) {
        Ok(p) => {
            c.require(
                "static-verdict",
                format_args!("{expected:?} proof={p:?}"),
                expected == p.verdict,
            );
            c.scalar(
                "static-residual[normalized]",
                format_args!("{:?} margin={:e}", p.verdict, p.margin),
                p.residual,
                0.,
                1e-11,
            );
            expected == p.verdict
        }
        Err(reason) => {
            c.undecided(format_args!("{reason}: {sites:?}"));
            false
        }
    }
}

fn equilibrium(c: &mut Checks, f: &Frame, origin: &[Body]) {
    for (base, b) in origin.iter().zip(&f.after).filter(|(_, b)| !b.prescribed) {
        let mut impulse = DVec3::ZERO;
        let mut moment = DVec3::ZERO;
        for r in &f.contacts {
            let sign = if r.second == b.id {
                1.
            } else if r.first == b.id {
                -1.
            } else {
                continue;
            };
            let j = sign * (r.normal * r.normal_impulse + r.friction_impulse);
            impulse += j;
            moment += (r.point - b.center()).cross(j);
        }
        let target = -b.gravity * b.mass.kg * DT;
        c.vector(
            "bearing-J[Ns]",
            b.id,
            impulse,
            target,
            1e-10 + 1e-10 * target.length(),
        );
        c.vector("bearing-L[Nms]", b.id, moment, DVec3::ZERO, 1e-9);
        c.vector("bearing-v[m/s]", b.id, b.linear, DVec3::ZERO, 1e-8);
        c.vector("bearing-w[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-8);
        c.vector("bearing-drift[m]", b.id, b.center(), base.center(), 1e-8);
        c.scalar(
            "bearing-angle[rad]",
            b.id,
            (b.pose.rotation * base.pose.rotation.conjugate())
                .to_scaled_axis()
                .length(),
            0.,
            1e-8,
        );
    }
}

fn release(c: &mut Checks, f: &Frame) {
    let power: f64 = f
        .after
        .iter()
        .filter(|b| !b.prescribed)
        .map(|b| b.gravity.dot(b.linear) * b.mass.kg)
        .sum();
    c.require("gravitational-release[W]", power, power > 1e-10);
    c.require(
        "not-stuck",
        "moving",
        f.after
            .iter()
            .any(|b| !b.prescribed && !b.sleeping && b.linear.length() > 1e-8),
    );
}

fn first_contact(c: &mut Checks, f: &Frame) {
    geometry::check_frame(c, f);
    for b in f.before.iter().filter(|b| !b.prescribed) {
        c.require(
            "initial-bearing",
            b.id,
            f.contacts.iter().any(|r| {
                r.time == 0. && r.normal_impulse > 1e-10 && (r.first == b.id || r.second == b.id)
            }),
        );
    }
}
