pub(crate) mod bearing;
mod chase;
mod recoil;
mod roll;
#[cfg(test)]
mod tests;
mod toe;
mod unload;

use crate::{
    Case, Checks, Tier,
    ledger::{PhaseKind, Phases, phases},
    reference::friction,
    surfaces::{geometry, wedge},
    world::{Frame, SUBSTEP_DT, SUBSTEPS, World, cuboid},
};
use glam::{DQuat, DVec3, IVec3};
use isleward_physics::{Body, CELL, DT, Pose, solver::audit::Motion};
use voxel::{Shape, Symbol};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;
const U: DVec3 = DVec3::new(1.5, -2., 0.75);
const G: f64 = 9.81;
const MU: f64 = 0.65;

pub(crate) fn register(out: &mut Vec<Case>) {
    bearing::register(out);
    chase::register(out);
    recoil::register(out);
    roll::register(out);
    toe::register(out);
    unload::register(out);
}

fn energy(bodies: &[Body], states: &[Motion], u: DVec3) -> f64 {
    bodies
        .iter()
        .zip(states)
        .filter(|(b, _)| !b.prescribed)
        .map(|(b, m)| {
            let w = m.pose.rotation.conjugate() * m.angular;
            0.5 * (b.mass.kg * (m.linear - u).length_squared() + w.dot(b.mass.inertia * w))
        })
        .sum()
}

pub(crate) fn step(c: &mut Checks, world: &mut World, bodies: &mut [Body]) -> Frame {
    let frame = world.step(c, bodies);
    let mut fixed = frame.before.iter().filter(|b| b.prescribed);
    let u = fixed.next().map_or(O, |b| b.linear);
    assert!(
        frame
            .before
            .iter()
            .filter(|b| b.prescribed)
            .all(|b| b.linear == u && b.angular == O)
    );
    check_passes(c, &frame, u);
    frame
}

fn boundaries(frame: &Frame) -> impl Iterator<Item = Phases<'_>> {
    let steps = &frame.audit.substeps;
    (0..steps.len()).map(move |index| phases(steps, index).expect("incomplete traversal"))
}

fn check_passes(c: &mut Checks, frame: &Frame, u: DVec3) {
    for view in boundaries(frame) {
        let sub = view.step;
        let gain = |c: &mut Checks, pre: &[Motion], post: &[Motion]| {
            let before = energy(&frame.before, pre, u);
            let solved = energy(&frame.before, post, u);
            c.scalar(
                "impact-gain[J]",
                sub.time,
                (solved - before).max(0.),
                0.,
                1e-9 + 1e-10 * before,
            );
        };
        for phase in view.iter() {
            gain(c, phase.before, phase.solved);
            friction::check_law(c, phase);
        }
        if view.impact.is_none() && view.kick.is_none() {
            gain(c, &sub.before, &sub.solved);
        }
    }
}

fn impulse(f: &Frame, from: u64, to: u64) -> DVec3 {
    f.contacts
        .iter()
        .map(|r| {
            let j = r.normal_impulse * r.normal + r.friction_impulse;
            match (r.first, r.second) {
                (a, b) if (a, b) == (from, to) => j,
                (a, b) if (a, b) == (to, from) => -j,
                _ => O,
            }
        })
        .sum()
}

fn drum(id: u64, center: DVec3) -> Body {
    let mut cells = Vec::new();
    for x in 0..7 {
        for z in 0..7 {
            let shape = match x.min(6 - x) + z.min(6 - z) {
                0 => continue,
                1 => match (x < 3, z < 3) {
                    (true, true) => Shape::RampDownXNeg,
                    (false, true) => Shape::RampDownXPos,
                    (true, false) => Shape::RampUpXNeg,
                    (false, false) => Shape::RampUpXPos,
                },
                _ => Shape::Full,
            };
            for y in 0..4 {
                cells.push((IVec3::new(x, y, z), Symbol::from_geometry(shape as u8, 1)));
            }
        }
    }
    let g = geometry(cells);
    Body {
        id,
        mass: g.mass(),
        colliders: g.colliders().into(),
        pose: Pose {
            translation: center - g.mass().center,
            rotation: DQuat::IDENTITY,
        },
        gravity: -G * Z,
        linear: O,
        angular: O,
        prescribed: false,
        sleeping: false,
    }
}
