use super::*;
use crate::world::SUBSTEP_DT;
use glam::DQuat;
use isleward_physics::CELL;
use voxel::ShapeKind::{InnerCorner, OuterCorner, Ramp};

pub(super) const DEADLINE: usize = 600;
pub(super) const WINDOW: usize = 3600;

pub(super) fn register(out: &mut Vec<Case>) {
    for lower in [Ramp, OuterCorner, InnerCorner] {
        for upper in [Ramp, OuterCorner, InnerCorner] {
            for (slope, yaw, pitch, roll, gap) in [
                (0., 0.37, 0.12, -0.08, 1e-6),
                (0.18, 0.61, -0.23, 0.17, 1. / 64.),
                (-0.18, 1.13, 0.39, -0.31, 0.25),
            ] {
                let tier = if slope != 0.18 {
                    Tier::Stress
                } else if lower == InnerCorner && upper == OuterCorner {
                    Tier::Quick
                } else {
                    Tier::Full
                };
                out.push(Case::new(
                    "PVS-TILT-001",
                    format!("lower={lower:?},upper={upper:?},slope={slope},yaw={yaw},pitch={pitch},roll={roll},gap={gap}"),
                    tier,
                    move |c| {
                        let mut bodies = terrain::tiles(lower, upper);
                        let q = DQuat::from_rotation_y(slope);
                        bodies[0].pose.rotation = q;
                        bodies[1].pose.rotation = q * DQuat::from_rotation_z(yaw)
                            * DQuat::from_rotation_y(pitch) * DQuat::from_rotation_x(roll);
                        bodies[1].pose.translation = q * DVec3::new(0.18, -0.27, 0.) * CELL
                            - bodies[1].pose.rotation * bodies[1].mass.center;
                        tilt(c, bodies, gap);
                    },
                ));
            }
        }
    }
    for f in terrain::fixtures() {
        let name = f.name;
        for reverse in [false, true] {
            let mut bodies = f.bodies.clone();
            if reverse {
                bodies.reverse();
                for b in &mut bodies {
                    std::sync::Arc::make_mut(&mut b.colliders).reverse();
                }
            }
            let tier = if !reverse && matches!(name, "ridge" | "slide") {
                Tier::Quick
            } else {
                Tier::Full
            };
            let case = Fixture { bodies, ..f };
            out.push(Case::new(
                "PVS-TERRAIN-001",
                format!("surface={name},reverse={reverse}"),
                tier,
                move |c| rest(c, &case),
            ));
        }
        if f.expected != Verdict::Stable || f.bodies.iter().filter(|b| !b.prescribed).count() != 1 {
            continue;
        }
        for roll in [0., 0.08] {
            for gap in [1e-6, 1. / 64., 0.25] {
                let tier = if roll == 0. && gap == 1. / 64. {
                    Tier::Full
                } else {
                    Tier::Stress
                };
                let mut bodies = f.bodies.clone();
                let q = DQuat::from_rotation_z(0.61) * DQuat::from_rotation_x(roll);
                for b in &mut bodies {
                    b.pose.rotation = q * b.pose.rotation;
                    b.pose.translation = q * b.pose.translation;
                }
                out.push(Case::new(
                    "PVS-LAND-001",
                    format!("surface={name},roll={roll},gap={gap}"),
                    tier,
                    move |c| land(c, &bodies, gap),
                ));
            }
        }
    }
}

type Anchor = (u64, u64, DVec3);

fn separation(a: &[Anchor], b: &[Anchor]) -> f64 {
    a.iter()
        .map(|&(i, j, p)| {
            b.iter()
                .filter(|&&(u, v, _)| (u, v) == (i, j))
                .map(|&(_, _, q)| q.distance(p))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0., f64::max)
}

fn compare(c: &mut Checks, name: &'static str, a: &[Anchor], b: &[Anchor], tolerance: f64) {
    c.scalar(
        name,
        "contact-set",
        separation(a, b).max(separation(b, a)),
        0.,
        tolerance,
    );
}

#[test]
fn support_switch_distinguishes_order_from_chatter_and_loss() {
    let a = (1, 3, DVec3::ZERO);
    let b = (2, 3, DVec3::X);
    let check = |points: &[Anchor]| {
        let mut c = Checks::default();
        compare(&mut c, "support-switch[m]", &[a, b], points, 1e-5);
        c.failed()
    };
    assert!(!check(&[b, a]));
    assert!(check(&[a]));
    assert!(check(&[a, (2, 3, b.2 + 2e-5 * DVec3::Y)]));
    assert!(check(&[a, (4, 3, b.2)]));
}

pub(crate) fn observe(c: &mut Checks, world: &mut World, bodies: &mut [Body]) {
    let start = bodies.to_vec();
    let mut baseline = None;
    for t in 0..WINDOW {
        let f = world.step(c, bodies);
        if t == 0 || t + 1 == WINDOW {
            geometry::check_frame(c, &f);
        }
        equilibrium(c, &f, &start);
        for b in bodies.iter().filter(|b| !b.prescribed) {
            c.require("continuous-sleep", b.id, b.sleeping);
        }
        let points: Vec<_> = f
            .contacts
            .iter()
            .filter(|r| r.normal_impulse > 1e-10)
            .map(|r| (r.first, r.second, r.point))
            .collect();
        let shown: Vec<_> = f
            .final_contacts
            .iter()
            .filter(|r| r.supporting)
            .map(|r| (r.first, r.second, r.point))
            .collect();
        c.require(
            "visible-loads",
            "HUD",
            !f.hud_truncated && !shown.is_empty(),
        );
        compare(c, "support-handoff[m]", &points, &shown, 1e-8);
        let first = baseline.get_or_insert_with(|| points.clone());
        compare(c, "support-switch[m]", &points, first, 1e-5);
    }
}

fn rest(c: &mut Checks, f: &Fixture) {
    if !confirm(c, &f.bodies, f.expected, None) {
        return;
    }
    let mut bodies = f.bodies.clone();
    let mut world = World::default();
    let first = world.step(c, &mut bodies);
    first_contact(c, &first);
    if f.expected == Verdict::Unstable {
        release(c, &first);
        if f.name == "slide" {
            let downhill = (DVec3::X - DVec3::Z).normalize();
            let b = bodies.iter().find(|b| !b.prescribed).unwrap();
            c.vector(
                "slope-v[m/s]",
                b.id,
                b.linear,
                downhill * (9.81 * DT * (1. - 0.65) / 2_f64.sqrt()),
                1e-8,
            );
            c.vector("slope-w[rad/s]", b.id, b.angular, DVec3::ZERO, 1e-8);
        } else {
            let b = bodies.iter().find(|b| b.id == 3).unwrap();
            c.require("ridge-tip", b.id, b.angular.y > 1e-8);
        }
        return;
    }
    equilibrium(c, &first, &f.bodies);
    for _ in 1..SLEEP_WARMUP + 4 {
        let frame = world.step(c, &mut bodies);
        equilibrium(c, &frame, &f.bodies);
    }
    observe(c, &mut world, &mut bodies);
    c.require(
        "window-complete",
        f.name,
        c.tick == SLEEP_WARMUP + 4 + WINDOW,
    );
    let Some(id) = f.remove else { return };
    bodies.retain(|b| b.id != id);
    if !confirm(c, &bodies, Verdict::Unstable, None) {
        return;
    }
    let released = world.step(c, &mut bodies);
    geometry::check_frame(c, &released);
    release(c, &released);
    c.require(
        "no-ghost-reaction",
        id,
        released
            .contacts
            .iter()
            .all(|r| r.first != id && r.second != id),
    );
    c.require(
        "cut-awake",
        id,
        bodies.iter().filter(|b| !b.prescribed).all(|b| !b.sleeping),
    );
}

pub(super) fn fall_distance(tick: usize, time: f64) -> f64 {
    let elapsed = (tick - 1) as f64 * DT + time;
    let full = (elapsed / SUBSTEP_DT).floor();
    let remaining = elapsed - full * SUBSTEP_DT;
    9.81 * SUBSTEP_DT * (full + 1.) * (0.5 * full * SUBSTEP_DT + remaining)
}

#[test]
fn free_fall_uses_the_velocity_of_each_partial_step() {
    let h = SUBSTEP_DT;
    for (tick, time, units) in [
        (1, 1.5 * h, 2.),
        (1, DT, 10.),
        (2, 0., 10.),
        (2, 0.5 * h, 12.5),
    ] {
        let expected = units * 9.81 * h * h;
        assert!((fall_distance(tick, time) - expected).abs() < 1e-15);
    }
    let gap = 3.75 * 9.81 * h * h;
    let time = crate::world::landing_time(gap, 0., 9.81);
    assert!((time - 2.25 * h).abs() < 1e-15);
}

fn land(c: &mut Checks, target: &[Body], gap: f64) {
    if !confirm(c, target, Verdict::Stable, None) {
        return;
    }
    let mut world = World::default();
    let mut bodies = target.to_vec();
    let i = bodies.iter().position(|b| !b.prescribed).unwrap();
    bodies[i].pose.translation.z += gap;
    let mut initial = None;
    for tick in 1..=DEADLINE {
        let f = world.step(c, &mut bodies);
        if initial.is_none()
            && let Some(r) = f.contacts.iter().find(|r| r.normal_impulse > 1e-10)
        {
            geometry::check_frame(c, &f);
            let distance = fall_distance(tick, r.time);
            c.scalar("first-fall[m]", r.time, distance, gap, 2e-8);
            initial = Some(tick);
        }
    }
    c.require("landed", bodies[i].id, initial.is_some());
    c.require("rest-deadline", bodies[i].id, bodies[i].sleeping);
    c.vector(
        "target-center[m]",
        bodies[i].id,
        bodies[i].center(),
        target[i].center(),
        1e-5,
    );
    c.scalar(
        "target-angle[rad]",
        bodies[i].id,
        (bodies[i].pose.rotation * target[i].pose.rotation.conjugate())
            .to_scaled_axis()
            .length(),
        0.,
        1e-5,
    );
    observe(c, &mut world, &mut bodies);
    c.require("window-complete", bodies[i].id, c.tick == DEADLINE + WINDOW);
}

fn tilt(c: &mut Checks, mut bodies: [Body; 2], gap: f64) {
    let normal = bodies[0].pose.rotation * DVec3::Z;
    let bottom = geometry::lowest(&bodies[1], normal).unwrap();
    bodies[1].pose.translation.z += gap - bottom / normal.z;
    c.require(
        "clear-drop",
        2,
        geometry::contacts(&bodies).is_ok_and(|s| s.is_empty()),
    );
    let mut hit = false;
    let mut pivot = false;
    let mut world = World::default();
    for tick in 1..=DEADLINE {
        let f = world.step(c, &mut bodies);
        crate::reference::friction::check(c, &f);
        if !hit && let Some(r) = f.contacts.iter().find(|r| r.normal_impulse > 1e-10) {
            c.scalar(
                "first-fall[m]",
                r.time,
                fall_distance(tick, r.time),
                gap,
                2e-8,
            );
            c.scalar("landing-plane[m]", r.time, r.point.dot(normal), 0., 1e-8);
            hit = true;
        }
        pivot |= hit && bodies[1].angular.length() > 1e-8;
    }
    c.require("landed", 2, hit);
    c.require("off-axis-rock", 2, pivot);
    c.require("rest-deadline", 2, bodies[1].sleeping);
    match geometry::seated(&bodies[1], normal) {
        Ok((cargo, shift)) => {
            c.scalar("seating-shift[m]", 2, shift, 0., 1e-8);
            confirm(c, &[bodies[0].clone(), cargo], Verdict::Stable, None);
        }
        Err(reason) => c.undecided(reason),
    }
    observe(c, &mut world, &mut bodies);
    c.require("window-complete", 2, c.tick == DEADLINE + WINDOW);
}
