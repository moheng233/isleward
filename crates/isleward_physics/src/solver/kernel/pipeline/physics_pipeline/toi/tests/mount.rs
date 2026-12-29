use super::*;
use crate::{
    Collider as Leaf,
    broad_phase::Aabb,
    geometry::{
        boundary::Raw,
        contact::{BoundGeometry, Exclusion, Housing},
    },
    solver::simulation::leaf,
};
use glam::DVec3;

#[derive(Clone, Copy, Debug)]
enum Coverage {
    None,
    Whole,
    Half,
}

struct Mount {
    parent: usize,
    head: Option<Aabb>,
}

impl PhysicsHooks for Mount {
    fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
        Some(Exclusion {
            parent: slots.iter().position(|&s| s == self.parent)?,
            housing: Housing::Raw(Raw(0)),
            head_local: self.head?,
        })
    }
}

fn run(reverse: bool, cover: Coverage, spin: bool, start: f64) {
    let (mut w, mut pipeline) = fixture();
    let h = 1. - start;
    w.integration_parameters.dt = h;
    let half = DVec3::new(0.125, 0.5, 0.5);
    let parent = usize::from(reverse);
    let hooks = Mount {
        parent,
        head: match cover {
            Coverage::None => None,
            Coverage::Whole => Some(Aabb {
                min: -half,
                max: half,
            }),
            Coverage::Half => Some(Aabb {
                min: -half,
                max: half.with_y(0.),
            }),
        },
    };
    let angle = 0.6_f64.atan2(0.8);
    let (x, v, theta, omega) = if spin {
        (0.9, 0., angle + 0.25 - 0.5 * start, -0.5)
    } else {
        (start, 1., angle, 0.)
    };
    let mut child = RigidBodyBuilder::dynamic()
        .translation(Vector::X * x)
        .linvel(Vector::X * v)
        .rotation(Vector::Z * theta);
    child.angvel = Vector::Z * omega;
    let mut parts = [
        (
            RigidBodyBuilder::fixed(),
            Leaf::cuboid(DVec3::new(1., -2., -1.), DVec3::new(2., 2., 1.)),
        ),
        (child, Leaf::cuboid(-half, half)),
    ];
    if reverse {
        parts.reverse();
    }
    let mut order = Vec::new();
    for (slot, (body, shape)) in parts.into_iter().enumerate() {
        let (pose, geometry) = leaf(&shape).unwrap();
        let collider = ColliderBuilder::new(geometry)
            .position(pose)
            .density(4.)
            .friction(0.);
        let (handle, co) = w.insert(body.binding(1 + slot as u64, slot), collider);
        let collider = w.colliders.index_mut_internal(co);
        collider.geometry = Some(BoundGeometry::One([shape].into()));
        collider.flags.filter_contacts = slot == parent;
        order.push(handle);
    }
    let child = order[1 - parent];
    let mut clock = Clock::default();
    clock.begin(&w, &order, start, 1.);
    if start == 0. {
        assert!(pipeline.initial_due(&mut w, &hooks, &mut clock).is_none());
    }
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    pipeline
        .step_pass(
            &mut w,
            &hooks,
            &mut clock,
            &SolveSelection::kick(),
            &mut pass,
        )
        .unwrap();
    eprintln!(
        "reverse={reverse} cover={cover:?} spin={spin} start={start} first={} rows={} hits={}",
        clock.time,
        pass.rows.len(),
        clock.due.hits.len()
    );
    assert!(pass.rows.is_empty());
    assert!((w.bodies[child].mass() - 1.).abs() < 1e-14);
    let (at, y) = match cover {
        Coverage::Whole => {
            assert!(clock.due.hits.is_empty());
            assert_eq!(clock.time, 1.);
            assert!((w.bodies[child].translation().x - x - v * h).abs() < 1e-12);
            assert_eq!(w.bodies[child].linvel(), v * Vector::X);
            return;
        }
        Coverage::None => (0.6, -0.325),
        Coverage::Half => (if spin { 0.5 } else { 0.9 }, 0.075),
    };
    assert!((clock.time - at).abs() < 1e-10 && !clock.due.hits.is_empty());
    let selection = SolveSelection::impact(&clock.due, &w.bodies);
    pipeline.wake_due(&mut w, &clock.due);
    pass.begin(Phase::Impact, clock.window(0.));
    pipeline
        .step_pass(&mut w, &hooks, &mut clock, &selection, &mut pass)
        .unwrap();
    let inertia_z = (1. + 0.25 * 0.25) / 12.;
    let expected_j = (v - omega * y) / (1. + y * y / inertia_z);
    let (vx, wz) = (v - expected_j, omega + y * expected_j / inertia_z);
    let pair = w.narrow_phase.contact_pairs().next().unwrap();
    let mut j = 0.;
    let mut torque_z = 0.;
    for row in &pass.rows {
        let m = &pair.solver_manifolds()[row.ordinal];
        let p = m.points[row.point as usize].data;
        let first = w.colliders[pair.collider1].parent() == Some(child);
        let arm = if first { p.solver_dp1 } else { p.solver_dp2 };
        let n = if first { -m.data.normal } else { m.data.normal };
        assert!(
            (arm.y - y).abs() < 1e-9 && (arm.z.abs() - 0.5).abs() < 1e-9,
            "{arm:?}"
        );
        assert!((n + Vector::X).length() < 1e-9, "{n:?}");
        j += p.impulse;
        torque_z += arm.cross(n * p.impulse).z;
    }
    eprintln!(
        "J={j} J_target={expected_j} tau_z={torque_z} next={} rows={:?}",
        clock.time, pass.rows
    );
    assert_eq!(pass.rows.len(), 2);
    assert!((j - expected_j).abs() < 1e-8 && (torque_z - y * j).abs() < 1e-8);
    assert_eq!(clock.time, 1.);
    assert!(clock.due.hits.is_empty());
    assert_eq!(pass.window.external_dt, 0.);
    let rb = &w.bodies[child];
    assert!((rb.linvel() - vx * Vector::X).length() < 1e-8);
    assert!((rb.angvel() - wz * Vector::Z).length() < 1e-8);
    let end_x = x + v * (at - start) + vx * (1. - at);
    assert!((rb.translation() - end_x * Vector::X).length() < 1e-8);
    let end_angle = theta + omega * (at - start) + wz * (1. - at);
    let tangent = *rb.rotation() * Vector::X;
    assert!((tangent - Vector::new(end_angle.cos(), end_angle.sin(), 0.)).length() < 1e-8);
}

#[test]
fn whole_and_unmasked_housing_keep_their_distinct_first_arrivals() {
    for reverse in [false, true] {
        run(reverse, Coverage::None, false, 0.);
        run(reverse, Coverage::Whole, false, 0.);
        run(reverse, Coverage::Whole, true, 0.);
    }
}

#[test]
fn a_translating_rim_hits_inside_the_original_leaf_overlap() {
    for reverse in [false, true] {
        for start in [0., 0.8] {
            run(reverse, Coverage::Half, false, start);
        }
    }
}

#[test]
fn a_rotating_rim_hits_inside_the_original_leaf_overlap() {
    for reverse in [false, true] {
        for start in [0., 0.25] {
            run(reverse, Coverage::Half, true, start);
        }
    }
}
