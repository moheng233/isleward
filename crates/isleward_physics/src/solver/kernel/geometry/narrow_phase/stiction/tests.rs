use super::*;
use crate::solver::{
    FRICTION,
    kernel::{
        dynamics::RigidBodyBuilder,
        geometry::{Contact, SolverContact},
    },
};
use parry3d_f64::shape::PackedFeatureId;

fn stack() -> ([RigidBody; 2], ContactManifold) {
    let mut bodies = [(); 2].map(|_| RigidBodyBuilder::dynamic().build());
    bodies[1].add_force(-Vector::Z, false);
    let mut m = ContactManifold::new();
    m.data.normal = Vector::Z;
    m.data.friction = FRICTION;
    for p in [Vector::X, Vector::Y, -Vector::X, -Vector::Y] {
        let id = m.points.len();
        m.points.push(Contact::new(
            p,
            p,
            PackedFeatureId::UNKNOWN,
            PackedFeatureId::UNKNOWN,
            0.,
        ));
        m.points[id].data.solver_dp2 = p;
        m.data.solver_contacts.push(SolverContact {
            contact_id: [id as u64],
            anchor1: p,
            anchor2: p,
            dist: 0.,
            tangent_velocity: Vector::ZERO,
            padding: Default::default(),
        });
    }
    (bodies, m)
}

fn refresh(
    m: &mut ContactManifold,
    bodies: &[RigidBody; 2],
    delta: Vector,
    anchor: Option<Box<FrictionAnchor>>,
) -> Option<Box<FrictionAnchor>> {
    m.data.solver_flags = SolverFlags::default();
    let relative = Pose::from_translation(delta);
    update(
        m,
        bodies.each_ref().map(Some),
        [Pose::IDENTITY, relative],
        relative,
        anchor,
        false,
    )
}

#[test]
fn clipped_rows_keep_only_tangential_drift_until_breakaway() {
    let (bodies, mut m) = stack();
    let start = 0.15 * Vector::X;
    let anchor = refresh(&mut m, &bodies, start, None).unwrap();
    m.data.solver_contacts.reverse();
    let delta = 0.0006 * Vector::X - 0.0002 * Vector::Z;
    let anchor = refresh(&mut m, &bodies, start + delta, Some(anchor)).unwrap();
    assert!(m.data.solver_flags.contains(SolverFlags::STICKING));
    assert_eq!(m.data.friction, FRICTION);
    for pt in &m.points {
        assert!(pt.data.stick_offset.distance(-0.0003 * Vector::X) < 1e-12);
    }

    let moved = start + 0.002 * Vector::X;
    assert!(refresh(&mut m, &bodies, moved, Some(anchor)).is_none());
    assert!(!m.data.solver_flags.contains(SolverFlags::STICKING));
    let anchor = refresh(&mut m, &bodies, moved, None).unwrap();
    assert!(refresh(&mut m, &bodies, moved, Some(anchor)).is_some());
    assert!(
        m.points
            .iter()
            .all(|p| p.data.stick_offset.length() < 1e-12)
    );
}

#[test]
fn capture_uses_relative_surface_speed_including_spin() {
    let (mut bodies, mut m) = stack();
    for b in &mut bodies {
        b.set_linvel(100. * Vector::X, false);
    }
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_some());
    bodies[1].set_angvel(0.02 * Vector::Z, false);
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_none());
    bodies[1].set_angvel(Vector::ZERO, false);
    bodies[0].set_linvel(99.98 * Vector::X, false);
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_none());
}

#[test]
fn a_lifting_edge_cannot_keep_or_recapture_the_face() {
    let (bodies, mut m) = stack();
    let anchor = refresh(&mut m, &bodies, Vector::ZERO, None).unwrap();
    m.data.solver_contacts[2].dist = 0.00018;
    m.data.solver_contacts[3].dist = 0.00018;
    assert!(refresh(&mut m, &bodies, Vector::ZERO, Some(anchor)).is_none());
    assert!(!m.data.solver_flags.contains(SolverFlags::STICKING));
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_none());
    m.data.solver_contacts[2].dist = CONTACT_BAND_M;
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_some());
    m.points[2].data.solver_dp2 = (Vector::X + Vector::Y) * 0.5;
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_none());
}

#[test]
fn opening_or_squeezing_the_interface_ends_carry() {
    let (mut bodies, mut m) = stack();
    let anchor = refresh(&mut m, &bodies, Vector::ZERO, None).unwrap();
    for row in &mut m.data.solver_contacts {
        row.dist = 0.00005;
    }
    assert!(refresh(&mut m, &bodies, Vector::ZERO, Some(anchor)).is_none());
    assert!(!m.data.solver_flags.contains(SolverFlags::STICKING));
    for row in &mut m.data.solver_contacts {
        row.dist = 0.;
    }
    bodies[0].add_force(Vector::Z, false);
    assert!(refresh(&mut m, &bodies, Vector::ZERO, None).is_none());
    assert!(!m.data.solver_flags.contains(SolverFlags::STICKING));
}

#[cfg(feature = "avbd")]
fn patch_at(
    parts: &mut [ContactManifold],
    bodies: &[RigidBody; 2],
    translation: Vector,
    previous: Option<Box<FrictionAnchor>>,
) -> Option<Box<FrictionAnchor>> {
    let relative = Pose::from_translation(translation);
    for m in &mut *parts {
        m.data.solver_flags = SolverFlags::default();
    }
    patch::update(
        parts,
        bodies.each_ref().map(Some),
        [Pose::IDENTITY, relative],
        relative,
        previous,
        false,
    )
}

#[cfg(feature = "avbd")]
#[test]
fn split_support_can_record_a_near_face_without_applying_a_load() {
    let (bodies, mut m) = stack();
    for row in &mut m.data.solver_contacts {
        row.dist = 0.00005;
    }
    let mut parts = [m.clone(), m];
    parts[0].data.solver_contacts.truncate(2);
    parts[1].data.solver_contacts.drain(0..2);
    let saved = patch_at(&mut parts, &bodies, Vector::ZERO, None).unwrap();
    assert!(
        parts
            .iter()
            .all(|m| !m.data.solver_flags.contains(SolverFlags::STICKING))
    );
    parts.reverse();
    let saved = patch_at(&mut parts, &bodies, Vector::X * 0.0004, Some(saved)).unwrap();
    for m in &parts {
        assert!(m.data.solver_flags.contains(SolverFlags::STICKING));
        for row in &m.data.solver_contacts {
            let data = &m.points[row.contact_indices()[0] as usize].data;
            assert!(data.stick_offset.distance(Vector::X * -0.0002) < 1e-12);
            assert_eq!(data.impulse, 0.);
        }
    }
    parts[1].data.normal = Vector::Y;
    assert!(patch_at(&mut parts, &bodies, Vector::ZERO, Some(saved)).is_none());
}

#[cfg(feature = "avbd")]
#[test]
fn clipping_to_one_point_cannot_capture_or_retain_a_lifted_face() {
    let (bodies, m) = stack();
    let mut parts = [m];
    let anchor = patch_at(&mut parts, &bodies, Vector::ZERO, None).unwrap();
    parts[0].data.solver_contacts.truncate(1);
    assert!(patch_at(&mut parts, &bodies, Vector::ZERO, None).is_none());
    let saved = patch_at(&mut parts, &bodies, Vector::Z * 0.00005, Some(anchor)).unwrap();
    assert!(patch_at(&mut parts, &bodies, Vector::Z * 0.0002, Some(saved)).is_none());
}

#[cfg(feature = "avbd")]
#[test]
fn clipped_support_needs_area_without_exchanging_penetration_for_lift() {
    use crate::solver::kernel::math::Rotation;
    let (bodies, m) = stack();
    let trial = |rows, height, angle| {
        let mut parts = [m.clone()];
        let anchor = patch_at(&mut parts, &bodies, Vector::ZERO, None);
        parts[0].data.solver_contacts.truncate(rows);
        let pose = Pose::from_parts(
            Vector::Z * height,
            Rotation::from_scaled_axis(Vector::Y * angle),
        );
        patch::update(
            &mut parts,
            bodies.each_ref().map(Some),
            [Pose::IDENTITY, pose],
            pose,
            anchor,
            false,
        )
        .is_some()
    };
    assert!(trial(2, 0.000075, 0.000075));
    assert!(!trial(1, 0.000075, 0.000075));
    assert!(!trial(2, 0.00011, 0.00011));
    assert!(!trial(2, 0.00009, 0.00013));
}
