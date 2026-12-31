use crate::precision::{CONTACT_BAND_M, RIGID_CONTACT_M};
use crate::solver::kernel::dynamics::RigidBody;
use crate::solver::kernel::geometry::{
    ContactManifold, SolverContact, SolverFlags, contact_pair::FrictionAnchor,
};
#[cfg(any(not(feature = "avbd"), test))]
use crate::solver::kernel::math::MAX_MANIFOLD_POINTS;
use crate::solver::kernel::math::{Pose, Real, Vector};

#[cfg(feature = "avbd")]
pub(super) mod patch;
#[cfg(test)]
mod tests;

const CAPTURE_SPEED: Real = 0.01;
const MAX_SLIP: Real = 0.001;
const CORRECTION: Real = 0.5;
const MAX_SUPPORT_SLOPE: Real = 0.75;
const SAME_FACE_COS: Real = 0.999;

fn supports_load(normal: Vector, body: &RigidBody) -> bool {
    let force = body.user_force();
    let compression = -normal.dot(force);
    !body.driven
        && compression > 0.
        && force.length_squared() <= (1. + MAX_SUPPORT_SLOPE.powi(2)) * compression.powi(2)
}

#[cfg(any(not(feature = "avbd"), test))]
fn support_face(m: &ContactManifold) -> bool {
    let rows = &m.data.solver_contacts;
    let Some(contact) = rows.iter().find(|row| row.dist <= 0.) else {
        return false;
    };
    // 为承压延续而保留的正隙点可能已经翘起，不能用来把棱边当成面。
    let arm = |row: &SolverContact| m.points[row.contact_indices()[0] as usize].data.solver_dp2;
    let origin = arm(contact);
    let mut spans = rows
        .iter()
        .filter(|row| row.dist <= CONTACT_BAND_M)
        .map(|row| arm(row) - origin);
    let Some(side) = spans.find_map(|delta| {
        let side = m.data.normal.cross(delta);
        (side.length_squared() > RIGID_CONTACT_M.powi(2)).then_some(side)
    }) else {
        return false;
    };
    let min_area_sq = side.length_squared() * RIGID_CONTACT_M.powi(2);
    spans.any(|delta| side.dot(delta).powi(2) > min_area_sq)
}

#[cfg(any(not(feature = "avbd"), test))]
pub(super) fn update(
    m: &mut ContactManifold,
    bodies: [Option<&RigidBody>; 2],
    [first, second]: [Pose; 2],
    pose12: Pose,
    previous: Option<Box<FrictionAnchor>>,
    changed: bool,
) -> Option<Box<FrictionAnchor>> {
    let [Some(a), Some(b)] = bodies else {
        return None;
    };
    let n = m.data.normal;
    let rows = &m.data.solver_contacts;
    if changed
        || !a.is_dynamic()
        || !b.is_dynamic()
        || m.data.relative_dominance != 0
        || m.data.restitution != 0.
        || m.data.friction <= 0.
        || rows.len() < 3
        // 对向夹压没有唯一的承载方向，沿用普通摩擦。
        || supports_load(n, b) == supports_load(-n, a)
        || !support_face(m)
    {
        return None;
    }
    let local_normal = first.rotation.inverse() * n;
    let tangent = |v: Vector| v - n * n.dot(v);
    let point = |row: &SolverContact| {
        b.center_of_mass() + m.points[row.contact_indices()[0] as usize].data.solver_dp2
    };
    let Some(anchor) = previous.filter(|old| old.local_normal.dot(local_normal) > SAME_FACE_COS)
    else {
        for row in rows {
            let p = point(row);
            let velocity = a.velocity_at_point(p) - b.velocity_at_point(p);
            if tangent(velocity).length_squared() > CAPTURE_SPEED.powi(2) {
                return None;
            }
        }
        return Some(Box::new(FrictionAnchor {
            pose12,
            local_normal,
            #[cfg(feature = "avbd")]
            footprint: [(Vector::ZERO, 0.); 3],
        }));
    };

    // 接触点可在裁剪时重排，用相对位姿重建同一对材料点。
    let mut offsets = [Vector::ZERO; MAX_MANIFOLD_POINTS];
    for (row, offset) in rows.iter().zip(&mut offsets) {
        let p = point(row);
        let initial = anchor
            .pose12
            .transform_point(second.inverse_transform_point(p));
        let slip = tangent(first.transform_point(initial) - p);
        if slip.length_squared() > MAX_SLIP.powi(2) {
            return None;
        }
        *offset = slip * CORRECTION;
    }
    for (row, offset) in rows.iter().zip(offsets) {
        m.points[row.contact_indices()[0] as usize]
            .data
            .stick_offset = offset;
    }
    m.data.solver_flags.insert(SolverFlags::STICKING);
    Some(anchor)
}
