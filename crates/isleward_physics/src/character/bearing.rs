use super::{INERTIA_DET_MIN, SUPPORT_SEPARATION_SPEED, WALKABLE};
use crate::{
    BodyGeometry, BodyOf, Mass,
    broad_phase::BroadPhase,
    geometry::{
        boundary::{View, candidates},
        contact::{Decision, PairView, Patches, Response, contact_roundoff},
        convex, patch,
    },
};
use glam::{DMat3, DVec3};
use parry3d_f64::{
    math::Vector,
    query::{gjk::VoronoiSimplex, point::local_point_projection_on_support_map},
    shape::SupportMap,
    utils::point_cloud_support_point,
};

#[cfg(test)]
mod tests;

const BEARING_MARGIN: f64 = 0.0005;

#[derive(Default)]
struct Footprint(Vec<Vector>);

impl SupportMap for Footprint {
    fn local_support_point(&self, dir: Vector) -> Vector {
        point_cloud_support_point(dir.with_z(0.), &self.0).with_z(0.)
    }
}

pub(super) enum Reaction {
    Carried(f64),
    Free(f64),
}

impl Reaction {
    pub fn inverse_mass(&self) -> f64 {
        match self {
            Self::Carried(_) => 0.,
            Self::Free(inverse_mass) => *inverse_mass,
        }
    }
}

// 只估计脚下施力点的退让，实际反冲由联立求解从顶层传递。
pub(super) fn reaction(
    broad: &BroadPhase,
    bodies: &[BodyOf<impl BodyGeometry>],
    foot: usize,
    point: DVec3,
) -> Result<Reaction, String> {
    let mut index = foot;
    let mut load = point;
    let mut mass = Mass::default();
    let mut visited = Vec::new();
    loop {
        let base = &bodies[index];
        if super::inverse_mass(base) == 0. {
            return Ok(Reaction::Carried(base.velocity_at(load).z));
        }
        visited.push(index);
        let rotation = DMat3::from_quat(base.pose.rotation);
        mass = mass.combined(Mass {
            kg: base.mass.kg,
            center: base.center() - point,
            inertia: rotation * base.mass.inertia * rotation.transpose(),
        });
        let Some((next, pivot)) = bearing(broad, bodies, index, load, &visited)? else {
            let axis = mass.center.cross(DVec3::Z);
            let spin = if mass.inertia.determinant().abs() > INERTIA_DET_MIN {
                axis.dot(mass.inertia.inverse() * axis)
            } else {
                0.
            };
            return Ok(Reaction::Free(mass.kg.recip() + spin));
        };
        let arm = point - pivot;
        let axis = arm.cross(DVec3::Z);
        if axis.length_squared() > BEARING_MARGIN.powi(2) {
            let unit = axis.normalize();
            let offset = (mass.center + arm).cross(unit);
            let inertia = unit.dot(mass.inertia * unit) + mass.kg * offset.length_squared();
            return Ok(Reaction::Free(
                axis.length_squared() / inertia + super::inverse_mass(&bodies[next]),
            ));
        }
        load = pivot;
        index = next;
    }
}

fn bearing(
    broad: &BroadPhase,
    bodies: &[BodyOf<impl BodyGeometry>],
    index: usize,
    load: DVec3,
    visited: &[usize],
) -> Result<Option<(usize, DVec3)>, String> {
    let base = &bodies[index];
    let tree = broad.local(index);
    let Some(bounds) = tree.bounds() else {
        return Ok(None);
    };
    let mut supports = Vec::new();
    broad.any(bounds.world(base.pose).expanded(BEARING_MARGIN), |i| {
        if !visited.contains(&i) {
            supports.push(i);
        }
        false
    });
    supports.sort_unstable_by_key(|&i| bodies[i].id);
    let mut footprint = Footprint::default();
    let mut owners = Vec::new();
    let mut patches = Patches::default();
    let mut verified = Vec::new();
    for i in supports {
        let lower = &bodies[i];
        let pair = PairView::new(
            [View::Tree(tree), View::Tree(broad.local(i))],
            [base.pose, lower.pose],
            Response(0),
        );
        let mask = broad.exclusion([index, i]);
        let origins = [base.pose.translation, lower.pose.translation];
        patches.pieces.clear();
        patches.vertices.clear();
        candidates(&pair, BEARING_MARGIN, |ids| {
            let leaves = [pair.sides[0].leaf(ids[0]), pair.sides[1].leaf(ids[1])];
            let relative_velocity = |local| {
                let p = base.pose.point(local);
                base.pose.rotation.conjugate() * (lower.velocity_at(p) - base.velocity_at(p))
            };
            if convex::verify_motion(
                leaves,
                pair.b_in_a,
                contact_roundoff(origins, leaves),
                &[],
                &mut verified,
                relative_velocity,
            ) == Decision::Replace
            {
                patch::exposed_motion(
                    &pair,
                    ids,
                    &verified,
                    mask.as_ref(),
                    &mut patches,
                    relative_velocity,
                );
            }
        });
        for site in &patches.vertices {
            let normal = base.pose.rotation * site.point.n_a;
            if normal.z > -WALKABLE {
                continue;
            }
            if site.point.gap > 0.
                && site.point.gap
                    > contact_roundoff(
                        origins,
                        std::array::from_fn(|i| pair.sides[i].raw(site.raw[i])),
                    )
            {
                continue;
            }
            let offset = (base.pose.translation - load) + base.pose.rotation * site.point.local[0];
            let p = load + offset;
            if offset.z < 0.
                && (lower.velocity_at(p) - base.velocity_at(p)).dot(normal)
                    <= SUPPORT_SEPARATION_SPEED
            {
                footprint.0.push(Vector::from_array(offset.to_array()));
                owners.push(i);
            }
        }
    }
    if owners.is_empty() {
        return Ok(None);
    }
    let projection = local_point_projection_on_support_map(
        &footprint,
        &mut VoronoiSimplex::new(),
        Vector::ZERO,
        true,
    )
    .point;
    let distance = |i: usize| (footprint.0[i].with_z(0.) - projection).length_squared();
    let closest = (0..owners.len())
        .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
        .unwrap();
    let pivot = projection.with_z(footprint.0[closest].z);
    Ok(Some((
        owners[closest],
        load + DVec3::from_array(pivot.to_array()),
    )))
}
