use super::{INERTIA_DET_MIN, SUPPORT_SEPARATION_SPEED, WALKABLE};
use crate::{
    Body, Mass, Pose,
    broad_phase::BroadPhase,
    solver::{leaf, pose},
};
use glam::{DMat3, DVec3};
use rapier3d_f64::parry::{
    math::Vector,
    query::{
        ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher, gjk::VoronoiSimplex,
        point::local_point_projection_on_support_map,
    },
    shape::SupportMap,
    utils::point_cloud_support_point,
};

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

// 只估计脚下施力点的退让，实际反冲由 Rapier 从顶层传递。
pub(super) fn reaction(
    broad: &BroadPhase,
    bodies: &[Body],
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
    bodies: &[Body],
    index: usize,
    load: DVec3,
    visited: &[usize],
) -> Result<Option<(usize, DVec3)>, String> {
    let base = &bodies[index];
    let tree = broad.local(index);
    let Some(bounds) = tree.bounds() else {
        return Ok(None);
    };
    let mut candidates = Vec::new();
    broad.any(bounds.world(base.pose).expanded(BEARING_MARGIN), |i| {
        if !visited.contains(&i) {
            candidates.push(i);
        }
        false
    });
    candidates.sort_unstable_by_key(|&i| bodies[i].id);
    let mut footprint = Footprint::default();
    let mut owners = Vec::new();
    let mut pairs = Vec::new();
    let frame = pose(Pose {
        translation: base.pose.translation - load,
        ..base.pose
    });
    for i in candidates {
        let lower = &bodies[i];
        let relative = pose(Pose {
            translation: base.pose.local(lower.pose.translation),
            rotation: base.pose.rotation.conjugate() * lower.pose.rotation,
        });
        broad.support_pairs(bodies, [index, i], BEARING_MARGIN, &mut pairs);
        for pair in &pairs {
            let (pa, a) = leaf(&tree.surface().colliders()[pair.ca])?;
            let (pb, b) = leaf(&broad.local(i).surface().colliders()[pair.cb])?;
            let mut patch = ContactManifold::<(), ()>::new();
            DefaultQueryDispatcher
                .contact_manifold_convex_convex(
                    &(pa.inverse() * relative * pb),
                    a.as_ref(),
                    b.as_ref(),
                    None,
                    None,
                    BEARING_MARGIN,
                    &mut patch,
                )
                .map_err(|_| "unsupported bearing shape pair")?;
            let local = frame * pa;
            if (local.rotation * patch.local_n1).z > -WALKABLE {
                continue;
            }
            for c in patch.points {
                let offset = local * c.local_p1;
                let p = load + DVec3::from_array(offset.to_array());
                if offset.z < 0.
                    && c.dist <= BEARING_MARGIN
                    && base.velocity_at(p).z - lower.velocity_at(p).z <= SUPPORT_SEPARATION_SPEED
                {
                    footprint.0.push(offset);
                    owners.push(i);
                }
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
