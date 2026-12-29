use super::{
    CONTACT_MARGIN, HEIGHT, RADIUS, SUPPORT_GAP, SUPPORT_SEPARATION_SPEED, Support, WALKABLE,
    capsule,
};
use crate::{
    BodyGeometry, BodyOf, Collider, Pose,
    broad_phase::LocalTree,
    geometry::{
        boundary::{Raw, View},
        distance::{Convex, Nearest},
        patch::visible,
    },
};
use glam::DVec3;

#[derive(Clone, Copy)]
pub(super) struct Contact {
    pub normal: DVec3,
    pub depth: f64,
    pub point: DVec3,
}

impl Contact {
    fn world(self, pose: Pose) -> Self {
        Self {
            normal: pose.rotation * self.normal,
            point: pose.point(self.point),
            ..self
        }
    }
}

pub(super) fn surface_contact(
    feet: DVec3,
    pose: Pose,
    tree: &LocalTree,
    index: usize,
    margin: f64,
) -> Option<Contact> {
    let side = View::Tree(tree);
    let raw = Raw(index);
    let hit = local_contact(feet, pose, side.raw(raw), margin)?;
    visible(&side, raw, hit.point, hit.normal).then(|| hit.world(pose))
}

pub(super) fn support_contact(
    feet: DVec3,
    velocity: DVec3,
    body: &BodyOf<impl BodyGeometry>,
    tree: &LocalTree,
    previous: Support,
) -> Option<Support> {
    if previous.body != body.id {
        return None;
    }
    let view = View::Tree(tree);
    let pose = body.pose;
    let mut best: Option<(Contact, bool)> = None;
    view.visit_raw(capsule(feet, pose, SUPPORT_GAP), |raw, leaf| {
        let Some(hit) = local_contact(feet, pose, leaf, SUPPORT_GAP) else {
            return false;
        };
        let normal = pose.rotation * hit.normal;
        if normal.z < WALKABLE
            || (velocity - body.velocity_at(pose.point(hit.point))).dot(normal)
                > SUPPORT_SEPARATION_SPEED
            || !visible(&view, raw, hit.point, hit.normal)
        {
            return false;
        }
        let same = hit.point.abs_diff_eq(previous.point, CONTACT_MARGIN)
            && hit.normal.abs_diff_eq(previous.normal, CONTACT_MARGIN)
            && visible(&view, raw, previous.point, previous.normal);
        if !same && hit.depth < -CONTACT_MARGIN {
            return false;
        }
        if best.is_none_or(|(old, kept)| {
            hit.depth > old.depth || (hit.depth == old.depth && same && !kept)
        }) {
            best = Some((hit, same));
        }
        false
    });
    best.map(|(hit, _)| Support {
        body: body.id,
        point: hit.point,
        normal: hit.normal,
    })
}

pub(super) fn contact(
    feet: DVec3,
    pose: Pose,
    collider: &Collider,
    margin: f64,
) -> Option<Contact> {
    local_contact(feet, pose, collider, margin).map(|hit| hit.world(pose))
}

fn local_contact(feet: DVec3, pose: Pose, collider: &Collider, margin: f64) -> Option<Contact> {
    let foot = pose.local(feet);
    let up = pose.rotation.conjugate() * DVec3::Z;
    let a = foot + up * RADIUS;
    let b = foot + up * (HEIGHT - RADIUS);
    let reach = RADIUS + margin;
    if (a.min(b) - reach).cmpgt(collider.max).any() || (a.max(b) + reach).cmplt(collider.min).any()
    {
        return None;
    }
    if collider.hull.is_none() && up == DVec3::Z {
        let p = a.with_z(a.z.max(collider.min.z).min(b.z));
        let q = p.clamp(collider.min, collider.max);
        if p != q {
            return from_points(p, q, reach);
        }
    }
    match Convex::new(collider).nearest(a, b) {
        Nearest::Exterior(p, q) => from_points(p, q, reach),
        Nearest::Interior {
            normal,
            point,
            depth,
        } => Some(Contact {
            normal,
            point,
            depth: RADIUS + depth,
        }),
    }
}

fn from_points(p: DVec3, q: DVec3, reach: f64) -> Option<Contact> {
    let v = p - q;
    let distance = v.length();
    if distance > reach || distance == 0. {
        return None;
    }
    Some(Contact {
        normal: v / distance,
        point: q,
        depth: RADIUS - distance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Mass};
    use std::sync::Arc;

    #[test]
    fn replacement_support_reanchors_and_uses_the_velocity_of_the_new_point() {
        let mut body = Body {
            id: 7,
            pose: Pose::IDENTITY,
            linear: DVec3::ZERO,
            angular: DVec3::Y,
            mass: Mass::default(),
            colliders: Arc::from([Collider::cuboid(
                DVec3::new(0.5, -1., -0.1),
                DVec3::new(1.5, 1., 0.),
            )]),
            prescribed: true,
            sleeping: false,
            gravity: DVec3::ZERO,
        };
        let tree = LocalTree::new(body.colliders.clone());
        let old = Support {
            body: body.id,
            point: -DVec3::X,
            normal: DVec3::Z,
        };
        let feet = DVec3::X;
        assert!(support_contact(feet, DVec3::ZERO, &body, &tree, old).is_none());
        body.angular = -body.angular;
        let current = support_contact(feet, DVec3::ZERO, &body, &tree, old).unwrap();
        assert_eq!(current.point, feet);
        assert_eq!(current.normal, DVec3::Z);
        assert!(
            support_contact(
                feet + DVec3::Z * (SUPPORT_GAP * 0.5),
                DVec3::ZERO,
                &body,
                &tree,
                old
            )
            .is_none()
        );
    }
}
