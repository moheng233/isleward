use super::{HEIGHT, RADIUS};
use crate::{
    Collider, Pose,
    broad_phase::{Aabb, LocalTree},
    geometry::distance::{Convex, FACE_ROUNDOFF_M, Nearest},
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
    let leaves = tree.colliders();
    let hit = local_contact(feet, pose, &leaves[index], margin)?;
    if leaves.len() > 1 && hit.depth < RADIUS {
        let p = hit.point;
        let query = Aabb { min: p, max: p }.expanded(FACE_ROUNDOFF_M);
        // 若同点邻片存在正向支撑，沿凸片内线段就能缩短轴距；该棱不是并集的局部最近点。
        if tree.any(query, |j| j != index && occludes(&leaves[j], p, hit.normal)) {
            return None;
        }
    }
    Some(hit.world(pose))
}

fn occludes(c: &Collider, p: DVec3, n: DVec3) -> bool {
    if let Some(h) = &c.hull {
        return h.vertices.iter().any(|v| (*v - p).dot(n) > FACE_ROUNDOFF_M)
            && h.normals.iter().all(|&axis| {
                h.vertices
                    .iter()
                    .any(|v| (p - *v).dot(axis) <= FACE_ROUNDOFF_M)
            });
    }
    let far = DVec3::select(n.cmpgt(DVec3::ZERO), c.max, c.min);
    (p - p.clamp(c.min, c.max)).abs().max_element() <= FACE_ROUNDOFF_M
        && (far - p).dot(n) > FACE_ROUNDOFF_M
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
