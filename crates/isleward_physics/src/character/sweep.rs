use super::{
    CONTACT_MARGIN, Character, Contact, HEIGHT, MAX_TRAVEL, RADIUS, SKIN, contact, surface_contact,
};
use crate::{
    BodyGeometry, BodyOf, Pose,
    broad_phase::{Aabb, BroadPhase},
    geometry::boundary::Raw,
};
use glam::DVec3;

pub(super) fn capsule(feet: DVec3, pose: Pose, margin: f64) -> Aabb {
    let foot = pose.local(feet);
    let up = pose.rotation.conjugate() * DVec3::Z;
    let a = foot + up * RADIUS;
    let b = foot + up * (HEIGHT - RADIUS);
    Aabb {
        min: a.min(b),
        max: a.max(b),
    }
    .expanded(RADIUS + margin)
}

fn world(feet: DVec3) -> Aabb {
    capsule(feet, Pose::IDENTITY, CONTACT_MARGIN)
}

pub(super) struct Sweep<'a> {
    pub broad: &'a mut BroadPhase,
    pub dt: f64,
    pub nearby: Vec<usize>,
    pub shapes: Vec<usize>,
}

impl<'a> Sweep<'a> {
    pub fn new(broad: &'a mut BroadPhase, dt: f64) -> Self {
        Self {
            broad,
            dt,
            nearby: Vec::new(),
            shapes: Vec::new(),
        }
    }

    pub fn bodies(&mut self, feet: DVec3, start: usize) {
        self.nearby.clear();
        self.broad.any(world(feet), |i| {
            if i >= start {
                self.nearby.push(i);
            }
            false
        });
        self.nearby.sort_unstable_by(|a, b| b.cmp(a));
    }

    pub fn leaves(&mut self, feet: DVec3, i: usize, pose: Pose, start: usize) {
        let query = capsule(feet, pose, CONTACT_MARGIN);
        self.broad.local(i).ordered(query, start, &mut self.shapes);
    }

    pub fn contacts<G: BodyGeometry>(
        &mut self,
        player: &mut Character,
        bodies: &mut [BodyOf<G>],
        t: Option<f64>,
        mut visit: impl FnMut(&mut Character, usize, &mut BodyOf<G>, Pose, Contact),
    ) -> f64 {
        let mut deepest = 0.0_f64;
        self.bodies(player.feet, 0);
        while let Some(i) = self.nearby.pop() {
            let body = &mut bodies[i];
            let start = player.feet;
            let before = (body.linear, body.angular);
            // 原遍历每个体只预测一次；冲量影响后续轮次，不重算本轮同体剩余叶的位姿。
            let pose = t.map_or(body.pose, |t| {
                body.project(body.linear_after_gravity(self.dt), t)
            });
            self.leaves(start, i, pose, 0);
            while let Some(ci) = self.shapes.pop() {
                let Some(hit) =
                    surface_contact(player.feet, pose, self.broad.local(i), ci, CONTACT_MARGIN)
                else {
                    continue;
                };
                if hit.depth > 0. {
                    player.feet += hit.normal * (hit.depth + SKIN);
                    deepest = deepest.max(hit.depth);
                    self.leaves(player.feet, i, pose, ci + 1);
                }
                visit(player, i, body, pose, hit);
            }
            if before != (body.linear, body.angular) {
                self.broad.repredict(i, body, self.dt);
            }
            if player.feet != start {
                self.bodies(player.feet, i + 1);
            }
        }
        deepest
    }

    pub fn path_clear(
        &self,
        a: DVec3,
        b: DVec3,
        bodies: &[BodyOf<impl BodyGeometry>],
        t: f64,
    ) -> bool {
        let n = ((b - a).length() / MAX_TRAVEL).ceil().max(1.0) as usize;
        !self.broad.any(world(a).union(world(b)), |i| {
            let body = &bodies[i];
            let pose = body.project(body.linear_after_gravity(self.dt), t);
            let query = capsule(a, pose, CONTACT_MARGIN).union(capsule(b, pose, CONTACT_MARGIN));
            self.broad.local(i).any(query, |ci| {
                (1..=n).any(|k| {
                    let feet = a.lerp(b, k as f64 / n as f64);
                    contact(feet, pose, body.colliders.raw(Raw(ci)), 0.)
                        .is_some_and(|hit| hit.depth > SKIN)
                })
            })
        })
    }
}
