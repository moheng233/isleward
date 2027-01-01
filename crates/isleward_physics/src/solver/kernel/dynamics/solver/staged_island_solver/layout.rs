use super::{
    ChunkSegment, GroupLayout, JointGraphEdge, JointIndex, ManifoldStore,
    ParallelInteractionGroups, SIMD_WIDTH, chunk_at,
};
use crate::solver::{
    kernel::dynamics::{RigidBodySet, solver::solver_contact_graph::NUM_SOLVER_COLORS},
    layout::{ColoredConstraint, ConstraintKind, LAYOUT_LIMIT, SolverLayout},
    simulation::vec3,
};
use std::collections::BTreeSet;

fn assigned(color: u8) -> Option<u8> {
    ((color as usize) < NUM_SOLVER_COLORS - 1).then_some(color)
}

impl SolverLayout<u64> {
    fn full(&mut self) -> bool {
        let full = self.constraints.len() >= LAYOUT_LIMIT;
        self.truncated |= full;
        full
    }

    pub(super) fn record_joints(
        &mut self,
        bodies: &RigidBodySet,
        joints: &[JointGraphEdge],
        colors: &ParallelInteractionGroups,
        lanes: &[[JointIndex; SIMD_WIDTH]],
    ) {
        // SIMD 尾块用真实关节重复填充，按着色表枚举才能保证每个关节只出现一次。
        let parallel: BTreeSet<_> = lanes.iter().flatten().copied().collect();
        for group in 0..colors.num_groups() {
            let color = assigned(colors.group_color(group));
            for &index in colors.group(group) {
                if self.full() {
                    return;
                }
                let joint = &joints[index].weight;
                let a = &bodies[joint.body1];
                let b = &bodies[joint.body2];
                let anchor = a.position() * joint.data.local_frame1;
                self.constraints.push(ColoredConstraint {
                    bodies: [a.id, b.id],
                    point: vec3(anchor.translation),
                    kind: ConstraintKind::Joint,
                    color,
                    parallel_batch: parallel.contains(&index),
                });
            }
        }
    }

    pub(super) fn record_contacts(
        &mut self,
        bodies: &RigidBodySet,
        store: &ManifoldStore,
        groups: &[GroupLayout],
        segments: &[ChunkSegment],
    ) {
        for group in groups {
            for chunk in group.chunks.clone() {
                for id in chunk_at(segments, chunk) {
                    if id.is_padding() {
                        continue;
                    }
                    let manifold = store.get(id);
                    let data = &manifold.data;
                    let (Some(a), Some(b)) = (data.rigid_body1, data.rigid_body2) else {
                        continue;
                    };
                    if data.solver_contacts.is_empty() {
                        continue;
                    }
                    if self.full() {
                        return;
                    }
                    let (a, b) = (&bodies[a], &bodies[b]);
                    let mut center = glam::DVec3::ZERO;
                    for row in &data.solver_contacts {
                        let p = &manifold.points[row.contact_indices()[0] as usize].data;
                        center += vec3(if data.relative_dominance > 0 {
                            b.center_of_mass() + p.solver_dp2
                        } else {
                            a.center_of_mass() + p.solver_dp1
                        });
                    }
                    self.constraints.push(ColoredConstraint {
                        bodies: [a.id, b.id],
                        point: center / data.solver_contacts.len() as f64,
                        kind: ConstraintKind::Contact,
                        color: assigned(data.solver_color),
                        parallel_batch: !group.overflow.contains(&chunk),
                    });
                }
            }
        }
    }
}
