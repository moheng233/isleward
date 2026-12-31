use super::{
    ImpulseJointSet, JointIndex, NarrowPhase, RigidBodyHandle, RigidBodySet, SolverContactGraph,
    passive, touching,
};
use crate::solver::kernel::dynamics::solver::solver_contact_graph::{ContactRef, GraphPos};

#[derive(Default)]
pub(crate) struct ConstraintUpdate {
    pub graph: SolverContactGraph,
    pub joints: Vec<JointIndex>,
    inputs: Vec<u32>,
    outputs: usize,
    seen: Vec<bool>,
    contacts: Vec<(GraphPos, ContactRef)>,
}

impl ConstraintUpdate {
    pub fn inputs(&self) -> &[u32] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[u32] {
        &self.inputs[..self.outputs]
    }

    fn visit(&mut self, slot: u32) {
        if slot != u32::MAX && !self.seen[slot as usize] {
            self.seen[slot as usize] = true;
            self.inputs.push(slot);
        }
    }

    pub fn refresh(
        &mut self,
        roots: &[RigidBodyHandle],
        active: &[RigidBodyHandle],
        bodies: &mut RigidBodySet,
        narrow: &NarrowPhase,
        joints: &ImpulseJointSet,
        enabled: &[JointIndex],
    ) {
        for slot in self.inputs.drain(..) {
            self.seen[slot as usize] = false;
        }
        self.seen.resize(active.len(), false);
        self.contacts.clear();
        self.joints.clear();
        for &h in roots {
            let slot = bodies[h].ids.active_set_id;
            assert_eq!(
                active.get(slot as usize),
                Some(&h),
                "impact island not awake"
            );
            self.visit(slot);
        }
        let mut cursor = 0;
        while let Some(&slot) = self.inputs.get(cursor) {
            cursor += 1;
            let h = active[slot as usize];
            if !bodies[h].is_dynamic() {
                continue;
            }
            for &co in bodies[h].colliders() {
                for (edge, _) in narrow.touching_edges_with(co) {
                    let pair = narrow.contact_pair_at(edge).expect("live contact edge");
                    for (i, m) in pair.solver_manifolds().iter().enumerate() {
                        let ids = m.data.solver_body_ids;
                        let pos = m.data.graph_pos;
                        if !pos.is_some() || !touching(m) || !ids.contains(&slot) {
                            continue;
                        }
                        for other in ids {
                            self.visit(other);
                        }
                        self.contacts.push((
                            pos,
                            ContactRef {
                                edge,
                                manifold: i as u32,
                            },
                        ));
                    }
                }
            }
            if !enabled.is_empty() {
                for (index, joint) in joints.attached_rows(h) {
                    if passive(joint) && enabled.binary_search(&index).is_ok() {
                        for other in joint.solver_body_ids {
                            self.visit(other);
                        }
                        self.joints.push(index);
                    }
                }
            }
        }
        // 求解顺序必须与持久图一致，不能依赖相邻边的插入顺序。
        self.contacts
            .sort_unstable_by_key(|(p, _)| (p.bucket(), p.local()));
        self.contacts.dedup_by_key(|(p, _)| *p);
        self.graph.refill(&self.contacts);
        self.joints.sort_unstable();
        self.joints.dedup();
        self.inputs
            .sort_unstable_by_key(|&slot| (!bodies[active[slot as usize]].is_dynamic(), slot));
        self.outputs = self
            .inputs
            .partition_point(|&slot| bodies[active[slot as usize]].is_dynamic());
        for &(_, id) in &self.contacts {
            let pair = narrow.contact_pair_at(id.edge).unwrap();
            let m = &pair.solver_manifolds()[id.manifold as usize];
            if m.data.restitution != 0. {
                for slot in m.data.solver_body_ids {
                    if slot != u32::MAX && bodies[active[slot as usize]].is_dynamic() {
                        bodies
                            .index_mut_internal(active[slot as usize])
                            .drift_excluded = true;
                    }
                }
            }
        }
    }
}
