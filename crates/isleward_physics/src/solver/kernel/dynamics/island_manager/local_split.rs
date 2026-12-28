// Adapted by Isleward from Rapier b0f27467, src/dynamics/island_manager/local_split.rs (Apache-2.0, see LICENSE-RAPIER).
use super::INVALID_ISLAND;
use super::persistent::{PersistentIslands, Removal};

use crate::solver::kernel::dynamics::{
    ImpulseJointHandle, ImpulseJointSet, RigidBodyHandle, RigidBodySet,
};
use crate::solver::kernel::geometry::{ColliderSet, NarrowPhase};
use crate::solver::kernel::math::Real;
use crate::solver::kernel::utils::DotProduct;

const SEARCH_BUDGET: usize = 1024;

#[derive(Copy, Clone)]
enum IncidentLink {
    Contact(u32),
    Joint(ImpulseJointHandle),
}

#[derive(Clone, Default)]
pub(super) struct LocalSplitWorkspace {
    visited: Vec<(u32, u8)>,
    stamp: u32,
    frontier: [Vec<RigidBodyHandle>; 2],
    reached: [Vec<RigidBodyHandle>; 2],
    links: Vec<IncidentLink>,
}

struct IslandGraph<'a> {
    bodies: &'a RigidBodySet,
    colliders: &'a ColliderSet,
    narrow_phase: &'a NarrowPhase,
    impulse_joints: &'a ImpulseJointSet,
}

impl IslandGraph<'_> {
    fn island_of(&self, handle: RigidBodyHandle) -> Option<u32> {
        let id = self.bodies.get(handle)?.ids.island_id;
        (id != INVALID_ISLAND).then_some(id)
    }

    fn for_each_neighbor(
        &self,
        body: RigidBodyHandle,
        island_id: u32,
        mut f: impl FnMut(RigidBodyHandle),
    ) {
        let Some(rb) = self.bodies.get(body) else {
            return;
        };

        let mut visit = |other: RigidBodyHandle| {
            if other != body && self.island_of(other) == Some(island_id) {
                f(other);
            }
        };

        for collider in rb.colliders() {
            for (_, other_co) in self.narrow_phase.touching_edges_with(*collider) {
                if let Some(parent) = self.colliders.get(other_co).and_then(|c| c.parent()) {
                    visit(parent);
                }
            }
        }

        for (body1, body2, _, joint) in self.impulse_joints.attached_joints(body) {
            if joint.data.is_enabled() {
                visit(if body1 == body { body2 } else { body1 });
            }
        }
    }

    fn for_each_incident_link(&self, body: RigidBodyHandle, mut f: impl FnMut(IncidentLink)) {
        let Some(rb) = self.bodies.get(body) else {
            return;
        };

        for collider in rb.colliders() {
            for (edge_id, _) in self.narrow_phase.touching_edges_with(*collider) {
                f(IncidentLink::Contact(edge_id));
            }
        }

        for (_, _, handle, joint) in self.impulse_joints.attached_joints(body) {
            if joint.data.is_enabled() {
                f(IncidentLink::Joint(handle));
            }
        }
    }
}

enum Verdict {
    Connected,
    Detached(usize),
    OverBudget,
}

impl PersistentIslands {
    pub(crate) fn resolve_removals(
        &mut self,
        bodies: &mut RigidBodySet,
        colliders: &ColliderSet,
        narrow_phase: &NarrowPhase,
        impulse_joints: &ImpulseJointSet,
        length_unit: Real,
    ) {
        if self.removal_journal.is_empty() {
            return;
        }

        let journal = core::mem::take(&mut self.removal_journal);
        let mut workspace = core::mem::take(&mut self.local_split);

        for removal in &journal {
            let graph = IslandGraph {
                bodies,
                colliders,
                narrow_phase,
                impulse_joints,
            };

            // Re-derive the endpoints' islands: an earlier removal of this batch
            // may already have moved one of them out.
            let (Some(island1), Some(island2)) = (
                graph.island_of(removal.body1),
                graph.island_of(removal.body2),
            ) else {
                // An endpoint is fixed, disabled or gone: the edge provided no connectivity, so
                // losing it can't disconnect anything. (A body *removal* is different — a body can
                // be a cut vertex — and `remove_body_raw` still dirties its island eagerly.)
                continue;
            };

            if island1 != island2 {
                // Already in different islands: an earlier removal of this batch
                // detached one of them, which already accounted for this edge.
                continue;
            }

            // A sleeping island's bodies sit in an active-set sleeping chunk that
            // would not follow a split, so leave it to the global path — which
            // knows to skip sleeping islands, exactly as before.
            if self.islands[island1 as usize].sleeping {
                self.islands[island1 as usize].constraint_remove_count += 1;
                continue;
            }

            // If BOTH endpoints move above the sleep speed threshold, the removal can't be what
            // keeps a sleepy island awake: skip the search, defer to the global split —
            // churny scenes (mixers, tumblers) pay nothing, while a flickering or detaching contact on a resting pile still resolves locally. Gates on CURRENT speed (the sleep-energy farthest-point metric), not the stillness timer: a strong wake zeroes a whole island's timers, yet a still body separating (e.g. its neighbor teleported away) must split out the very step it stops touching.
            let hot = |h: crate::solver::kernel::dynamics::RigidBodyHandle| {
                graph.bodies.get(h).is_some_and(|rb| {
                    let lin_threshold = rb.activation.normalized_linear_threshold * length_unit;
                    if lin_threshold < 0.0 {
                        // Never-sleeps body: always "hot" (it keeps its island
                        // awake regardless of any split).
                        return true;
                    }
                    let sq_linvel = rb.vels.linvel.length_squared();
                    let sq_angvel = rb.vels.angvel.gdot(rb.vels.angvel);
                    let max_point_vel =
                        sq_linvel.sqrt() + sq_angvel.sqrt() * rb.mprops.max_extent();
                    max_point_vel > lin_threshold
                })
            };
            if hot(removal.body1) && hot(removal.body2) {
                self.islands[island1 as usize].constraint_remove_count += 1;
                continue;
            }

            match search(&graph, &mut workspace, island1, removal) {
                Verdict::Connected => {}
                Verdict::OverBudget => {
                    self.islands[island1 as usize].constraint_remove_count += 1;
                }
                Verdict::Detached(side) => {
                    // Collect the component's links while `bodies` is still only
                    // immutably borrowed, then relocate bodies and links together.
                    let component = core::mem::take(&mut workspace.reached[side]);
                    workspace.links.clear();
                    for body in &component {
                        graph.for_each_incident_link(*body, |link| workspace.links.push(link));
                    }
                    self.move_component_out(bodies, island1, &component, &workspace.links);
                    workspace.reached[side] = component;
                }
            }
        }

        self.local_split = workspace;
        self.removal_journal = journal;
        self.removal_journal.clear();
    }

    fn move_component_out(
        &mut self,
        bodies: &mut RigidBodySet,
        island_id: u32,
        component: &[RigidBodyHandle],
        links: &[IncidentLink],
    ) {
        let new_id = self.alloc_island();
        let sleeping = self.islands[island_id as usize].sleeping;
        {
            let island = &mut self.islands[new_id as usize];
            island.sleeping = sleeping;
            island.bodies.reserve(component.len());
            island.contact_links.reserve(links.len());
        }

        // Links first: they are found through the loc tables, which the body moves
        // below don't disturb. A link between two component bodies is enumerated
        // from both ends — the loc check makes the second visit a no-op.
        for link in links {
            match *link {
                IncidentLink::Contact(edge_id) => {
                    let Some(loc) = self.contact_link_locs.get(edge_id as usize).copied() else {
                        continue;
                    };
                    if loc.0 != island_id {
                        continue;
                    }
                    let base = &mut self.islands[island_id as usize];
                    let moved = base.contact_links.swap_remove(loc.1 as usize);
                    if let Some(swapped) = base.contact_links.get(loc.1 as usize) {
                        self.contact_link_locs[swapped.edge_id as usize] = loc;
                    }
                    let island = &mut self.islands[new_id as usize];
                    self.contact_link_locs[edge_id as usize] =
                        (new_id, island.contact_links.len() as u32);
                    island.contact_links.push(moved);
                }
                IncidentLink::Joint(key) => {
                    let Some(loc) = self.joint_link_locs.get(&key).copied() else {
                        continue;
                    };
                    if loc.0 != island_id {
                        continue;
                    }
                    let base = &mut self.islands[island_id as usize];
                    let moved = base.joint_links.swap_remove(loc.1 as usize);
                    if let Some(swapped) = base.joint_links.get(loc.1 as usize) {
                        self.joint_link_locs.insert(swapped.key, loc);
                    }
                    let island = &mut self.islands[new_id as usize];
                    self.joint_link_locs
                        .insert(key, (new_id, island.joint_links.len() as u32));
                    island.joint_links.push(moved);
                }
            }
        }

        for handle in component {
            let index = bodies[*handle].ids.island_index as usize;
            let base = &mut self.islands[island_id as usize];
            debug_assert_eq!(base.bodies[index], *handle);
            base.bodies.swap_remove(index);
            if let Some(swapped) = base.bodies.get(index).copied() {
                bodies.index_mut_internal(swapped).ids.island_index = index as u32;
            }

            let island = &mut self.islands[new_id as usize];
            let rb = bodies.index_mut_internal(*handle);
            rb.ids.island_id = new_id;
            rb.ids.island_index = island.bodies.len() as u32;
            island.bodies.push(*handle);
        }

        // The component was strictly smaller than the island it left.
        debug_assert!(!self.islands[island_id as usize].bodies.is_empty());
    }
}

fn search(
    graph: &IslandGraph,
    workspace: &mut LocalSplitWorkspace,
    island_id: u32,
    removal: &Removal,
) -> Verdict {
    workspace.stamp = workspace.stamp.wrapping_add(1);
    if workspace.stamp == 0 {
        // Wrapped: a zeroed (never-visited) entry would alias stamp 0.
        workspace.visited.clear();
        workspace.stamp = 1;
    }
    let stamp = workspace.stamp;

    for side in 0..2 {
        workspace.frontier[side].clear();
        workspace.reached[side].clear();
    }
    for (side, seed) in [removal.body1, removal.body2].into_iter().enumerate() {
        mark(workspace, seed, stamp, side as u8);
        workspace.frontier[side].push(seed);
        workspace.reached[side].push(seed);
    }

    let mut expansions = 0;
    loop {
        for side in 0..2 {
            let Some(body) = workspace.frontier[side].pop() else {
                // This side ran out of frontier without ever reaching the other
                // seed: it is a detached component — and, having advanced in
                // lockstep, the smaller of the two pieces.
                return Verdict::Detached(side);
            };

            let mut met = false;
            graph.for_each_neighbor(body, island_id, |neighbor| {
                let (index, _) = neighbor.into_raw_parts();
                match workspace.visited.get(index as usize) {
                    Some(&(s, seen_side)) if s == stamp => {
                        // Reaching a body the *other* search already owns means the
                        // two endpoints are still connected through it.
                        met |= seen_side != side as u8;
                    }
                    _ => {
                        mark(workspace, neighbor, stamp, side as u8);
                        workspace.frontier[side].push(neighbor);
                        workspace.reached[side].push(neighbor);
                    }
                }
            });
            if met {
                return Verdict::Connected;
            }

            expansions += 1;
            if expansions >= SEARCH_BUDGET {
                return Verdict::OverBudget;
            }
        }
    }
}

#[inline]
fn mark(workspace: &mut LocalSplitWorkspace, handle: RigidBodyHandle, stamp: u32, side: u8) {
    let (index, _) = handle.into_raw_parts();
    if workspace.visited.len() <= index as usize {
        workspace.visited.resize(index as usize + 1, (0, 0));
    }
    workspace.visited[index as usize] = (stamp, side);
}
