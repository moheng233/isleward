// Adapted by Isleward from Rapier b0f27467, src/dynamics/island_manager/persistent.rs (Apache-2.0, see LICENSE-RAPIER).
use super::global_split::SplitWorkspace;

use crate::solver::kernel::dynamics::{RigidBodyHandle, RigidBodySet};
use parry3d_f64::utils::VecMap;
use parry3d_f64::utils::hashmap::HashMap;

use crate::solver::kernel::dynamics::joint::ImpulseJointHandle;

#[derive(Copy, Clone, Debug)]
pub(crate) enum ImpulseJointIslandEvent {
    Link {
        handle: ImpulseJointHandle,
        body1: RigidBodyHandle,
        body2: RigidBodyHandle,
    },
    Unlink {
        handle: ImpulseJointHandle,
    },
}

pub(crate) const INVALID_ISLAND: u32 = u32::MAX;

pub(super) const SPLIT_RETRY_COOLDOWN: u32 = 16;
pub(crate) const INVALID_LOC: (u32, u32) = (u32::MAX, u32::MAX);

#[derive(Copy, Clone, Debug)]
pub(crate) struct ContactLink {
    pub edge_id: u32,
    pub body1: RigidBodyHandle,
    pub body2: RigidBodyHandle,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct JointLink {
    pub key: ImpulseJointHandle,
    pub body1: RigidBodyHandle,
    pub body2: RigidBodyHandle,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PersistentIsland {
    pub bodies: Vec<RigidBodyHandle>,
    pub contact_links: Vec<ContactLink>,
    pub joint_links: Vec<JointLink>,
    pub constraint_remove_count: u32,
    pub split_denied_until: u32,
    pub sleeping: bool,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct Removal {
    pub body1: RigidBodyHandle,
    pub body2: RigidBodyHandle,
}

#[derive(Clone, Default)]
pub(crate) struct PersistentIslands {
    pub(crate) islands: VecMap<PersistentIsland>,
    free_islands: Vec<u32>,
    pub(super) contact_link_locs: Vec<(u32, u32)>,

    pub(super) joint_link_locs: HashMap<ImpulseJointHandle, (u32, u32)>,
    pub(super) removal_journal: Vec<Removal>,

    pub(super) local_split: super::local_split::LocalSplitWorkspace,
    pub(super) split_island: Option<u32>,

    pub(super) split_workspace: SplitWorkspace,

    sleep_scan: Vec<(u32, bool)>,

    sleep_scan_touched: Vec<u32>,
    pub(super) sleep_scan_stamp: u32,
    pub(crate) bootstrapped: bool,
}

impl PersistentIslands {
    #[inline]
    pub fn split_allowed(&self, island_id: u32) -> bool {
        self.islands.get(island_id as usize).is_some_and(|island| {
            island.constraint_remove_count > 0 && self.sleep_scan_stamp >= island.split_denied_until
        })
    }

    #[cfg(debug_assertions)]
    #[inline]
    pub fn contact_link_loc(&self, edge_id: u32) -> Option<(u32, u32)> {
        self.contact_link_locs
            .get(edge_id as usize)
            .copied()
            .filter(|loc| *loc != INVALID_LOC)
    }

    pub(super) fn alloc_island(&mut self) -> u32 {
        let id = self
            .free_islands
            .pop()
            .unwrap_or_else(|| self.islands.len() as u32);
        self.islands
            .insert(id as usize, PersistentIsland::default());
        id
    }

    fn free_island(&mut self, id: u32) {
        let island = self.islands.remove(id as usize);
        debug_assert!(island.is_some_and(|i| i.bodies.is_empty()));
        if self.split_island == Some(id) {
            self.split_island = None;
        }
        self.free_islands.push(id);
    }

    pub fn ensure_body(&mut self, bodies: &mut RigidBodySet, handle: RigidBodyHandle) {
        let Some(rb) = bodies.get_mut_internal(handle) else {
            return;
        };
        if rb.is_fixed() || !rb.is_enabled() || rb.ids.island_id != INVALID_ISLAND {
            return;
        }
        let id = self.alloc_island();
        let island = &mut self.islands[id as usize];
        rb.ids.island_id = id;
        rb.ids.island_index = 0;
        island.bodies.push(handle);
        island.sleeping = rb.activation.sleeping;
    }

    pub fn remove_body(&mut self, bodies: &mut RigidBodySet, handle: RigidBodyHandle) {
        let Some(rb) = bodies.get_mut_internal(handle) else {
            return;
        };
        let island_id = rb.ids.island_id;
        let island_index = rb.ids.island_index;
        rb.ids.island_id = INVALID_ISLAND;
        rb.ids.island_index = u32::MAX;
        self.remove_body_raw(bodies, island_id, island_index);
    }

    pub fn remove_body_raw(
        &mut self,
        bodies: &mut RigidBodySet,
        island_id: u32,
        island_index: u32,
    ) {
        if island_id == INVALID_ISLAND || self.islands.get(island_id as usize).is_none() {
            return;
        }
        let index = island_index as usize;

        let island = &mut self.islands[island_id as usize];
        island.bodies.swap_remove(index);
        // Losing a body can split the island exactly like losing a constraint.
        island.constraint_remove_count += 1;
        if let Some(moved) = island.bodies.get(index).copied() {
            bodies.index_mut_internal(moved).ids.island_index = index as u32;
        }

        if island.bodies.is_empty() {
            // Any leftover links reference dead/fixed bodies only: drop them.
            for link in core::mem::take(&mut island.contact_links) {
                self.contact_link_locs[link.edge_id as usize] = INVALID_LOC;
            }
            for link in core::mem::take(&mut self.islands[island_id as usize].joint_links) {
                crate::solver::kernel::utils::hashmap_remove(&mut self.joint_link_locs, &link.key);
            }
            self.free_island(island_id);
        }
    }

    pub fn link_contact(
        &mut self,
        bodies: &mut RigidBodySet,
        edge_id: u32,
        h1: Option<RigidBodyHandle>,
        h2: Option<RigidBodyHandle>,
    ) {
        if self.contact_link_locs.len() <= edge_id as usize {
            self.contact_link_locs
                .resize(edge_id as usize + 1, INVALID_LOC);
        }
        if self.contact_link_locs[edge_id as usize] != INVALID_LOC {
            return;
        }

        let island_of = |bodies: &RigidBodySet, h: Option<RigidBodyHandle>| {
            h.and_then(|h| bodies.get(h))
                .map(|rb| rb.ids.island_id)
                .filter(|id| *id != INVALID_ISLAND)
        };
        let island1 = island_of(bodies, h1);
        let island2 = island_of(bodies, h2);

        let target = match (island1, island2) {
            (Some(a), Some(b)) => self.merge_islands(bodies, a, b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return,
        };

        let island = &mut self.islands[target as usize];
        let index = island.contact_links.len() as u32;
        island.contact_links.push(ContactLink {
            edge_id,
            body1: h1.unwrap_or(RigidBodyHandle::invalid()),
            body2: h2.unwrap_or(RigidBodyHandle::invalid()),
        });
        self.contact_link_locs[edge_id as usize] = (target, index);
    }

    pub fn unlink_contact(&mut self, edge_id: u32) {
        let Some(loc) = self.contact_link_locs.get(edge_id as usize).copied() else {
            return;
        };
        if loc == INVALID_LOC {
            return;
        }
        self.contact_link_locs[edge_id as usize] = INVALID_LOC;
        let island = &mut self.islands[loc.0 as usize];
        let link = island.contact_links.swap_remove(loc.1 as usize);
        if let Some(moved) = island.contact_links.get(loc.1 as usize) {
            self.contact_link_locs[moved.edge_id as usize] = loc;
        }
        self.journal_removal(link.body1, link.body2);
    }

    pub fn contact_edge_removed(&mut self, removed_edge_id: u32, last_edge_id: u32) {
        let n = self.contact_link_locs.len() as u32;
        if removed_edge_id >= n {
            return;
        }
        debug_assert_eq!(
            self.contact_link_locs[removed_edge_id as usize], INVALID_LOC,
            "removed contact edge still linked"
        );
        if n == last_edge_id + 1 {
            // Fully tracked: mirror the swap-remove.
            self.contact_link_locs.swap_remove(removed_edge_id as usize);
            if removed_edge_id != last_edge_id {
                let moved = self.contact_link_locs[removed_edge_id as usize];
                if moved != INVALID_LOC {
                    self.islands[moved.0 as usize].contact_links[moved.1 as usize].edge_id =
                        removed_edge_id;
                }
            }
        }
        // Else: the moved edge was untracked (implicitly unlinked) and the
        // removed slot is already `INVALID_LOC` — nothing to do.
    }

    pub fn link_joint(
        &mut self,
        bodies: &mut RigidBodySet,
        key: ImpulseJointHandle,
        h1: RigidBodyHandle,
        h2: RigidBodyHandle,
    ) {
        if self.joint_link_locs.contains_key(&key) {
            return;
        }
        let island_of = |bodies: &RigidBodySet, h: RigidBodyHandle| {
            bodies
                .get(h)
                .map(|rb| rb.ids.island_id)
                .filter(|id| *id != INVALID_ISLAND)
        };
        let target = match (island_of(bodies, h1), island_of(bodies, h2)) {
            (Some(a), Some(b)) => self.merge_islands(bodies, a, b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return,
        };
        let island = &mut self.islands[target as usize];
        let index = island.joint_links.len() as u32;
        island.joint_links.push(JointLink {
            key,
            body1: h1,
            body2: h2,
        });
        self.joint_link_locs.insert(key, (target, index));
    }

    pub fn unlink_joint(&mut self, key: ImpulseJointHandle) {
        let Some(loc) =
            crate::solver::kernel::utils::hashmap_remove(&mut self.joint_link_locs, &key)
        else {
            return;
        };
        let island = &mut self.islands[loc.0 as usize];
        let link = island.joint_links.swap_remove(loc.1 as usize);
        if let Some(moved) = island.joint_links.get(loc.1 as usize) {
            self.joint_link_locs.insert(moved.key, loc);
        }
        self.journal_removal(link.body1, link.body2);
    }

    fn journal_removal(&mut self, body1: RigidBodyHandle, body2: RigidBodyHandle) {
        if body1 == body2 {
            // Self-loop (two colliders of the *same* body): never provided connectivity, so losing
            // it can't disconnect anything — and it would fool the local search (both endpoints
            // seed the same body).
            return;
        }
        self.removal_journal.push(Removal { body1, body2 });
    }

    fn merge_islands(&mut self, bodies: &mut RigidBodySet, a: u32, b: u32) -> u32 {
        if a == b {
            return a;
        }
        let (big, small) =
            if self.islands[a as usize].bodies.len() >= self.islands[b as usize].bodies.len() {
                (a, b)
            } else {
                (b, a)
            };

        let mut small_island =
            core::mem::take(self.islands.get_mut(small as usize).unwrap_or_else(|| {
                unreachable!();
            }));
        let big_island = &mut self.islands[big as usize];

        for handle in &small_island.bodies {
            if let Some(rb) = bodies.get_mut_internal(*handle) {
                rb.ids.island_id = big;
                rb.ids.island_index = big_island.bodies.len() as u32;
            }
            big_island.bodies.push(*handle);
        }
        for link in small_island.contact_links.drain(..) {
            self.contact_link_locs[link.edge_id as usize] =
                (big, big_island.contact_links.len() as u32);
            big_island.contact_links.push(link);
        }
        for link in small_island.joint_links.drain(..) {
            self.joint_link_locs
                .insert(link.key, (big, big_island.joint_links.len() as u32));
            big_island.joint_links.push(link);
        }
        big_island.constraint_remove_count += small_island.constraint_remove_count;
        big_island.sleeping &= small_island.sleeping;
        self.free_island(small);
        big
    }

    pub fn begin_sleep_scan(&mut self) {
        self.sleep_scan_stamp = self.sleep_scan_stamp.wrapping_add(1);
        // Island ids can exceed `islands.len()` (entry count): the id space is
        // `len + free` (every hole is in the free list).
        let id_space = self.islands.len() + self.free_islands.len();
        if self.sleep_scan.len() < id_space {
            self.sleep_scan.resize(id_space, (0, false));
        }
        self.sleep_scan_touched.clear();
    }

    #[inline]
    pub fn observe_body_for_sleep(&mut self, island_id: u32, eligible: bool) {
        let slot = &mut self.sleep_scan[island_id as usize];
        if slot.0 != self.sleep_scan_stamp {
            *slot = (self.sleep_scan_stamp, eligible);
            self.sleep_scan_touched.push(island_id);
        } else {
            slot.1 &= eligible;
        }
    }

    pub fn finish_sleep_scan(&mut self) -> Vec<u32> {
        let mut sleepable = Vec::new();
        for id in self.sleep_scan_touched.drain(..) {
            if !self.sleep_scan[id as usize].1 {
                continue;
            }
            let Some(island) = self.islands.get(id as usize) else {
                continue;
            };
            if island.sleeping {
                continue;
            }
            if island.constraint_remove_count > 0 && island.bodies.len() > 1 {
                continue;
            }
            sleepable.push(id);
        }
        sleepable
    }

    pub fn mark_island_sleeping(&mut self, island_id: u32) {
        self.islands[island_id as usize].sleeping = true;
        self.clear_pending_split_of(island_id);
    }

    pub fn apply_impulse_joint_event(
        &mut self,
        bodies: &mut RigidBodySet,
        event: ImpulseJointIslandEvent,
    ) {
        match event {
            ImpulseJointIslandEvent::Link {
                handle,
                body1,
                body2,
            } => self.link_joint(bodies, handle, body1, body2),
            ImpulseJointIslandEvent::Unlink { handle } => self.unlink_joint(handle),
        }
    }

    pub fn bootstrap(
        &mut self,
        bodies: &mut RigidBodySet,
        touching_pairs: impl Iterator<Item = (u32, Option<RigidBodyHandle>, Option<RigidBodyHandle>)>,
        impulse_joints: &crate::solver::kernel::dynamics::ImpulseJointSet,
    ) -> Vec<RigidBodyHandle> {
        self.islands = VecMap::default();
        self.free_islands.clear();
        self.contact_link_locs.clear();
        self.joint_link_locs.clear();
        self.split_island = None;
        // The rebuild below re-derives the components from scratch, which
        // subsumes anything the journal was going to answer.
        self.removal_journal.clear();

        let handles: Vec<RigidBodyHandle> = bodies.iter().map(|(h, _)| h).collect();
        for handle in handles {
            let rb = bodies.index_mut_internal(handle);
            rb.ids.island_id = INVALID_ISLAND;
            rb.ids.island_index = u32::MAX;
            self.ensure_body(bodies, handle);
        }

        for (edge_id, h1, h2) in touching_pairs {
            self.link_contact(bodies, edge_id, h1, h2);
        }

        for (handle, joint) in impulse_joints.iter() {
            if joint.data.is_enabled() {
                self.link_joint(bodies, handle, joint.body1, joint.body2);
            }
        }

        // Merging propagated `sleeping &=`, so an island is `sleeping` iff
        // every body of it was; sleeping bodies stranded in a mixed island
        // must be woken by the caller.
        let mut to_wake = Vec::new();
        for (_, island) in self.islands.iter() {
            if !island.sleeping {
                to_wake.extend(
                    island
                        .bodies
                        .iter()
                        .filter(|h| bodies.get(**h).is_some_and(|rb| rb.activation.sleeping))
                        .copied(),
                );
            }
        }

        self.bootstrapped = true;
        to_wake
    }

    #[cfg(debug_assertions)]
    pub fn assert_consistent(&self, bodies: &RigidBodySet) {
        let mut seen_bodies = 0;
        for (id, island) in self.islands.iter() {
            assert!(!island.bodies.is_empty(), "empty island {id} kept alive");
            for (index, handle) in island.bodies.iter().enumerate() {
                let rb = &bodies[*handle];
                assert_eq!(rb.ids.island_id as usize, id);
                assert_eq!(rb.ids.island_index as usize, index);
                assert!(!rb.is_fixed());
                // Whole-island sleep: a sleeping island's bodies are all
                // asleep. (An *awake* island may contain manually-slept
                // bodies until the whole island becomes eligible.)
                if island.sleeping {
                    assert!(
                        rb.activation.sleeping,
                        "awake body {handle:?} inside sleeping island {id}"
                    );
                }
                seen_bodies += 1;
            }
            for (index, link) in island.contact_links.iter().enumerate() {
                assert_eq!(
                    self.contact_link_locs[link.edge_id as usize],
                    (id as u32, index as u32)
                );
                // At least one endpoint must be a member of this island.
                let member = |h: RigidBodyHandle| {
                    bodies
                        .get(h)
                        .is_some_and(|rb| rb.ids.island_id as usize == id)
                };
                assert!(member(link.body1) || member(link.body2));
            }
            for (index, link) in island.joint_links.iter().enumerate() {
                assert_eq!(self.joint_link_locs[&link.key], (id as u32, index as u32));
                let member = |h: RigidBodyHandle| {
                    bodies
                        .get(h)
                        .is_some_and(|rb| rb.ids.island_id as usize == id)
                };
                assert!(member(link.body1) || member(link.body2));
            }
        }

        // Every enabled non-fixed body is in exactly one island.
        let mut expected_bodies = 0;
        for (handle, rb) in bodies.iter() {
            if !rb.is_fixed() && rb.is_enabled() {
                expected_bodies += 1;
                assert_ne!(
                    rb.ids.island_id, INVALID_ISLAND,
                    "body {handle:?} has no island"
                );
            } else {
                assert_eq!(rb.ids.island_id, INVALID_ISLAND);
            }
        }
        assert_eq!(seen_bodies, expected_bodies);

        // Location tables point at real links.
        for (edge_id, loc) in self.contact_link_locs.iter().enumerate() {
            if *loc != INVALID_LOC {
                let island = &self.islands[loc.0 as usize];
                assert_eq!(
                    island.contact_links[loc.1 as usize].edge_id as usize,
                    edge_id
                );
            }
        }
        for (key, loc) in self.joint_link_locs.iter() {
            let island = &self.islands[loc.0 as usize];
            assert_eq!(island.joint_links[loc.1 as usize].key, *key);
        }
    }
}
