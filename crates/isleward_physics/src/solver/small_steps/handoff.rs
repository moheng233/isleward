use super::{
    Body, BroadPhase, Events, PENETRATION_M, SOLVER_ITERATIONS, SmallSteps, SolverBody, block,
    collect_connected_with, seams,
};
use std::{collections::BTreeMap, sync::Arc};

impl SmallSteps {
    pub(in crate::solver) fn track_joined(&mut self, id: u64) {
        self.released.insert(id);
    }

    // 机构的起始姿态要求比普通接触严格。只修正本求解器上次留下的重叠，编辑后的输入仍须通过干涉检查。
    pub(in crate::solver) fn prepare_handoff(&self, bodies: &mut [Body]) -> bool {
        let previous: BTreeMap<_, _> = self.paths.iter().map(|b| (b.id, b)).collect();
        let known: Vec<_> = bodies
            .iter()
            .map(|b| {
                previous.get(&b.id).is_some_and(|old| {
                    old.pose == b.pose
                        && old.mass == b.mass
                        && old.prescribed == b.prescribed
                        && Arc::ptr_eq(&old.colliders, &b.colliders)
                })
            })
            .collect();
        let mut active: Vec<_> = bodies.iter().map(|b| !b.prescribed).collect();
        let limit = self.config.retention_m;
        align(
            &mut BroadPhase::default(),
            bodies,
            &mut active,
            &mut Events::default(),
            |a, b, depth| known[a] && known[b] && depth <= limit,
        ) == Alignment::Adjusted
    }

    pub(super) fn finish_handoff(
        &mut self,
        broad: &mut BroadPhase,
        bodies: &mut [Body],
        events: &mut Events,
    ) {
        let mut active: Vec<_> = bodies
            .iter()
            .map(|b| !b.prescribed && self.released.contains(&b.id))
            .collect();
        self.released.clear();
        if !active.contains(&true) {
            return;
        }
        let unchanged =
            align(broad, bodies, &mut active, events, |_, _, _| true) == Alignment::Unchanged;
        for (i, b) in bodies.iter().enumerate() {
            self.paths[i].pose = b.pose;
            if active[i] && !b.prescribed && !(unchanged && self.rest.fixed[i] && b.sleeping) {
                self.released.insert(b.id);
            }
        }
    }
}

#[derive(PartialEq)]
enum Alignment {
    Unchanged,
    Adjusted,
    Unresolved,
}

fn align(
    broad: &mut BroadPhase,
    bodies: &mut [Body],
    active: &mut [bool],
    events: &mut Events,
    allowed: impl Fn(usize, usize, f64) -> bool,
) -> Alignment {
    let mut rows = Vec::new();
    let mut inv = Vec::new();
    for iteration in 0..SOLVER_ITERATIONS {
        broad.sync(bodies, 0.);
        collect_connected_with(broad, bodies, active, &mut rows, seams::collect);
        if !rows.iter().any(|c| c.depth > PENETRATION_M) {
            return if iteration == 0 {
                Alignment::Unchanged
            } else {
                Alignment::Adjusted
            };
        }
        if rows.iter().any(|c| !allowed(c.pair.a, c.pair.b, c.depth)) {
            return Alignment::Unresolved;
        }
        inv.clear();
        inv.extend(bodies.iter().map(SolverBody::of));
        block::correct_pose(&rows, bodies, &inv);
        events.record(broad, bodies, 0.);
    }
    Alignment::Unresolved
}
