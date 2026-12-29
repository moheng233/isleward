use super::{Phase, Ship};
use crate::{
    BodyGeometry, BodyOf, Collider, DT,
    broad_phase::BroadPhase,
    geometry::boundary::Raw,
    precision::OVERLAP_M,
    solver::{
        ContactDiagnostic, ContactStep,
        articulation::{AxisStep, Limit},
        revolute::{Drive, Error, Load},
        simulation::contact_depth,
        small_steps::SmallSteps,
    },
};
use std::{collections::BTreeMap, sync::Arc};

mod driver;
#[cfg(test)]
mod mount_tests;
use driver::Driver;

#[derive(Debug)]
pub struct RootStep {
    pub id: u64,
    pub on_root: Load,
    pub external: Load,
    pub direct: Load,
}

#[derive(Debug)]
pub struct GroupStep<G = Arc<[Collider]>> {
    pub roots: Vec<RootStep>,
    pub axes: Vec<AxisStep<G>>,
    pub contacts: Vec<ContactDiagnostic>,
    pub limits: Vec<Limit>,
    pub impact_j: f64,
}

impl<G> Default for GroupStep<G> {
    fn default() -> Self {
        Self {
            roots: Vec::new(),
            axes: Vec::new(),
            contacts: Vec::new(),
            limits: Vec::new(),
            impact_j: 0.,
        }
    }
}

pub fn advance_group<G: BodyGeometry>(
    ships: &mut [Ship<G>],
    drives: &[(u64, Drive)],
) -> Result<GroupStep<G>, Error> {
    advance_mixed(ships, drives, &mut [], &mut BroadPhase::default(), false).map(|p| p.0)
}

pub fn advance_mixed<G: BodyGeometry>(
    ships: &mut [Ship<G>],
    drives: &[(u64, Drive)],
    loose: &mut [BodyOf<G>],
    broad: &mut BroadPhase,
    debug_contacts: bool,
) -> Result<(GroupStep<G>, ContactStep), Error> {
    broad.with_solver(|solver, broad| {
        solver.advance_mixed(ships, drives, loose, broad, debug_contacts)
    })
}

fn validate_mount<G: BodyGeometry>(
    solver: &SmallSteps,
    ship: &Ship<G>,
    bodies: &[BodyOf<G>],
    driver: &mut Driver<G>,
) -> Result<(), Error> {
    let mut broad = BroadPhase::default();
    for pair in broad.pairs(bodies, 0.) {
        let a = &bodies[pair.a];
        let b = &bodies[pair.b];
        let depth = contact_depth(
            a.pose,
            a.colliders.raw(Raw(pair.ca)),
            b.pose,
            b.colliders.raw(Raw(pair.cb)),
        );
        if depth <= OVERLAP_M {
            continue;
        }
        if !solver.is_current_geometry(a) || !solver.is_current_geometry(b) {
            return Err(Error::Interference);
        }
        for slot in [pair.a, pair.b].into_iter().filter(|&s| s > 0) {
            for &index in &ship.rig.nodes[slot - 1].path {
                let id = ship.rig.nodes[index].joint.link.id;
                driver
                    .remounts
                    .entry(id)
                    .and_modify(|d| *d = d.max(depth))
                    .or_insert(depth);
            }
        }
    }
    Ok(())
}

impl SmallSteps {
    pub fn advance_mixed<G: BodyGeometry>(
        &mut self,
        ships: &mut [Ship<G>],
        drives: &[(u64, Drive)],
        loose: &mut [BodyOf<G>],
        broad: &mut BroadPhase,
        debug_contacts: bool,
    ) -> Result<(GroupStep<G>, ContactStep), Error> {
        let tick = ships.first().ok_or(Error::Input)?.stamp.tick;
        let due = tick.checked_add(1).ok_or(Error::Input)?;
        let mut inputs: BTreeMap<_, _> = drives.iter().copied().collect();
        if inputs.len() != drives.len()
            || loose.windows(2).any(|w| w[0].id >= w[1].id)
            || loose.iter().any(|b| b.prescribed)
        {
            return Err(Error::Input);
        }
        let mut order: Vec<_> = (0..ships.len()).collect();
        order.sort_unstable_by_key(|&i| ships[i].hull.id);
        let mut bodies = Vec::with_capacity(ships.len() + drives.len() + loose.len());
        let mut driver = Driver::new();
        for &i in &order {
            let ship = &ships[i];
            let Phase::Ready { kicks, .. } = &ship.phase else {
                return Err(Error::Input);
            };
            if ship.stamp.tick != tick {
                return Err(Error::Input);
            }
            let root = bodies.len();
            let mut commands = ship.commands.clone();
            for cmd in &mut commands {
                cmd.drive = inputs.remove(&cmd.id).ok_or(Error::Input)?;
            }
            let commands = ship.rig.inputs(&commands)?;
            for (slot, body) in std::iter::once(&ship.hull).chain(&ship.members).enumerate() {
                driver.add_body(body, root, kicks.get(slot))?;
                bodies.push(body.clone());
            }
            if ship.fresh && !commands.is_empty() {
                validate_mount(self, ship, &bodies[root..], &mut driver)?;
            }
            for (node, cmd) in ship.rig.nodes.iter().zip(commands) {
                driver.add_joint(node, cmd, root);
            }
        }
        if !inputs.is_empty() {
            return Err(Error::Input);
        }
        let attached = bodies.len();
        for b in loose.iter() {
            driver.add_body(b, bodies.len(), None)?;
            bodies.push(b.clone());
        }
        self.step_jointed(broad, &mut bodies, DT, &mut driver)
            .map_err(|_| driver.error.unwrap_or(Error::UnsafeStep))?;
        let involved = |a, b| driver.index[&a] < attached || driver.index[&b] < attached;
        let frame = if debug_contacts {
            self.contact_frame(broad, &bodies, DT)
        } else {
            ContactStep::default()
        };
        let contacts = self
            .impulses()
            .iter()
            .filter(|c| involved(c.first, c.second))
            .copied()
            .collect();
        let step = driver.finish(&bodies, contacts, attached)?;
        let mut axes = step.axes.iter();
        for i in order {
            let ship = &mut ships[i];
            ship.hull.clone_from(&bodies[driver.index[&ship.hull.id]]);
            for (cmd, body) in ship.commands.iter_mut().zip(&mut ship.members) {
                let axis = axes.next().unwrap();
                cmd.state = axis.state;
                body.clone_from(&axis.member);
            }
            ship.stamp.tick = due;
            ship.fresh = false;
            ship.phase = Phase::Waiting;
        }
        loose.clone_from_slice(&bodies[attached..]);
        broad.set_mounts(ships);
        self.sync_broad(broad, &bodies);
        Ok((step, frame))
    }
}
