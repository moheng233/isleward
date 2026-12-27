use super::{Body, DT, Drive, Error, GroupStep, Ship, Stamp, advance_group, plan};
use crate::{
    broad_phase::BroadPhase,
    solver::{ContactStep, Report, advance_tracking, debug, events},
};

pub fn advance_mixed(
    ships: &mut [Ship],
    drives: &[(u64, Drive)],
    loose: &mut [Body],
    broad: &mut BroadPhase,
    debug_contacts: bool,
) -> Result<(GroupStep, ContactStep), Error> {
    advance_with(
        ships,
        drives,
        loose,
        broad,
        |_, _| false,
        |broad, plain, events| {
            let mut trace = debug::Trace::default();
            let report = if debug_contacts {
                Report::ContactDebug(&mut trace)
            } else {
                Report::Off
            };
            advance_tracking(broad, plain, DT, report, events)?;
            Ok(trace.finish())
        },
    )
}

#[cfg(any(test, feature = "small-steps"))]
impl crate::solver::small_steps::SmallSteps {
    pub fn advance_mixed(
        &mut self,
        ships: &mut [Ship],
        drives: &[(u64, Drive)],
        loose: &mut [Body],
        broad: &mut BroadPhase,
        debug_contacts: bool,
    ) -> Result<(GroupStep, ContactStep), Error> {
        let mut accepted = None;
        let result = advance_with(
            ships,
            drives,
            loose,
            broad,
            |ships, extras| {
                let mut group: Vec<_> = extras
                    .iter()
                    .chain(ships.iter().filter(|s| s.hull.prescribed))
                    .map(|s| s.hull.clone())
                    .collect();
                if !self.prepare_handoff(&mut group) {
                    return false;
                }
                for (ship, b) in extras.iter_mut().zip(group) {
                    ship.hull.pose = b.pose;
                }
                true
            },
            |broad, plain, events| {
                let mut trial = self.trial();
                trial.step_tracking(broad, plain, DT, events)?;
                let frame = if debug_contacts {
                    trial.contact_frame(broad, plain, DT)
                } else {
                    ContactStep::default()
                };
                accepted = Some(trial);
                Ok(frame)
            },
        )?;
        if let Some(trial) = accepted {
            *self = trial;
            for root in &result.0.roots {
                if loose.binary_search_by_key(&root.id, |b| b.id).is_ok() {
                    self.track_joined(root.id);
                }
            }
        } else {
            self.reset();
        }
        Ok(result)
    }
}

fn advance_with(
    ships: &mut [Ship],
    drives: &[(u64, Drive)],
    loose: &mut [Body],
    broad: &mut BroadPhase,
    prepare: impl Fn(&[Ship], &mut [Ship]) -> bool,
    mut solve: impl FnMut(
        &mut BroadPhase,
        &mut [Body],
        &mut events::Events,
    ) -> Result<ContactStep, String>,
) -> Result<(GroupStep, ContactStep), Error> {
    if loose.is_empty() {
        return Ok((advance_group(ships, drives)?, ContactStep::default()));
    }
    let tick = ships.first().ok_or(Error::Input)?.stamp.tick;
    if loose.windows(2).any(|w| w[0].id >= w[1].id)
        || loose.iter().any(|b| b.prescribed)
        || ships
            .iter()
            .flat_map(|s| s.rig.slots.keys())
            .any(|id| loose.binary_search_by_key(id, |b| b.id).is_ok())
    {
        return Err(Error::Input);
    }
    let original = (broad.supports.clone(), broad.equilibrium.clone());
    let mut extras = Vec::<Ship>::new();
    let mut joined = vec![false; loose.len()];
    // 规定基座在两种求解中均为只读边界。只重算可写轨迹相交的组，试算不消费回执和支撑历史。
    loop {
        let trace = extras.len() < loose.len();
        let attempt = match plan(ships, &extras, drives, trace) {
            Err(Error::Interference) if !extras.is_empty() && prepare(ships, &mut extras) => {
                plan(ships, &extras, drives, trace)?
            }
            other => other?,
        };
        let mut plain: Vec<_> = loose
            .iter()
            .zip(&joined)
            .filter(|&(_, done)| !*done)
            .map(|(b, _)| b.clone())
            .chain(
                ships
                    .iter()
                    .map(Ship::hull)
                    .filter(|b| b.prescribed)
                    .cloned(),
            )
            .collect();
        plain.sort_unstable_by_key(|b| b.id);
        let mut events = events::Events::default();
        events.paths.resize(plain.len(), None);
        broad.sync(&plain, 0.);
        events.record(broad, &plain, 0.);
        let Ok(frame) = solve(broad, &mut plain, &mut events) else {
            (broad.supports, broad.equilibrium) = original;
            return Err(Error::UnsafeStep);
        };
        let before = extras.len();
        for (b, path) in plain.iter().zip(events.paths) {
            if let Some(bounds) = path
                && attempt.bounds.iter().any(|a| a.intersects(bounds))
            {
                let i = loose.binary_search_by_key(&b.id, |b| b.id).unwrap();
                let stamp = Stamp {
                    id: b.id,
                    tick,
                    generation: 0,
                };
                let mut ship = Ship::rigid(loose[i].clone(), stamp)?;
                ship.begin(stamp)?;
                extras.push(ship);
                joined[i] = true;
            }
        }
        if extras.len() != before {
            (broad.supports, broad.equilibrium) = original.clone();
            continue;
        }
        let step = attempt.publish(ships, &mut extras);
        for b in plain
            .into_iter()
            .filter(|b| !b.prescribed)
            .chain(extras.into_iter().map(|s| s.hull))
        {
            let i = loose.binary_search_by_key(&b.id, |x| x.id).unwrap();
            loose[i] = b;
        }
        return Ok((step, frame));
    }
}
