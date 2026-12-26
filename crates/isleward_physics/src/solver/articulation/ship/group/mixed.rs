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
        let attempt = plan(
            ships.iter().chain(&extras),
            drives,
            extras.len() < loose.len(),
        )?;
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
        let mut trace = debug::Trace::default();
        let report = if debug_contacts {
            Report::ContactDebug(&mut trace)
        } else {
            Report::Off
        };
        let mut events = events::Events::default();
        events.paths.resize(plain.len(), None);
        broad.sync(&plain, 0.);
        events.record(broad, &plain, 0.);
        if advance_tracking(broad, &mut plain, DT, report, &mut events).is_err() {
            (broad.supports, broad.equilibrium) = original;
            return Err(Error::UnsafeStep);
        }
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
        return Ok((step, trace.finish()));
    }
}
