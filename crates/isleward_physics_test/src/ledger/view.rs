use super::{DT, Motion, SUBSTEP_DT, SUBSTEPS, Substep};
pub(crate) use isleward_physics::solver::SolvePass as PhaseKind;
use isleward_physics::solver::audit::ContactRow;

#[derive(Clone, Copy)]
pub(crate) struct ContactPhase<'a> {
    pub kind: PhaseKind,
    pub time: f64,
    pub row_start: usize,
    pub rows: &'a [ContactRow],
    pub before: &'a [Motion],
    pub solved: &'a [Motion],
}

impl<'a> ContactPhase<'a> {
    pub fn committed(self) -> impl Iterator<Item = (usize, &'a ContactRow)> {
        self.rows.iter().enumerate().filter_map(move |(i, r)| {
            (r.net.normal_impulse != 0. || r.net.friction_impulse != glam::DVec3::ZERO)
                .then_some((self.row_start + i, r))
        })
    }
}

pub(crate) struct Phases<'a> {
    pub step: &'a Substep,
    pub impact: Option<ContactPhase<'a>>,
    pub kick: Option<ContactPhase<'a>>,
    pub external_from: &'a [Motion],
}

impl<'a> Phases<'a> {
    pub fn iter(&self) -> impl Iterator<Item = ContactPhase<'a>> + use<'a> {
        self.impact.into_iter().chain(self.kick)
    }
}

pub(crate) fn phases(steps: &[Substep], index: usize) -> Result<Phases<'_>, &'static str> {
    let s = steps.get(index).ok_or("missing-boundary")?;
    let n = s.incoming.len();
    if n == 0
        || [
            s.before.len(),
            s.solved.len(),
            s.after.len(),
            s.free.len(),
            s.balanced.len(),
        ] != [n; 5]
        || !(s.fit_from.is_empty() || s.fit_from.len() == n)
    {
        return Err("incomplete-boundary");
    }
    if steps[0].time != 0. || steps.last().unwrap().time != DT || !(0.0..=DT).contains(&s.time) {
        return Err("boundary-time");
    }
    let previous = index.checked_sub(1).map(|i| &steps[i]);
    let drift = match steps.get(index + 1) {
        Some(next) => s.drift_dt > 0. && s.drift_dt == next.time - s.time && s.path.len() == n,
        None => s.drift_dt == 0. && s.path.is_empty() && s.sweep_limit.is_none(),
    };
    if !drift || previous.is_some_and(|p| p.time >= s.time || p.drift_dt != s.time - p.time) {
        return Err("drift-dt[s]");
    }
    let valid_sweep =
        |p: &Substep| p.sweep_limit == p.sweep_pairs.first().map(|pair| pair.map(|(id, _)| id));
    if !valid_sweep(s) || previous.is_some_and(|p| !valid_sweep(p)) {
        return Err("sweep-origin");
    }
    let swept = previous.is_some_and(|p| p.sweep_limit.is_some());
    let kick = (0..SUBSTEPS).any(|k| s.time == k as f64 * SUBSTEP_DT);
    let duration = if kick { SUBSTEP_DT } else { 0. };
    if s.external_dt != duration {
        return Err("external-dt[s]");
    }
    if index > 0 && kick && swept != s.impact.is_some() {
        return Err("impact-arrival");
    }
    let impact = if let Some(hit) = &s.impact {
        if !kick || hit.rows.start != 0 || hit.rows.end > s.rows.len() {
            return Err("impact-range");
        }
        if hit.before.len() != n || hit.solved.len() != n {
            return Err("incomplete-impact");
        }
        Some(ContactPhase {
            kind: PhaseKind::Impact,
            time: s.time,
            row_start: 0,
            rows: &s.rows[hit.rows.clone()],
            before: &hit.before,
            solved: &hit.solved,
        })
    } else if !kick && swept {
        Some(ContactPhase {
            kind: PhaseKind::Impact,
            time: s.time,
            row_start: 0,
            rows: &s.rows,
            before: &s.before,
            solved: &s.solved,
        })
    } else {
        if !kick && (s.time != DT || !s.rows.is_empty()) {
            return Err("missing-arrival");
        }
        if !kick && (s.incoming != s.before || s.before != s.solved || s.solved != s.after) {
            return Err("terminal");
        }
        None
    };
    let row_start = impact.map_or(0, |p| p.rows.len());
    let kick = kick.then(|| ContactPhase {
        kind: PhaseKind::Kick,
        time: s.time,
        row_start,
        rows: &s.rows[row_start..],
        before: &s.before,
        solved: &s.solved,
    });
    Ok(Phases {
        step: s,
        impact,
        kick,
        external_from: s.impact.as_ref().map_or(&s.incoming, |hit| &hit.solved),
    })
}
