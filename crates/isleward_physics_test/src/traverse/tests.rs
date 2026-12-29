use super::*;
use crate::world::{cube, once};
use isleward_physics::solver::{
    ContactDiagnostic,
    audit::{BoundaryImpact, ContactRow, FreeMotion, Substep},
};

fn pair() -> Frame {
    let mut c = Checks::default();
    let frame = once(&mut c, vec![cube(1, 100., O, 3. * X), cube(2, 100., X, O)]);
    check_passes(&mut c, &frame, O);
    assert!(!c.failed(), "{:?}", c.first_rule);
    frame
}

fn rule(f: &Frame) -> Option<&'static str> {
    let mut c = Checks::default();
    check_passes(&mut c, f, O);
    c.first_rule
}

#[test]
fn balanced_impulses_can_still_add_675_joules_in_the_impact() {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    let hit = s.impact.as_mut().unwrap();
    assert_eq!(hit.rows, 0..4);
    for (row, net) in s.rows[hit.rows.clone()].iter_mut().zip(&mut f.contacts) {
        assert!((row.net.normal_impulse - 37.5).abs() < 1e-9);
        row.net.normal_impulse = 112.5;
        *net = row.net;
    }
    let drift = once(
        &mut Checks::default(),
        vec![cube(1, 100., O, -1.5 * X), cube(2, 100., X, 4.5 * X)],
    );
    assert!(drift.contacts.is_empty());
    let kick = &drift.audit.substeps[0];
    hit.solved.clone_from(&kick.incoming);
    assert_eq!(hit.solved, kick.before);
    assert_eq!(kick.before, kick.solved);
    assert_eq!(energy(&f.before, &hit.before, O), 450.);
    assert_eq!(energy(&f.before, &hit.solved, O), 1125.);
    s.free.clone_from(&kick.free);
    s.before.clone_from(&kick.before);
    s.solved.clone_from(&kick.solved);
    s.after.clone_from(&kick.after);
    s.path.clone_from(&kick.path);
    f.audit.substeps[1..].clone_from_slice(&drift.audit.substeps[1..]);
    f.solves.truncate(2);
    f.solves
        .extend(drift.solves.into_iter().filter(|s| s.time > 0.));
    f.after = drift.after;
    let mut ledger = Checks::default();
    crate::ledger::reconcile(&mut ledger, &f);
    assert!(!ledger.failed(), "{:?}", ledger.first_rule);
    assert_eq!(rule(&f), Some("impact-gain[J]"));
}

fn masked_impact(delta: f64) -> Frame {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    let hit = s.impact.as_mut().unwrap();
    hit.solved[0].linear = 1.5 * X - delta * Y;
    hit.solved[1].linear = 1.5 * X + delta * Y;
    s.before.clone_from(&hit.solved);
    assert!(energy(&f.before, &s.solved, O) < energy(&f.before, &hit.before, O));
    f
}

#[test]
fn a_dissipative_kick_cannot_hide_impact_gain() {
    assert_eq!(rule(&masked_impact(3.)), Some("impact-gain[J]"));
}

#[test]
fn sticking_after_the_kick_cannot_hide_impact_slip() {
    assert_eq!(rule(&masked_impact(0.1)), Some("stick[m/s]"));
}

#[test]
fn the_kick_keeps_its_energy_budget_and_zero_load_closure() {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    assert!(s.rows[4..].iter().all(|r| r.net.normal_impulse == 0.));
    for m in &mut s.solved {
        m.linear = 2. * X;
    }
    assert_eq!(rule(&f), Some("impact-gain[J]"));
    let s = &mut f.audit.substeps[0];
    s.solved[0].linear = 1.4 * X;
    s.solved[1].linear = 1.3 * X;
    assert_eq!(rule(&f), Some("closure[m/s]"));
}

fn motion(bodies: &[Body]) -> Vec<Motion> {
    bodies
        .iter()
        .map(|b| Motion {
            id: b.id,
            center: b.center(),
            pose: b.pose,
            linear: b.linear,
            angular: b.angular,
            sleeping: false,
        })
        .collect()
}

pub(super) fn merge_into_kick(f: &mut Frame) {
    let s = &mut f.audit.substeps;
    s[1].sweep_limit = None;
    s[1].sweep_pairs.clear();
    let hit = s[2].impact.take().unwrap();
    s[2].before = hit.before;
    let i = f.before.len() - 1;
    let dv = s[2].free[i].external_linear;
    s[2].before[i].linear += dv;
}

// 两个解析对照均为固定基座、无自旋且合力通过质心，不调用接触求解器。
pub(super) fn half_tick(
    mut bodies: Vec<Body>,
    impact: ContactDiagnostic,
    support: impl Fn(usize, &Body) -> Option<ContactDiagnostic>,
) -> Frame {
    let mut frame = Frame {
        before: bodies.clone(),
        after: Vec::new(),
        contacts: Vec::new(),
        solves: Vec::new(),
        stats: Default::default(),
        audit: Default::default(),
        final_contacts: Vec::new(),
        hud_truncated: false,
    };
    let i = bodies.len() - 1;
    for k in 0..=SUBSTEPS {
        let mut s = Substep {
            time: k as f64 * SUBSTEP_DT,
            incoming: motion(&bodies),
            balanced: vec![false; bodies.len()],
            ..Default::default()
        };
        if k + 1 == SUBSTEPS / 2 {
            s.sweep_limit = Some([impact.first, impact.second]);
            s.sweep_pairs.push([(impact.first, 0), (impact.second, 0)]);
        }
        let mut apply = |bodies: &mut [Body], mut net: ContactDiagnostic| {
            net.time = s.time;
            let base = bodies.iter().find(|b| b.id == net.first).unwrap();
            s.rows.push(ContactRow {
                leaves: [0, 0],
                centers: [base.center(), bodies[i].center()],
                seed_normal: 0.,
                seed_friction: O,
                net,
            });
            frame.contacts.push(net);
            let b = &mut bodies[i];
            b.linear += (net.normal_impulse * net.normal + net.friction_impulse) / b.mass.kg;
        };
        if k == SUBSTEPS / 2 {
            apply(&mut bodies, impact);
            s.impact = Some(BoundaryImpact {
                before: s.incoming.clone(),
                solved: motion(&bodies),
                rows: 0..1,
            });
        }
        if k < SUBSTEPS {
            s.external_dt = SUBSTEP_DT;
            s.drift_dt = (k + 1) as f64 * SUBSTEP_DT - s.time;
        }
        for b in &mut bodies {
            let external_linear = b.gravity * s.external_dt;
            b.linear += external_linear;
            s.free.push(FreeMotion {
                id: b.id,
                applied: !b.prescribed && k < SUBSTEPS,
                external_linear,
                gyroscopic_angular: O,
            });
        }
        s.before = motion(&bodies);
        if k < SUBSTEPS
            && let Some(net) = support(k, &bodies[i])
        {
            apply(&mut bodies, net);
        }
        s.solved = motion(&bodies);
        s.after.clone_from(&s.solved);
        if k < SUBSTEPS {
            s.path.clone_from(&s.after);
            for b in &mut bodies {
                b.pose.translation += s.drift_dt * b.linear;
            }
        }
        frame.audit.substeps.push(s);
    }
    frame.after = bodies;
    frame
}
