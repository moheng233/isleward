use super::*;
use crate::ledger::{PhaseKind, reconcile};
use isleward_physics::solver::{
    SolveDiagnostic, SolveStop,
    audit::{BoundaryImpact, ContactRow, FreeMotion, Motion, StepAudit, Substep},
};

const T: f64 = DT / 2.;
const CLOCK: f64 = BAND_M / 15. + CLOCK_S;

fn wake_frame(hit_time: f64) -> Frame {
    let mut before = vec![
        cube(1, 1., -1.125 * X, 15. * X),
        cube(2, 1., ZERO, ZERO),
        cube(3, 1., X, ZERO),
        cuboid(4, DVec3::new(0.75, 0.5, 1.), 1., 0.5 * X - Y, ZERO),
    ];
    before[3].prescribed = true;
    for b in &mut before[1..3] {
        b.sleeping = true;
        b.gravity = -9.81 * Y;
    }
    let mut state: Vec<_> = before
        .iter()
        .map(|b| Motion {
            id: b.id,
            center: b.center(),
            pose: b.pose,
            linear: b.linear,
            angular: ZERO,
            sleeping: b.sleeping,
        })
        .collect();
    let mut times = vec![0., SUBSTEP_DT, T, 3. * SUBSTEP_DT, DT, hit_time];
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut audit = StepAudit {
        external: before.iter().map(|b| (b.id, b.gravity * DT)).collect(),
        ..StepAudit::default()
    };
    for (i, &time) in times.iter().enumerate() {
        let next = times.get(i + 1).copied();
        let kick = time < DT && (time != hit_time || time == T);
        let mut s = Substep {
            time,
            incoming: state.clone(),
            drift_dt: next.unwrap_or(time) - time,
            external_dt: if kick { SUBSTEP_DT } else { 0. },
            ..Substep::default()
        };
        if next == Some(hit_time) {
            s.sweep_limit = Some([1, 2]);
            s.sweep_pairs.push([(1, 0), (2, 0)]);
        }
        let row = |a: usize, b: usize, point: DVec3, normal, normal_impulse, friction_impulse| {
            ContactRow {
                leaves: [0; 2],
                centers: [s.incoming[a].center, s.incoming[b].center],
                seed_normal: 0.,
                seed_friction: ZERO,
                net: ContactDiagnostic {
                    first: s.incoming[a].id,
                    second: s.incoming[b].id,
                    time,
                    point,
                    normal,
                    normal_impulse,
                    friction_impulse,
                    penetration: 0.,
                },
            }
        };
        if time == hit_time {
            state[1].sleeping = false;
            state[2].sleeping = false;
            s.before = state.clone();
            s.rows.push(row(0, 1, -0.5 * X, X, 10., ZERO));
            s.rows.push(row(1, 2, 0.5 * X, X, 5., ZERO));
            for m in &mut state[..3] {
                m.linear = 5. * X;
            }
            if kick {
                s.impact = Some(BoundaryImpact {
                    before: s.before.clone(),
                    solved: state.clone(),
                    rows: 0..2,
                });
            }
        }
        if kick || time == DT {
            s.before = state.clone();
        }
        for (m, b) in s.before.iter_mut().zip(&before) {
            let applied = kick && !m.sleeping && !b.prescribed;
            let external_linear = if applied {
                b.gravity * SUBSTEP_DT
            } else {
                ZERO
            };
            m.linear += external_linear;
            s.free.push(FreeMotion {
                id: m.id,
                applied,
                external_linear,
                gyroscopic_angular: ZERO,
            });
        }
        if kick && time >= hit_time {
            let weight = 9.81 * SUBSTEP_DT;
            let drag = 0.65 * weight;
            let x = state[1].center;
            // 偏心支撑与箱间压力的力矩逐箱抵消，支点始终在甲板上。
            s.rows.push(row(0, 1, x - 0.5 * X, X, 2. * drag / 3., ZERO));
            s.rows
                .push(row(1, 2, x + 0.5 * X - (6. / 13.) * Y, X, drag / 3., ZERO));
            s.rows
                .push(row(3, 1, x + 0.425 * X - 0.5 * Y, Y, weight, -drag * X));
            s.rows
                .push(row(3, 2, x + 1.225 * X - 0.5 * Y, Y, weight, -drag * X));
            for m in &mut state[..3] {
                m.linear.x -= 2. * drag / 3.;
            }
        }
        s.solved = state.clone();
        s.after = state.clone();
        s.balanced = state.iter().map(|m| m.sleeping).collect();
        if next.is_some() {
            s.path = state.clone();
            for m in &mut state {
                m.center += s.drift_dt * m.linear;
                m.pose.translation = m.center;
            }
        }
        audit.substeps.push(s);
    }
    let mut after = before.clone();
    for (b, m) in after.iter_mut().zip(state) {
        b.pose = m.pose;
        b.linear = m.linear;
        b.sleeping = m.sleeping;
    }
    let mut solves = Vec::new();
    for i in 0..times.len() {
        for p in phases(&audit.substeps, i)
            .unwrap()
            .iter()
            .filter(|p| !p.rows.is_empty())
        {
            let impact = p.kind == PhaseKind::Impact;
            solves.push(SolveDiagnostic {
                time: p.time,
                pass: p.kind,
                constraints: p.rows.len(),
                warm_rows: 0,
                iterations: if impact { 0 } else { 12 },
                stabilization_iterations: if impact { 128 } else { 12 },
                stop: SolveStop::FixedBudget,
                stopped_by_delta: false,
                last_delta_mps: 0.,
                max_normal_error_mps: 0.,
            });
        }
    }
    let contacts = audit
        .substeps
        .iter()
        .flat_map(|s| s.rows.iter().map(|r| r.net))
        .collect();
    let f = Frame {
        before,
        after,
        contacts,
        solves,
        audit,
        stats: isleward_physics::broad_phase::StepStats {
            contact_queries: times.len(),
            sweep_queries: times.len() - 1,
        },
        final_contacts: Vec::new(),
        hud_truncated: false,
    };
    let mut c = Checks::default();
    reconcile(&mut c, &f);
    assert!(!c.failed(), "t={hit_time}: {:?}", c.first_rule);
    f
}

fn inspect(f: Frame, hits: Vec<Hit>) -> Option<&'static str> {
    let mut c = Checks::default();
    let bodies = f.after.clone();
    wake_impact(&mut c, &bodies, f, hits);
    c.first_rule
}

#[test]
fn impact_precedes_drag_at_the_same_clock() {
    let f = wake_frame(T);
    let s = &f.audit.substeps[2];
    assert_eq!(s.impact.as_ref().unwrap().solved[0].linear, 5. * X);
    assert!(s.after[0].linear.distance(4.9822875 * X) < 1e-14);
    assert_eq!(inspect(f, vec![]), None);
    assert_eq!(
        inspect(
            wake_frame(T),
            vec![Hit {
                pair: [2, 4],
                time: 0.,
                impulse: -9.81 * SUBSTEP_DT * Y
            }]
        ),
        Some("first-J[s]")
    );
}

#[test]
fn arrival_time_cannot_borrow_another_impulse() {
    assert_eq!(inspect(wake_frame(T - CLOCK / 2.), vec![]), None);
    assert_eq!(
        inspect(wake_frame(T - 2. * CLOCK), vec![]),
        Some("outside-stage-Jn[Ns]")
    );
    for late in [CLOCK / 2., 2. * CLOCK] {
        assert_eq!(inspect(wake_frame(T + late), vec![]), Some("first-J[s]"));
    }
    let mut f = wake_frame(T);
    f.audit.substeps[2].impact.as_mut().unwrap().rows.end = 1;
    assert_eq!(inspect(f, vec![]), Some("first-J[s]"));
}

#[test]
fn incoming_sleep_impact_speed_and_net_speed_are_distinct() {
    let mut f = wake_frame(T);
    f.audit.substeps[2].incoming[1].sleeping = false;
    assert_eq!(inspect(f, vec![]), Some("asleep-until-impact"));
    let mut f = wake_frame(T);
    f.audit.substeps[2].impact.as_mut().unwrap().solved[1].sleeping = true;
    assert_eq!(inspect(f, vec![]), Some("awake-on-impact"));
    let mut f = wake_frame(T);
    f.audit.substeps[2].impact.as_mut().unwrap().solved[1]
        .linear
        .x -= 0.01;
    assert_eq!(inspect(f, vec![]), Some("impact-v[m/s]"));
    let mut f = wake_frame(T);
    f.audit.substeps[2].after[1].linear.x = 5.;
    assert_eq!(inspect(f, vec![]), Some("v[m/s]"));
}

#[test]
fn simultaneous_kick_cannot_replace_a_missing_impact() {
    let mut f = wake_frame(T);
    let steps = &mut f.audit.substeps;
    steps[1].sweep_limit = None;
    steps[1].sweep_pairs.clear();
    steps[2].impact = None;
    assert_eq!(inspect(f, vec![]), Some("first-J[s]"));
}
