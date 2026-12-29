use super::*;
use crate::world::{cube, once};

fn pair() -> Frame {
    let mut c = Checks::default();
    let f = once(
        &mut c,
        vec![
            cube(1, 100., DVec3::ZERO, 3. * DVec3::X),
            cube(2, 100., DVec3::X, DVec3::ZERO),
        ],
    );
    assert!(!c.failed(), "{:?}", c.first_rule);
    let s = &f.audit.substeps[0];
    let hit = s.impact.as_ref().unwrap();
    assert_eq!(hit.rows, 0..4);
    assert_eq!(s.rows.len(), 8);
    assert!((hit.before[0].linear.x - hit.solved[0].linear.x - 1.5).abs() < 1e-10);
    f
}

fn inspect(f: &Frame) -> Checks {
    let mut c = Checks::default();
    check(&mut c, f);
    c
}

#[test]
fn reconstructs_each_solve_without_replaying_the_impact() {
    let f = pair();
    let c = inspect(&f);
    assert!(!c.failed(), "{:?}", c.first_rule);
}

#[test]
fn subsequent_kick_cannot_hide_an_impact_point_error() {
    let mut f = pair();
    f.audit.substeps[0].impact.as_mut().unwrap().solved[0]
        .linear
        .x += 1e-5;
    assert_eq!(inspect(&f).first_rule, Some("closure[m/s]"));
}

#[test]
fn an_unloaded_kick_row_still_checks_closure() {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    let end = s.impact.as_ref().unwrap().rows.end;
    for row in &mut s.rows[end..] {
        row.net.normal_impulse = 0.;
        row.net.friction_impulse = DVec3::ZERO;
    }
    s.solved[0].linear.x += 1e-5;
    assert_eq!(inspect(&f).first_rule, Some("closure[m/s]"));
}

#[test]
fn the_reference_limit_is_still_per_boundary() {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    let mut row = s.rows.last().unwrap().clone();
    row.net.normal_impulse = 0.;
    row.net.friction_impulse = DVec3::ZERO;
    s.rows.resize(33, row);
    let c = inspect(&f);
    assert!(c.failed());
    assert_eq!(c.first_rule, None);
}

#[test]
fn the_last_contact_law_violation_survives_the_reference_limit() {
    let mut f = pair();
    let s = &mut f.audit.substeps[0];
    let mut row = s.rows.last().unwrap().clone();
    row.net.normal_impulse = 0.;
    row.net.friction_impulse = DVec3::ZERO;
    s.rows.resize(33, row);
    s.rows[32].net.friction_impulse = DVec3::Y;
    assert_eq!(inspect(&f).first_rule, Some("disk[Ns]"));
}
