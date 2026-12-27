mod ccd;
mod chain;
mod dynamics;
mod generated;
mod geometry;
mod ledger;
mod metamorphic;
mod pendulum;
mod reference;
mod report;
mod scale;
mod stairs;
mod statics;
mod surfaces;
mod topology;
mod traverse;
mod world;

pub use report::replay::{Replay, ReplayFrame, replay};
use report::{Case, Checks, Tier};
use world::{cube, once};

pub fn run(
    args: impl Iterator<Item = String>,
    start: impl FnOnce(&std::path::Path, std::time::Duration),
) -> Result<bool, String> {
    let mut cases = Vec::new();
    cases.push(Case::new("PVS-GEOMETRY-001", "", Tier::Quick, |c| {
        c.scalar("templates", "cube+3x24", geometry::check() as f64, 73., 0.);
    }));
    chain::register(&mut cases);
    ccd::register(&mut cases);
    dynamics::register(&mut cases);
    ledger::register(&mut cases);
    metamorphic::register(&mut cases);
    pendulum::register(&mut cases);
    topology::register(&mut cases);
    surfaces::register(&mut cases);
    traverse::register(&mut cases);
    stairs::register(&mut cases);
    statics::register(&mut cases);
    reference::register(&mut cases);
    scale::register(&mut cases);
    report::run(args, cases, start)
}

#[test]
fn quick() {
    assert!(run(std::iter::empty(), |_, _| {}).unwrap());
}
