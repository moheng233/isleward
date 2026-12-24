mod ccd;
mod chain;
mod dynamics;
mod geometry;
mod ledger;
mod metamorphic;
mod report;
mod topology;
mod world;

use report::{Case, Checks, Tier};
use world::{cube, once};

pub fn run(args: impl Iterator<Item = String>) -> Result<bool, String> {
    let mut cases = Vec::new();
    cases.push(Case::new("PVS-GEOMETRY-001", "", Tier::Quick, |c| {
        c.scalar("templates", "cube+3x24", geometry::check() as f64, 73., 0.);
    }));
    chain::register(&mut cases);
    ccd::register(&mut cases);
    dynamics::register(&mut cases);
    ledger::register(&mut cases);
    metamorphic::register(&mut cases);
    topology::register(&mut cases);
    report::run(args, cases)
}

#[test]
fn quick() {
    assert!(run(std::iter::empty()).unwrap());
}
