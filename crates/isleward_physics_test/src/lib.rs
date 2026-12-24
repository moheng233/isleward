mod chain;
mod report;
mod world;

use report::{Case, Checks, Tier};
use world::{cube, once};

pub fn run(args: impl Iterator<Item = String>) -> Result<bool, String> {
    let mut cases = Vec::new();
    chain::register(&mut cases);
    report::run(args, cases)
}

#[test]
fn quick() {
    assert!(run(std::iter::empty()).unwrap());
}
