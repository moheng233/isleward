use crate::solver::kernel::dynamics::ccd::ccd_solver::Window;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SolvedRow {
    pub edge: usize,
    pub ordinal: usize,
    pub row: usize,
    pub point: u8,
}

pub(crate) struct SolvedPass {
    pub window: Window,
    pub rows: Vec<SolvedRow>,
}
