//! Frozen scene identities and four-arm order, independent of GPU and K order.

pub(super) const CASES: [&str; 8] = [
    "far",
    "graze",
    "cabin",
    "hull-panel-old",
    "hull-panel-new",
    "turn",
    "island-runway",
    "island-tower",
];
pub(super) const CALIBRATION_CASE: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Arm {
    FixedRaw = 0,
    SparseRaw = 1,
    FixedR4 = 2,
    SparseR4 = 3,
}

impl Arm {
    pub(super) const ALL: [Self; 4] = [
        Self::FixedRaw,
        Self::SparseRaw,
        Self::FixedR4,
        Self::SparseR4,
    ];

    pub(super) const fn tag(self) -> &'static str {
        match self {
            Self::FixedRaw => "fixed-raw",
            Self::SparseRaw => "sparse-raw",
            Self::FixedR4 => "fixed-r4",
            Self::SparseR4 => "sparse-r4",
        }
    }

    pub(super) const fn packed(self) -> bool {
        matches!(self, Self::FixedR4 | Self::SparseR4)
    }

    pub(super) const fn sparse(self) -> bool {
        matches!(self, Self::SparseRaw | Self::SparseR4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    Asc,
    Desc,
}

impl Order {
    pub(super) const fn tag(self) -> &'static str {
        match self {
            Self::Asc => "asc",
            Self::Desc => "desc",
        }
    }

    pub(super) fn indices(self) -> [usize; CASES.len()] {
        let mut indices = std::array::from_fn(|i| i);
        if self == Self::Desc {
            indices.reverse();
        }
        indices
    }

    /// `case` is the original fixture index, not the iteration index.
    pub(super) fn arms(self, case: usize) -> [Arm; 4] {
        const ROWS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
        let mut row = ROWS[case % ROWS.len()].map(|i| Arm::ALL[i]);
        if self == Self::Desc {
            row.reverse();
        }
        row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_and_ordered_neighbor_balance_in_each_process() {
        for order in [Order::Asc, Order::Desc] {
            let mut positions = [[0; 4]; 4];
            let mut neighbors = [[0; 4]; 4];
            for i in order.indices() {
                let arms = order.arms(i);
                for (position, arm) in arms.into_iter().enumerate() {
                    positions[arm as usize][position] += 1;
                }
                for pair in arms.windows(2) {
                    neighbors[pair[0] as usize][pair[1] as usize] += 1;
                }
            }
            assert_eq!(positions, [[2; 4]; 4]);
            assert_eq!(
                neighbors,
                [[0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2], [2, 2, 2, 0]]
            );
        }
        for i in 0..CASES.len() {
            let mut row = Order::Asc.arms(i);
            row.reverse();
            assert_eq!(Order::Desc.arms(i), row);
        }
        assert_eq!(CASES[CALIBRATION_CASE], "cabin");
        assert_eq!(
            Order::Asc.arms(CALIBRATION_CASE).map(|a| a as u8),
            [2, 3, 1, 0]
        );
        assert_eq!(
            Order::Desc.arms(CALIBRATION_CASE).map(|a| a as u8),
            [0, 1, 3, 2]
        );
    }
}
