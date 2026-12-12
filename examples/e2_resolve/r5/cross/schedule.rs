//! Same Williams/Latin-square order as R6, indexed by original fixture index.
use super::{Arm, Result};

pub const CASES: [&str; 8] = [
    "far",
    "graze",
    "cabin",
    "hull-panel-old",
    "hull-panel-new",
    "turn",
    "island-runway",
    "island-tower",
];
pub const CALIBRATION: &str = "cabin";
const ROWS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
const K_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Order {
    Asc,
    Desc,
}

impl Order {
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "asc" => Ok(Self::Asc),
            "desc" => Ok(Self::Desc),
            _ => Err("R5 cross direction must be asc or desc".into()),
        }
    }
    pub fn tag(self) -> &'static str {
        if self.reversed() { "desc" } else { "asc" }
    }
    pub fn reversed(self) -> bool {
        self == Self::Desc
    }

    pub fn arms(self, case: &str) -> Result<[Arm; 4]> {
        let i = CASES
            .iter()
            .position(|x| *x == case)
            .ok_or("R5 cross unknown frozen case")?;
        let mut row = ROWS[i % ROWS.len()].map(|j| Arm::ALL[j]);
        if self.reversed() {
            row.reverse();
        }
        Ok(row)
    }

    pub fn k_order(self, ordinal: usize) -> [usize; 3] {
        let p = ordinal % K_ORDERS.len();
        K_ORDERS[if self.reversed() {
            K_ORDERS.len() - 1 - p
        } else {
            p
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_positions_neighbors_and_case_reversal() {
        for order in [Order::Asc, Order::Desc] {
            let mut position = [[0; 4]; 4];
            let mut neighbors = [[0; 4]; 4];
            for case in CASES {
                let a = order.arms(case).unwrap();
                let mut rev = Order::Asc.arms(case).unwrap();
                rev.reverse();
                assert_eq!(Order::Desc.arms(case).unwrap(), rev);
                for (i, arm) in a.into_iter().enumerate() {
                    position[arm as usize][i] += 1;
                }
                for pair in a.windows(2) {
                    neighbors[pair[0] as usize][pair[1] as usize] += 1;
                }
            }
            assert_eq!(position, [[2; 4]; 4]);
            assert_eq!(
                neighbors,
                [[0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2], [2, 2, 2, 0]]
            );
        }
        assert_eq!(
            Order::Asc.arms(CALIBRATION).unwrap().map(|a| a as u8),
            [2, 3, 1, 0]
        );
        assert_eq!(
            Order::Desc.arms(CALIBRATION).unwrap().map(|a| a as u8),
            [0, 1, 3, 2]
        );
    }
}
