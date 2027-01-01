use super::Block;
use isleward_logic::material::{GRASS, OAK, TIMBER_PANEL};

pub(super) fn boardwalk(block: &mut Block<'_>) {
    block([202, 59, -6], [260, 116, 9], OAK);
    block([202, 59, 10], [260, 116, 11], TIMBER_PANEL);
    block([100, 77, 9], [202, 98, 11], OAK);
    for x in (100..202).step_by(6) {
        block([x, 78, 11], [x + 4, 97, 11], TIMBER_PANEL);
    }
    for side in [76, 99] {
        for x in (100..=200).step_by(20) {
            block([x, side, -3], [x + 1, side + 1, 19], OAK);
            block([x, side, 20], [x + 1, side + 1, 20], 28);
        }
        block([100, side, 17], [201, side + 1, 18], TIMBER_PANEL);
    }
    for i in 0..6 {
        let x = 95 - 5 * i;
        block([x, 77, -3], [x + 4, 98, 10 - i], TIMBER_PANEL);
    }
    block([25, 62, -3], [69, 114, 4], GRASS);
    for x in [206, 254] {
        for y in [64, 110] {
            block([x, y, 12], [x + 2, y + 2, 38], OAK);
            block([x, y, 13], [x + 2, y + 2, 15], 29);
            block([x, y, 35], [x + 2, y + 2, 37], 28);
        }
        block([x, 62, 39], [x + 2, 114, 42], OAK);
    }
    for i in 0..9 {
        let z = 41 + i;
        let x = 198 + i * 4;
        for start in [x, 262 - i * 4] {
            block(
                [start, 58, z - 1],
                [start + 3, 118, z],
                if i == 0 { 26 } else { 29 },
            );
        }
    }
    block([230, 57, 50], [233, 119, 50], OAK);
}
