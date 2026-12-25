use super::*;
use isleward_logic::material::{GRASS, OAK, ROCK, STEEL_PANEL, TIMBER_PANEL};
use std::collections::BTreeMap;
use voxel::Shape;

pub(super) fn build(h: &mut Workshop) -> GameResult<DVec3> {
    let base = IVec3::new(-10, -153, -7);
    let mut batches = BTreeMap::<Symbol, Vec<IVec3>>::new();
    let bounds = Region {
        lo: IVec3::new(-19, -25, 0),
        hi: IVec3::new(18, 17, 38),
    };
    for cell in bounds.cells() {
        let symbol = block(cell);
        if symbol.is_air() {
            continue;
        }
        if cell.z == 0 {
            assert_eq!(
                h.deck().voxels.symbol_at(base + cell - IVec3::Z),
                Symbol::cube(GRASS)
            );
        }
        batches.entry(symbol).or_default().push(base + cell);
    }
    for (&symbol, cells) in &batches {
        let n = h.request(h.tick + 1, Action::Place, symbol, cells.iter().copied())?;
        assert_eq!(n, cells.len());
    }
    h.advance(h.tick + Action::Place.duration())?;
    for (symbol, cells) in batches {
        assert!(
            cells
                .into_iter()
                .all(|p| h.deck().voxels.symbol_at(p) == symbol)
        );
    }
    Ok(base.as_dvec3() / 8.)
}

fn block(IVec3 { x, y, z }: IVec3) -> Symbol {
    let side = x.max(-1 - x);
    let end = y.max(-1 - y);
    let roof = 38 - side;
    if z <= 2 && side <= 16 && (-21..=14).contains(&y) {
        return Symbol::cube(if z == 2 { TIMBER_PANEL } else { ROCK });
    }
    if y < -21 {
        return if side <= 5 && z <= (y + 25) / 2 {
            Symbol::cube(ROCK)
        } else {
            Symbol::AIR
        };
    }
    let fascia = y == -21 || y == 17;
    if z == roof || z == roof - 2 && (end > 13 || side > 15) {
        let slope = match (x < 0, z == roof) {
            (true, true) => Shape::RampUpXNeg,
            (false, true) => Shape::RampUpXPos,
            (true, false) => Shape::RampDownXPos,
            (false, false) => Shape::RampDownXNeg,
        };
        return Symbol::from_geometry(slope.as_u8(), if fascia { OAK } else { STEEL_PANEL });
    }
    if z == roof - 1 {
        return Symbol::cube(if fascia { OAK } else { STEEL_PANEL });
    }
    if z >= roof || side > 15 {
        return Symbol::AIR;
    }
    if side >= 14 && (end == 13 || y == -20) || z == 20 && y == -20 {
        return Symbol::cube(OAK);
    }
    if y == -15 && (6..=13).contains(&side) && z == 8 {
        return Symbol::cube(OAK);
    }
    if side != 15 && end != 13 || end > 13 {
        return Symbol::AIR;
    }
    if y == -14 && side < 4 && z < 18 {
        return Symbol::AIR;
    }
    if end == 13 && (1..=3).contains(&side) && (23..=28).contains(&z) {
        return Symbol::AIR;
    }
    let (window, mullion) = if side == 15 {
        ((2..=9).contains(&end), end == 6)
    } else {
        ((6..=12).contains(&side), side == 9)
    };
    if window && (9..=16).contains(&z) {
        return if z == 12 || mullion {
            Symbol::cube(OAK)
        } else {
            Symbol::AIR
        };
    }
    let frame = z == 20 || window && z == 8 || y == -14 && side == 4 || side == 0 && z > 20;
    Symbol::cube(if frame { OAK } else { TIMBER_PANEL })
}
