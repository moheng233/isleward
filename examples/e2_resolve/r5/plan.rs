//! Fixed R5 scale-fixture placement and foreground gates, independent of GPU.

pub const SCALE_COUNTS: [u32; 6] = [1, 2, 8, 32, 64, 100];
pub const WIDTH: u32 = 2560;
pub const HEIGHT: u32 = 1440;
pub const SEED: u32 = 24301;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u64)]
pub enum AssetMode {
    SharedFrozenHull,
    IndependentSmall,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u64)]
pub enum Arrangement {
    Grid,
    EqualDepthStack,
    Layered,
    MostlyOffscreen,
    AllSky,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// Leave stable ID 0 available for the optional island.
    pub stable_id: u64,
    pub asset: usize,
    pub translation_m: [f64; 3],
}

#[derive(Debug)]
pub struct Plan {
    mode: AssetMode,
    arrangement: Arrangement,
    entities: Vec<Placement>,
    unique_assets: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Winners {
    pub visible_entities: usize,
    pub pixels: u64,
    pub smallest_nonzero: Option<u64>,
}

impl Plan {
    pub fn new(
        count: u32,
        mode: AssetMode,
        arrangement: Arrangement,
    ) -> Result<Self, &'static str> {
        if !SCALE_COUNTS.contains(&count) {
            return Err("R5 scale count must be a frozen sweep point");
        }
        let grid = (1..=10)
            .find(|&x| x * x >= count)
            .ok_or("R5 grid capacity")?;
        let rows = count.div_ceil(grid);
        let (pitch_x, pitch_y, depth) = match mode {
            AssetMode::SharedFrozenHull => (48.0, 12.0, 320.0),
            AssetMode::IndependentSmall => (6.0, 5.0, 60.0),
        };
        let mut entities = Vec::new();
        entities
            .try_reserve_exact(count as usize)
            .map_err(|_| "R5 scale placements")?;
        for i in 0..count {
            let x = f64::from(i % grid) - f64::from(grid - 1) * 0.5;
            let y = f64::from(i / grid) - f64::from(rows - 1) * 0.5;
            let translation_m = match arrangement {
                Arrangement::Grid => [x * pitch_x, y * pitch_y, depth],
                Arrangement::EqualDepthStack => [0.0, 0.0, depth],
                Arrangement::Layered => [
                    x * pitch_x / 16.0,
                    y * pitch_y / 16.0,
                    depth + 9.0 * f64::from(i % 5),
                ],
                Arrangement::MostlyOffscreen if i == 0 => [0.0, 0.0, depth],
                Arrangement::MostlyOffscreen | Arrangement::AllSky => {
                    [2048.0 + f64::from(i) * pitch_x, 0.0, depth]
                }
            };
            let asset = match mode {
                AssetMode::SharedFrozenHull => 0,
                AssetMode::IndependentSmall => i as usize,
            };
            entities.push(Placement {
                stable_id: u64::from(i) + 1,
                asset,
                translation_m,
            });
        }
        let unique_assets = match mode {
            AssetMode::SharedFrozenHull => 1,
            AssetMode::IndependentSmall => count as usize,
        };
        Ok(Self {
            mode,
            arrangement,
            entities,
            unique_assets,
        })
    }

    pub fn mode(&self) -> AssetMode {
        self.mode
    }
    pub fn arrangement(&self) -> Arrangement {
        self.arrangement
    }
    pub fn entities(&self) -> &[Placement] {
        &self.entities
    }
    pub fn unique_assets(&self) -> usize {
        self.unique_assets
    }

    /// Expects actual GPU winner pixels keyed by this plan's stable order, not
    /// the submitted draw counts. Optional island pixels are supplied separately.
    pub fn check_winners(&self, counts: &[u64], island: u64) -> Result<Winners, &'static str> {
        if counts.len() != self.entities.len() {
            return Err("R5 winner counts differ from roster");
        }
        let sum = counts
            .iter()
            .try_fold(island, |a, &b| a.checked_add(b))
            .ok_or("R5 winner count overflow")?;
        if sum > u64::from(WIDTH) * u64::from(HEIGHT) {
            return Err("R5 winner counts exceed viewport");
        }
        let visible = counts.iter().filter(|&&n| n > 0).count();
        match self.arrangement {
            Arrangement::Grid if visible != self.entities.len() => {
                return Err("R5 all-visible grid lost an entity");
            }
            Arrangement::MostlyOffscreen if visible != 1 || counts[0] == 0 => {
                return Err("R5 offscreen IDs won or the front entity was absent");
            }
            Arrangement::AllSky if sum != 0 => {
                return Err("R5 all-sky fixture has a foreground pixel");
            }
            Arrangement::EqualDepthStack
                if self.mode == AssetMode::SharedFrozenHull && (visible != 1 || counts[0] == 0) =>
            {
                return Err("R5 exact-depth shared stack did not preserve draw order");
            }
            _ => {}
        }
        Ok(Winners {
            visible_entities: visible,
            pixels: sum - island,
            smallest_nonzero: counts.iter().copied().filter(|&n| n > 0).min(),
        })
    }

    /// Placement fingerprint; the model source/authority version is logged separately.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut put = |word: u64| {
            for byte in word.to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for word in [
            u64::from(SEED),
            u64::from(WIDTH),
            u64::from(HEIGHT),
            self.mode as u64,
            self.arrangement as u64,
            self.entities.len() as u64,
        ] {
            put(word);
        }
        for entity in &self.entities {
            put(entity.stable_id);
            put(entity.asset as u64);
            for pos in entity.translation_m {
                put(pos.to_bits());
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_scale_groups_really_have_one_hundred_unique_entity_slots() {
        for count in SCALE_COUNTS {
            let shared = Plan::new(count, AssetMode::SharedFrozenHull, Arrangement::Grid).unwrap();
            let unique = Plan::new(count, AssetMode::IndependentSmall, Arrangement::Grid).unwrap();
            assert_eq!(shared.unique_assets(), 1);
            assert_eq!(unique.unique_assets(), count as usize);
            assert_ne!(shared.fingerprint(), unique.fingerprint());
            for plan in [&shared, &unique] {
                assert_eq!(plan.entities().len(), count as usize);
                for (i, e) in plan.entities().iter().enumerate() {
                    assert_eq!(e.stable_id, i as u64 + 1);
                    assert_eq!(
                        e.asset,
                        if plan.mode() == AssetMode::SharedFrozenHull {
                            0
                        } else {
                            i
                        }
                    );
                    assert!(
                        !plan.entities()[..i]
                            .iter()
                            .any(|p| p.translation_m == e.translation_m)
                    );
                }
            }
        }
        assert!(Plan::new(99, AssetMode::SharedFrozenHull, Arrangement::Grid).is_err());
    }

    #[test]
    fn coverage_gate_cannot_accept_two_winners_as_one_hundred() {
        for mode in [AssetMode::SharedFrozenHull, AssetMode::IndependentSmall] {
            let grid = Plan::new(100, mode, Arrangement::Grid).unwrap();
            let mut seen = [1; 100];
            assert_eq!(grid.check_winners(&seen, 3).unwrap().visible_entities, 100);
            seen[99] = 0;
            assert!(grid.check_winners(&seen, 0).is_err());
            assert!(grid.check_winners(&[1, 1], 0).is_err());
        }
        let stack = Plan::new(
            100,
            AssetMode::SharedFrozenHull,
            Arrangement::EqualDepthStack,
        )
        .unwrap();
        let mut seen = [0; 100];
        seen[0] = 1;
        assert_eq!(
            stack.check_winners(&seen, 0).unwrap().smallest_nonzero,
            Some(1)
        );
        seen.swap(0, 99);
        assert!(stack.check_winners(&seen, 0).is_err());
        let sky = Plan::new(100, AssetMode::IndependentSmall, Arrangement::AllSky).unwrap();
        assert_eq!(sky.check_winners(&[0; 100], 0).unwrap().visible_entities, 0);
        assert!(sky.check_winners(&[0; 100], 1).is_err());
    }
}
