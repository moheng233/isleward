use super::{matches_name, valid_name};

pub const GRASS: u8 = 20;
pub const OAK: u8 = 22;
pub const ROCK: u8 = 23;
pub const TIMBER_PANEL: u8 = 33;
pub const STEEL_PANEL: u8 = 34;
pub const SOIL: u8 = 35;
pub const GLASS: u8 = 36;

#[derive(Clone, Copy)]
pub struct MaterialSpec {
    pub name: &'static str,
    pub slot: u8,
    pub density_kg_m3: f64,
}

const fn spec(name: &'static str, slot: u8, density_kg_m3: f64) -> MaterialSpec {
    assert!(valid_name(name));
    assert!(density_kg_m3 > 0. && density_kg_m3.is_finite());
    MaterialSpec {
        name,
        slot,
        density_kg_m3,
    }
}

pub const MATERIALS: [MaterialSpec; 7] = [
    spec("isleward:material/oak_solid", OAK, 750.),
    spec("isleward:material/timber_panel", TIMBER_PANEL, 200.),
    spec("isleward:material/steel_panel", STEEL_PANEL, 1_200.),
    spec("isleward:material/rock", ROCK, 2_700.),
    spec("isleward:material/soil", SOIL, 1_600.),
    spec("isleward:material/grass", GRASS, 1_400.),
    spec("isleward:material/glass", GLASS, 2_500.),
];

const _: () = {
    let mut i = 0;
    while i < MATERIALS.len() {
        let a = MATERIALS[i];
        let mut j = 0;
        while j < i {
            let b = MATERIALS[j];
            assert!(a.slot != b.slot, "duplicate material slot");
            assert!(
                !matches_name(a.name.as_bytes(), b.name.as_bytes()),
                "duplicate material name"
            );
            j += 1;
        }
        i += 1;
    }
};
