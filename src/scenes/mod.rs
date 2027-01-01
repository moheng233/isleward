use isleward_logic::material::{GLASS, GRASS, OAK, ROCK, SOIL, STEEL_PANEL, TIMBER_PANEL};
use isleward_render::{Material, Surface, Tile, TileMapping};

pub mod fittings;
pub mod forest;
pub mod hud;
pub mod yard;

const fn tiled(
    slot: u8,
    color: [f32; 3],
    period_voxels: u32,
    mapping: TileMapping,
    sheen: f32,
    png: &'static [u8],
) -> Material {
    Material {
        slot,
        color,
        surface: Surface::Tiled {
            tile: Tile::SrgbPng(png),
            period_voxels,
            mapping,
            sheen,
        },
    }
}

pub const MATERIALS: [(Material, &str); isleward_logic::material::MATERIALS.len()] = [
    (
        tiled(
            OAK,
            [0.38, 0.1115, 0.0381],
            16,
            TileMapping::Repeat,
            0.,
            include_bytes!("../../assets/materials/oak-solid.png"),
        ),
        "实木",
    ),
    (
        tiled(
            TIMBER_PANEL,
            [0.68, 0.3386, 0.0948],
            16,
            TileMapping::Repeat,
            0.025,
            include_bytes!("../../assets/materials/timber-panel.png"),
        ),
        "木结构",
    ),
    (
        tiled(
            STEEL_PANEL,
            [0.0696, 0.1509, 0.2546],
            16,
            TileMapping::Repeat,
            0.28,
            include_bytes!("../../assets/materials/steel-panel.png"),
        ),
        "钢结构",
    ),
    (
        tiled(
            ROCK,
            [0.1924, 0.2282, 0.276],
            32,
            TileMapping::MirrorPatchesU,
            0.,
            include_bytes!("../../assets/materials/rock.png"),
        ),
        "岩石",
    ),
    (
        tiled(
            SOIL,
            [0.3371, 0.1386, 0.0764],
            32,
            TileMapping::MirrorPatchesU,
            0.,
            include_bytes!("../../assets/materials/soil.png"),
        ),
        "泥土",
    ),
    (
        tiled(
            GRASS,
            [0.1922, 0.4372, 0.0797],
            32,
            TileMapping::QuarterTurnPatches,
            0.,
            include_bytes!("../../assets/materials/grass.png"),
        ),
        "草块",
    ),
    (
        Material {
            slot: GLASS,
            color: [0.18, 0.58, 0.74],
            surface: Surface::Glass,
        },
        "玻璃",
    ),
];

pub fn scene_materials() -> Vec<Material> {
    MATERIALS
        .into_iter()
        .map(|(material, _)| material)
        .chain([
            Material::solid(21, [0.31, 0.36, 0.40]),
            Material::solid(24, [0.85, 0.17, 0.09]),
            Material::solid(25, [0.06, 0.41, 0.61]),
            Material::solid(26, [0.90, 0.65, 0.07]),
            Material::solid(27, [0.67, 0.75, 0.77]),
            Material::solid(28, [0.96, 0.85, 0.30]),
            Material::solid(29, [0.07, 0.28, 0.11]),
            Material::solid(30, [0.08, 0.60, 0.73]),
            Material::solid(31, [1., 0.45, 0.08]),
            Material::solid(32, [0.52, 0.62, 0.67]),
        ])
        .collect()
}

#[test]
fn construction_library_matches_registered_materials_without_scenery_paint() {
    use std::collections::BTreeSet;
    let expected = isleward_logic::material::MATERIALS.map(|spec| spec.slot);
    let actual = MATERIALS.map(|(m, _)| m.slot);
    assert_eq!(actual, expected);
    let scene = scene_materials();
    let slots: BTreeSet<_> = scene.iter().map(|m| m.slot).collect();
    assert_eq!(slots.len(), scene.len());
    for (m, _) in MATERIALS {
        assert!(slots.contains(&m.slot));
        let expected = match m.slot {
            GLASS => {
                assert!(matches!(m.surface, Surface::Glass));
                assert_eq!(m.color, [0.18, 0.58, 0.74]);
                continue;
            }
            ROCK | SOIL => (32, TileMapping::MirrorPatchesU),
            GRASS => (32, TileMapping::QuarterTurnPatches),
            _ => (16, TileMapping::Repeat),
        };
        assert!(matches!(
            m.surface,
            Surface::Tiled {
                tile: Tile::SrgbPng(_),
                period_voxels,
                mapping,
                ..
            } if (period_voxels, mapping) == expected
        ));
    }
}
