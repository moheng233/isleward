pub use isleward_defs::material::{
    GLASS, GRASS, MATERIALS, OAK, ROCK, SOIL, STEEL_PANEL, TIMBER_PANEL,
};
use isleward_physics::CELL;
use voxel::{MaterialId, Symbol};

const DENSITIES: [f64; 256] = {
    let mut table = [1_000.; 256];
    table[21] = 7_850.; // Legacy solid steel remains distinct from cladding.
    let mut i = 0;
    while i < MATERIALS.len() {
        let spec = MATERIALS[i];
        table[spec.slot as usize] = spec.density_kg_m3;
        i += 1;
    }
    table
};

pub const fn density(MaterialId(slot): MaterialId) -> f64 {
    DENSITIES[slot as usize]
}

pub fn mass_kg(symbol: Symbol) -> f64 {
    density(MaterialId(symbol.material())) * CELL.powi(3) * symbol.state().kind().volume_fraction()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec3;
    use isleward_physics::geometry::Geometry;
    use voxel::{Shape, VoxelModel};

    #[test]
    fn workshop_mass_uses_effective_density_and_preserves_existing_slots() {
        assert_eq!(mass_kg(Symbol::AIR), 0.);
        for (material, kg) in [
            (OAK, 1.46484375),
            (TIMBER_PANEL, 0.390625),
            (STEEL_PANEL, 2.34375),
            (ROCK, 5.2734375),
            (SOIL, 3.125),
            (GRASS, 2.734375),
            (GLASS, 4.8828125),
            (21, 15.33203125),
            (31, 1.953125),
        ] {
            assert_eq!(mass_kg(Symbol::cube(material)), kg);
        }
    }

    #[test]
    fn rock_corner_batches_preserve_thirds() {
        for (shape, kg) in [
            (Shape::OuterCornerUpXPosYPos, 57_600.),
            (Shape::InnerCornerUpXPosYPos, 115_200.),
        ] {
            let symbol = Symbol::from_geometry(shape.as_u8(), ROCK);
            assert_eq!(mass_kg(symbol) * 32_768., kg);
        }
    }

    #[test]
    fn glass_mass_follows_each_oriented_shape() {
        for (shapes, fraction) in [
            (Shape::ramps().as_slice(), 0.5),
            (Shape::outer_corners().as_slice(), 1. / 3.),
            (Shape::inner_corners().as_slice(), 2. / 3.),
        ] {
            for shape in shapes {
                let glass = Symbol::from_geometry(shape.as_u8(), GLASS);
                assert_eq!(mass_kg(glass), 4.8828125 * fraction);
            }
        }
    }

    #[test]
    fn mixed_shape_estimate_matches_the_rigid_body() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        let mut estimate = 0.;
        let materials = [OAK, TIMBER_PANEL, STEEL_PANEL, ROCK, SOIL, GRASS];
        for (i, shape) in Shape::solids().into_iter().enumerate() {
            let symbol = Symbol::from_geometry(shape.as_u8(), materials[i % materials.len()]);
            edit.set(IVec3::new(i as i32 % 8, i as i32 / 8, 0), symbol)
                .unwrap();
            estimate += mass_kg(symbol);
        }
        edit.publish();
        let actual = Geometry::compile(&model.snapshot(), None, density)
            .mass()
            .kg;
        assert!((estimate - actual).abs() < 1e-10, "{estimate} vs {actual}");
    }
}
