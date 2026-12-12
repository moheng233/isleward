use crate::{Result, topology};
use glam::IVec3;
use std::collections::HashMap;
use voxel::{ModelVersion, SHAPE_FACES, Shape, Symbol};
use voxel_render::gpu::{
    e2_m1::{Resident, Snapshot},
    e2_resolve::{EdgeTable, Primitive},
    tree64_pool::ProbePoint,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Material {
    Empty,
    PartialAir,
    Uniform(u8),
    Mixed,
}

#[derive(Clone, Copy, Debug)]
pub struct Class {
    pub material: Material,
    pub visits: u32,
    pub air: u32,
    pub solid_zero: u32,
    pub non_full_solid: u32,
}

impl Class {
    pub fn from_cells(cells: impl IntoIterator<Item = Symbol>) -> Self {
        let mut first = None;
        let mut mixed = false;
        let (mut visits, mut air, mut solid_zero, mut non_full_solid) = (0, 0, 0, 0);
        for s in cells {
            visits += 1;
            if s.is_air() {
                air += 1;
            } else {
                let mat = s.material();
                solid_zero += u32::from(mat == 0);
                non_full_solid += u32::from(s.shape() != Shape::Full.as_u8());
                mixed |= *first.get_or_insert(mat) != mat;
            }
        }
        let material = match first {
            None => Material::Empty,
            Some(_) if air != 0 => Material::PartialAir,
            Some(_) if mixed => Material::Mixed,
            Some(m) => Material::Uniform(m),
        };
        Self {
            material,
            visits,
            air,
            solid_zero,
            non_full_solid,
        }
    }
}

pub fn cells(p: Primitive) -> impl Iterator<Item = IVec3> {
    let (u, v, width, height) = if let Some(q) = p.quad() {
        let [_, u, v] = q.axes();
        (u, v, q.width, q.height)
    } else {
        (0, 1, 1, 1)
    };
    (0..width * height).map(move |i| {
        let mut at = p.source();
        at[u] += i % width;
        at[v] += i / width;
        at
    })
}

pub fn contains(p: Primitive, at: IVec3) -> bool {
    let d = at - p.source();
    p.quad().map_or(d == IVec3::ZERO, |q| {
        let [a, u, v] = q.axes();
        d[a] == 0 && (0..q.width).contains(&d[u]) && (0..q.height).contains(&d[v])
    })
}

pub fn chunk(at: IVec3, side: i32) -> IVec3 {
    at.map(|x| x.div_euclid(side))
}

fn key(p: Primitive) -> (u32, u32, bool) {
    (p.physical, p.word, p.slope)
}

fn full_face_masks() -> [u8; 32] {
    std::array::from_fn(|shape| {
        (0..6).fold(0, |bits, dir| {
            bits | (u8::from(SHAPE_FACES[shape].axis_face_area(dir) == 1.0) << dir)
        })
    })
}

fn source_matches(p: Primitive, s: Symbol, full: &[u8; 32]) -> bool {
    let shape = s.shape();
    if shape == Shape::Air.as_u8()
        || Shape::from_u8(shape).is_none()
        || s.0 & !(Symbol::SHAPE_MASK | Symbol::MATERIAL_MASK) != 0
    {
        return false;
    }
    if let Some(q) = p.quad() {
        full[shape as usize] & (1 << q.dir) != 0
    } else {
        shape == ((p.word >> 12) & 31) as u8
    }
}

pub struct Catalog {
    pub entity: usize,
    pub revision: u64,
    pub primitives: Vec<Primitive>,
    pub classes: Vec<Class>,
    pub topology: Vec<topology::Cuts>,
    pub topology_audit: topology::Audit,
    pub edge_stats: voxel_render::gpu::e2_resolve::EdgeStats,
    index: HashMap<(u32, u32, bool), usize>,
}

impl Catalog {
    pub fn read(
        resident: &Resident,
        snap: &Snapshot,
        authority: &ModelVersion,
        entity: usize,
        edges: &EdgeTable,
    ) -> Result<Self> {
        let rev = authority.version();
        if resident.revision() != rev || resident.tree().revision() != rev || snap.revision != rev {
            return Err("mesh, tree and authority revisions differ".into());
        }
        let mut primitives = Vec::with_capacity(edges.primitive_count);
        let mut index = HashMap::with_capacity(edges.primitive_count);
        for (&coord, slot) in &snap.slots {
            let quads = slot
                .directions
                .iter()
                .map(|&n| usize::from(n))
                .sum::<usize>();
            if quads + slot.slopes as usize != slot.words.len() {
                return Err(format!("bad primitive counts at {coord:?}").into());
            }
            for (i, &word) in slot.words.iter().enumerate() {
                let p = Primitive {
                    entity: entity as u32,
                    node_cell: IVec3::from_array(coord) * 16,
                    word,
                    slope: i >= quads,
                    address: 0,
                    physical: slot.physical_id.checked_sub(1).ok_or("bad physical slot")?,
                };
                if p.normal().is_none() || index.insert(key(p), primitives.len()).is_some() {
                    return Err(format!("unknown or duplicate primitive in slot: {p:?}").into());
                }
                if !cells(p).all(|at| chunk(at, 8) == chunk(p.source(), 8)) {
                    return Err(format!("primitive crosses its source Chunk8: {p:?}").into());
                }
                primitives.push(p);
            }
        }
        if primitives.len() != edges.primitive_count {
            return Err("published primitive total != edge table total".into());
        }

        // Every source-cell incidence uses real GPU root traversal of the same
        // Resident. Preserve incidences (a cell can feed several faces).
        let tree = resident.tree();
        let full_face = full_face_masks();
        let mut classes = Vec::with_capacity(primitives.len());
        for batch in primitives.chunks(4096) {
            let points: Vec<_> = batch
                .iter()
                .copied()
                .flat_map(cells)
                .map(ProbePoint::tree)
                .collect();
            let probe = tree.new_probe(&points)?;
            let values = tree.query(&probe)?;
            if values.len() != points.len() {
                return Err("tree query length differs".into());
            }
            let mut next = values.into_iter();
            for &p in batch {
                let mut bad = None;
                let mut bad_shape = None;
                let class = Class::from_cells(cells(p).map(|at| {
                    let value = next
                        .next()
                        .expect("query positions match their construction");
                    let cpu = authority.symbol_at(at);
                    if value.revision() != rev || value.raw != u32::from(cpu.0) {
                        bad = Some((at, value, cpu));
                    }
                    let raw = Symbol(value.raw as u16);
                    if !source_matches(p, raw, &full_face) {
                        bad_shape = Some((at, raw));
                    }
                    raw
                }));
                if let Some((at, gpu, cpu)) = bad {
                    return Err(format!("root/authority mismatch entity={entity} rev={rev} at={at:?} gpu={gpu:?} cpu={cpu:?}").into());
                }
                if let Some((at, raw)) = bad_shape {
                    return Err(format!("missing, invalid or incompatible source face entity={entity} rev={rev} at={at:?} symbol={raw:?} primitive={p:?}").into());
                }
                classes.push(class);
            }
        }
        let (topology, topology_audit) = topology::analyze(&primitives)?;
        if primitives.iter().filter(|p| !p.slope).count() as u64 != edges.stats.quads
            || topology
                .iter()
                .map(|s| u64::from(s.old_a.count_ones()))
                .sum::<u64>()
                != edges.stats.coplanar_edges
            || topology
                .iter()
                .map(|s| u64::from(s.old_non.count_ones()))
                .sum::<u64>()
                != edges.stats.noncoplanar_t_edges
        {
            return Err(format!(
                "independent interval analysis does not reproduce original edge eligibility: {:?}",
                edges.stats
            )
            .into());
        }
        Ok(Self {
            entity,
            revision: rev,
            primitives,
            classes,
            topology,
            topology_audit,
            edge_stats: edges.stats,
            index,
        })
    }

    pub fn index(&self, p: Primitive) -> Result<usize> {
        let i = *self
            .index
            .get(&key(p))
            .ok_or("frame primitive omitted from the published catalog")?;
        if self.primitives[i] != (Primitive { address: 0, ..p }) {
            return Err("frame primitive differs from the published catalog".into());
        }
        Ok(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equality_is_material_only_and_air_is_not_material_zero() {
        assert_eq!(
            Class::from_cells([Symbol::new(1, 7), Symbol::new(2, 7)]).material,
            Material::Uniform(7)
        );
        assert_eq!(
            Class::from_cells([Symbol::new(1, 7), Symbol::new(1, 8)]).material,
            Material::Mixed
        );
        let solid_zero = Symbol::new(1, 0);
        let air = Symbol::new(0, 0);
        assert_eq!(
            Class::from_cells([solid_zero]).material,
            Material::Uniform(0)
        );
        assert_eq!(Class::from_cells([solid_zero]).solid_zero, 1);
        assert_eq!(Class::from_cells([air]).material, Material::Empty);
        assert_eq!(
            Class::from_cells([air, solid_zero]).material,
            Material::PartialAir
        );
    }

    #[test]
    fn full_half_open_face_is_independent_of_normal_sign_and_handles_negative_cells() {
        for dir in 0..6 {
            let p = Primitive {
                entity: 0,
                node_cell: IVec3::splat(-16),
                word: 6 | (7 << 4) | (5 << 8) | (1 << 12) | (2 << 15) | (dir << 18),
                slope: false,
                address: 0,
                physical: 0,
            };
            let at: Vec<_> = cells(p).collect();
            let [a, u, v] = p.quad().unwrap().axes();
            assert_eq!(at.len(), 6);
            assert!(at.iter().all(|&i| contains(p, i) && i[a] == p.source()[a]));
            assert_eq!(at[5][u], p.source()[u] + 1);
            assert_eq!(at[5][v], p.source()[v] + 2);
            assert!(!contains(p, at[5] + IVec3::AXES[u]));
        }
        assert_eq!(chunk(IVec3::new(-9, -8, -1), 8), IVec3::new(-2, -1, -1));
    }

    #[test]
    fn rectangle_requires_a_valid_full_directional_face_not_a_full_cube() {
        let masks = full_face_masks();
        let ramp = Shape::RampUpXPos.as_u8();
        assert_ne!(masks[ramp as usize], 0);
        assert_ne!(masks[ramp as usize], 0b11_1111);
        for dir in 0..6 {
            let p = Primitive {
                entity: 0,
                node_cell: IVec3::ZERO,
                word: dir << 18,
                slope: false,
                address: 0,
                physical: 0,
            };
            assert_eq!(
                source_matches(p, Symbol::new(ramp, 7), &masks),
                masks[ramp as usize] & (1 << dir) != 0
            );
            assert!(source_matches(
                p,
                Symbol::new(Shape::Full.as_u8(), 7),
                &masks
            ));
            for invalid in [
                Symbol::AIR,
                Symbol::new(0, 7),
                Symbol::new(31, 7),
                Symbol(0x8001),
            ] {
                assert!(!source_matches(p, invalid, &masks));
            }
        }
    }
}
