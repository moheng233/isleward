use crate::Result;
use glam::IVec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use voxel_render::gpu::{
    e2_m1::{DirtySet, Snapshot, StoreConfig},
    e2_resolve::{Primitive, r2},
};

const GEOMETRY_MASK: u32 = (1 << 23) - 1;

pub(crate) const CONFIGS: [StoreConfig; 2] = [StoreConfig::ISLAND, StoreConfig::SHIP];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Quad,
    Template,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity {
    owner: r2::ChunkKey,
    geometry: u32,
    kind: Kind,
}

impl Identity {
    fn read(p: Primitive) -> Self {
        let source = p.source().to_array();
        Self {
            owner: r2::ChunkKey {
                domain: r2::Domain {
                    entity: p.entity,
                    lod: 0,
                },
                at: source.map(|v| v.div_euclid(8)),
            },
            geometry: p.word & GEOMETRY_MASK,
            kind: if p.slope { Kind::Template } else { Kind::Quad },
        }
    }

    fn key(self) -> r2::PrimitiveKey {
        r2::PrimitiveKey {
            owner: self.owner,
            // Distinct fields: bit 23 is not in the geometry key. The upper
            // nine published bits are material metadata, not geometry.
            local: self.geometry | (u32::from(self.kind == Kind::Template) << 23),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Bound {
    pub key: r2::PrimitiveKey,
    pub published: Primitive,
    quad_or_template: r2::Primitive,
}

impl Bound {
    fn decode(p: Primitive) -> Result<Self> {
        let identity = Identity::read(p);
        let source = p.source();
        let shape = if let Some(q) = p.quad() {
            r2::Shape::Quad {
                dir: q.dir.try_into()?,
                width: q.width.try_into()?,
                height: q.height.try_into()?,
            }
        } else {
            let [a, b, c] = p
                .triangle()
                .ok_or("unrecognized published template")?
                .map(|v| (v - source).to_array());
            let unit = |[x, y, z]: [i32; 3]| -> Result<r2::LocalPoint> {
                Ok([x.try_into()?, y.try_into()?, z.try_into()?])
            };
            r2::Shape::Template([unit(a)?, unit(b)?, unit(c)?])
        };
        Ok(Self {
            key: identity.key(),
            published: p,
            quad_or_template: r2::Primitive {
                source: source.to_array(),
                shape,
            },
        })
    }

    pub fn base(self) -> Result<r2::Triangulation> {
        Ok(self.quad_or_template.triangulate(r2::EdgeMasks::NONE)?)
    }
}

pub(crate) struct Catalog {
    pub entity: usize,
    pub revision: u64,
    pub published: Vec<Bound>,
    owners: BTreeMap<r2::ChunkKey, Vec<r2::Input>>,
    indices: HashMap<r2::PrimitiveKey, usize>,
}

impl Catalog {
    pub fn read(entity: usize, snap: &Snapshot) -> Result<Self> {
        let config = CONFIGS[entity];
        let mut out = Self {
            entity,
            revision: snap.revision,
            published: Vec::new(),
            owners: BTreeMap::new(),
            indices: HashMap::new(),
        };
        let mut physical_ids = BTreeSet::new();
        for (&node, slot) in &snap.slots {
            if slot.physical_id == 0
                || slot.physical_id > config.slots
                || !physical_ids.insert(slot.physical_id)
            {
                return Err(format!(
                    "invalid or duplicate physical slot for entity {entity} node {node:?}"
                )
                .into());
            }
            let counts = slot.directions.map(usize::from);
            let quad = counts.iter().sum::<usize>();
            if quad + usize::try_from(slot.slopes)? != slot.words.len() {
                return Err(format!(
                    "published geometry length mismatch: entity {entity} node {node:?}"
                )
                .into());
            }
            let end = node.map(|x| x.checked_mul(16).ok_or("Node16 coordinate overflow"));
            let [x, y, z] = end;
            let node_cell = IVec3::new(x?, y?, z?);
            for (local, &word) in slot.words.iter().enumerate() {
                let slope = local >= quad;
                if !slope {
                    let mut next = 0;
                    let dir = counts
                        .iter()
                        .position(|&n| {
                            next += n;
                            local < next
                        })
                        .ok_or("missing quad direction run")?;
                    if dir != ((word >> 18) & 7) as usize {
                        return Err(format!("word/slot direction mismatch: entity {entity} node {node:?} word {word:08x}").into());
                    }
                }
                let original = Primitive {
                    entity: entity.try_into()?,
                    node_cell,
                    word,
                    slope,
                    // Only the GPU frame directory supplies an address. Do
                    // not masquerade a synthetic record as an address audit.
                    address: 0,
                    physical: slot.physical_id - 1,
                };
                let b = Bound::decode(original)?;
                if out.indices.insert(b.key, out.published.len()).is_some() {
                    return Err(format!("duplicate published logical geometry {original:?}").into());
                }
                out.owners.entry(b.key.owner).or_default().push(r2::Input {
                    local: b.key.local,
                    primitive: b.quad_or_template,
                });
                out.published.push(b);
            }
        }
        for ps in out.owners.values_mut() {
            ps.sort_unstable_by_key(|p| p.local);
        }
        Ok(out)
    }

    /// `p` must come from decode_map of this same generation, which verifies
    /// the physical address and in-slot order. Bind without changing ordinal.
    pub fn bind(&self, p: Primitive) -> Result<(usize, Bound)> {
        let key = Identity::read(p).key();
        let i = *self
            .indices
            .get(&key)
            .ok_or("prefix primitive not published")?;
        let b = self.published[i];
        if p.entity != b.published.entity
            || p.physical != b.published.physical
            || p.node_cell != b.published.node_cell
            || p.slope != b.published.slope
            || p.word != b.published.word
        {
            return Err(format!(
                "prefix/published generation mismatch: frame={p:?}, published={:?}",
                b.published
            )
            .into());
        }
        Ok((i, b))
    }

    pub fn chunks(&self) -> impl Iterator<Item = r2::ChunkUpdate<'_>> {
        self.owners
            .iter()
            .map(|(&owner, primitives)| r2::ChunkUpdate { owner, primitives })
    }

    pub fn update(&self, owner: r2::ChunkKey) -> r2::ChunkUpdate<'_> {
        r2::ChunkUpdate {
            owner,
            primitives: self.owners.get(&owner).map_or(&[], Vec::as_slice),
        }
    }

    pub fn owner_has_geometry(&self, owner: r2::ChunkKey) -> bool {
        self.owners.contains_key(&owner)
    }

    pub fn has(&self, key: r2::PrimitiveKey) -> bool {
        self.indices.contains_key(&key)
    }

    pub fn diff_owners(&self, next: &Self) -> BTreeSet<r2::ChunkKey> {
        self.owners
            .keys()
            .chain(next.owners.keys())
            .copied()
            .filter(|&owner| {
                let a = self.update(owner).primitives;
                let b = next.update(owner).primitives;
                a.len() != b.len()
                    || a.iter()
                        .zip(b)
                        .any(|(a, b)| a.local != b.local || a.primitive != b.primitive)
            })
            .collect()
    }
}

pub(crate) fn dispatched_owners(dirty: &DirtySet, entity: usize) -> Result<BTreeSet<r2::ChunkKey>> {
    let mut out = BTreeSet::new();
    let domain = r2::Domain {
        entity: entity.try_into()?,
        lod: 0,
    };
    for at in &dirty.node16 {
        let [x, y, z] = at.map(|x| x.checked_mul(2).ok_or("edit Node16 coordinate overflow"));
        let [x, y, z] = [x?, y?, z?];
        for i in 0..8 {
            out.insert(r2::ChunkKey {
                domain,
                at: [x + (i & 1), y + ((i >> 1) & 1), z + (i >> 2)],
            });
        }
    }
    if out.len() != dirty.dispatched_chunks() {
        return Err("duplicate edit Node16 dispatch".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r2_key_keeps_kind_and_ignores_only_material_lane() {
        let p = Primitive {
            entity: 7,
            node_cell: IVec3::new(-16, -32, 0),
            word: 0x0077_8abc,
            slope: false,
            address: 12,
            physical: 9,
        };
        let key = |p| Identity::read(p).key();
        let a = key(p);
        assert_eq!(
            a,
            key(Primitive {
                word: p.word | 0xff80_0000,
                address: 1,
                physical: 0,
                ..p
            })
        );
        assert_ne!(a, key(Primitive { slope: true, ..p }));
        assert_ne!(
            a,
            key(Primitive {
                word: p.word ^ (1 << 22),
                ..p
            })
        );
        assert_ne!(a, key(Primitive { entity: 4, ..p }));
        assert_ne!(
            a,
            key(Primitive {
                node_cell: p.node_cell + IVec3::X * 16,
                ..p
            })
        );
    }
}
