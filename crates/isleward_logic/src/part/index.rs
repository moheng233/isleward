use super::{CellBox, MeterBox, PartInstance, PartKey};
use glam::IVec3;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use voxel::{BLOCK_SIZE, ModelVersion, Slot, model::I3Ops};

// Broad shapes fall back to exact tests instead of filling an unbounded grid.
pub(crate) const MAX_BUCKETS: usize = 4096;

#[derive(Clone, Copy)]
pub(crate) struct Blocks {
    first: IVec3,
    last: IVec3,
}

impl From<CellBox> for Blocks {
    fn from(b: CellBox) -> Self {
        Self {
            first: b.min.block(),
            last: (b.max - IVec3::ONE).block(),
        }
    }
}

impl From<MeterBox> for Blocks {
    fn from(b: MeterBox) -> Self {
        Self {
            first: b.min.floor().as_ivec3() >> 2,
            last: b.max.map(f64::next_down).floor().as_ivec3() >> 2,
        }
    }
}

impl Blocks {
    pub(crate) fn count(self) -> usize {
        (self.last - self.first + IVec3::ONE)
            .to_array()
            .into_iter()
            .fold(1usize, |n, edge| n.saturating_mul(edge as usize))
    }

    pub(crate) fn contains(self, block: IVec3) -> bool {
        self.first.cmple(block).all() && self.last.cmpge(block).all()
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = IVec3> {
        let Self { first, last } = self;
        (first.z..=last.z).flat_map(move |z| {
            (first.y..=last.y)
                .flat_map(move |y| (first.x..=last.x).map(move |x| IVec3::new(x, y, z)))
        })
    }

    pub(crate) fn x_range(self) -> std::ops::RangeInclusive<[i32; 3]> {
        [self.first.x, i32::MIN, i32::MIN]..=[self.last.x, i32::MAX, i32::MAX]
    }
}

fn spans(part: &PartInstance) -> impl Iterator<Item = Blocks> {
    part.occupancy()
        .map(Blocks::from)
        .chain(part.collision().chain(part.pickup()).map(Blocks::from))
}

type BlockKey = [i32; 3];
type Bucket = BTreeSet<PartKey>;
type Region = BTreeMap<BlockKey, Arc<Bucket>>;

#[derive(Clone, Default)]
pub(crate) struct Directory {
    pages: BTreeMap<u64, Arc<BTreeMap<PartKey, PartInstance>>>,
    regions: BTreeMap<BlockKey, Arc<Region>>,
    large: Arc<Bucket>,
    len: usize,
}

impl Directory {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn get(&self, key: PartKey) -> Option<&PartInstance> {
        self.pages.get(&(key.0 >> 8))?.get(&key)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PartInstance> {
        self.pages.values().flat_map(|p| p.values())
    }

    pub fn in_block(&self, block: IVec3) -> impl Iterator<Item = &PartInstance> {
        let local = self
            .regions
            .get(&block.region().to_array())
            .and_then(|region| region.get(&block.to_array()))
            .into_iter()
            .flat_map(|keys| keys.iter());
        local.map(|&k| self.get(k).unwrap()).chain(
            self.large
                .iter()
                .map(|&k| self.get(k).unwrap())
                .filter(move |p| spans(p).any(|s| s.contains(block))),
        )
    }

    fn overlapping(&self, blocks: Blocks, mut test: impl FnMut(&PartInstance) -> bool) -> bool {
        if blocks.count() > MAX_BUCKETS {
            return self.iter().any(test);
        }
        blocks.iter().any(|b| self.in_block(b).any(&mut test))
    }

    pub fn overlaps(&self, bounds: CellBox) -> bool {
        self.overlapping(bounds.into(), |p| {
            p.occupancy().any(|b| b.intersects(bounds))
        })
    }

    pub(crate) fn visit_occupied(&self, bounds: CellBox, mut visit: impl FnMut(PartKey, CellBox)) {
        if self.len == 0 {
            return;
        }
        let blocks = Blocks::from(bounds);
        let mut keys = BTreeSet::new();
        if blocks.count() <= MAX_BUCKETS {
            for block in blocks.iter() {
                if let Some(bucket) = self
                    .regions
                    .get(&block.region().to_array())
                    .and_then(|region| region.get(&block.to_array()))
                {
                    keys.extend(bucket.iter().copied());
                }
            }
        } else {
            let regions = Blocks {
                first: blocks.first.region(),
                last: blocks.last.region(),
            };
            for (coord, region) in self.regions.range(regions.x_range()) {
                if !regions.contains((*coord).into()) {
                    continue;
                }
                for (block, bucket) in region.range(blocks.x_range()) {
                    if blocks.contains((*block).into()) {
                        keys.extend(bucket.iter().copied());
                    }
                }
            }
        }
        for key in keys.into_iter().chain(self.large.iter().copied()) {
            for intersection in self
                .get(key)
                .unwrap()
                .occupancy()
                .filter_map(|b| b.intersection(bounds))
            {
                visit(key, intersection);
            }
        }
    }

    pub fn collisions(&self, bounds: MeterBox) -> Vec<PartKey> {
        if !bounds.min.is_finite() || !bounds.max.is_finite() || !bounds.min.cmplt(bounds.max).all()
        {
            return Vec::new();
        }
        let mut found = BTreeSet::new();
        self.overlapping(bounds.into(), |p| {
            if p.collision().any(|b| b.intersects(bounds)) {
                found.insert(p.key());
            }
            false
        });
        found.into_iter().collect()
    }

    fn update_index(&mut self, part: &PartInstance, insert: bool) {
        let key = part.key();
        if spans(part).fold(0usize, |n, b| n.saturating_add(b.count())) > MAX_BUCKETS {
            let large = Arc::make_mut(&mut self.large);
            if insert {
                large.insert(key);
            } else {
                large.remove(&key);
            }
            return;
        }
        for block in spans(part).flat_map(Blocks::iter) {
            let r = block.region().to_array();
            let b = block.to_array();
            if insert {
                let region = Arc::make_mut(self.regions.entry(r).or_default());
                Arc::make_mut(region.entry(b).or_default()).insert(key);
                continue;
            }
            let Some(region) = self.regions.get_mut(&r) else {
                continue;
            };
            let region = Arc::make_mut(region);
            if let Some(bucket) = region.get_mut(&b) {
                Arc::make_mut(bucket).remove(&key);
                if bucket.is_empty() {
                    region.remove(&b);
                }
            }
            if region.is_empty() {
                self.regions.remove(&r);
            }
        }
    }

    pub fn insert(&mut self, part: &PartInstance) -> Result<(), String> {
        if self.get(part.key).is_some() {
            return Err("duplicate installation".into());
        }
        if part.occupancy().any(|b| self.overlaps(b)) {
            return Err("part occupancy conflict".into());
        }
        Arc::make_mut(self.pages.entry(part.key.0 >> 8).or_default())
            .insert(part.key, part.clone());
        self.update_index(part, true);
        self.len += 1;
        Ok(())
    }

    pub fn remove(&mut self, part: &PartInstance) -> Result<(), String> {
        if !self
            .get(part.key)
            .is_some_and(|p| p.same_installation(part))
        {
            return Err("stale installation".into());
        }
        let page = part.key.0 >> 8;
        let items = Arc::make_mut(self.pages.get_mut(&page).unwrap());
        items.remove(&part.key);
        if items.is_empty() {
            self.pages.remove(&page);
        }
        self.update_index(part, false);
        self.len -= 1;
        Ok(())
    }
}

pub(crate) fn voxel_overlap(model: &ModelVersion, bounds: CellBox) -> bool {
    voxel_rows(model, Some(bounds), |_, _| true)
}

pub(crate) fn visit_voxels(
    model: &ModelVersion,
    bounds: impl Into<Option<CellBox>>,
    mut visit: impl FnMut(IVec3),
) {
    voxel_rows(model, bounds.into(), |base, mut bits| {
        while bits != 0 {
            visit(base + IVec3::X * bits.trailing_zeros() as i32);
            bits &= bits - 1;
        }
        false
    });
}

fn voxel_rows(
    model: &ModelVersion,
    bounds: Option<CellBox>,
    mut visit: impl FnMut(IVec3, u32) -> bool,
) -> bool {
    let Some(model_bounds) = model.aabb() else {
        return false;
    };
    let mut min = model_bounds.min;
    let mut max = model_bounds.max;
    if let Some(b) = bounds {
        min = min.max(b.min);
        max = max.min(b.max - IVec3::ONE);
    }
    if !min.cmple(max).all() {
        return false;
    }
    let blocks = Blocks {
        first: min.block(),
        last: max.block(),
    };
    let last = BLOCK_SIZE as i32 - 1;
    let mut overlaps = |block: IVec3, slot: &Slot| {
        let chunk = match slot {
            Slot::Empty => return false,
            Slot::Uniform(_) => None,
            Slot::Chunk(chunk) => Some(chunk),
        };
        let base = block * BLOCK_SIZE as i32;
        let lo = min.max(base).in_block();
        let hi = max.min(base + IVec3::splat(last)).in_block();
        let mask = (u32::MAX << lo.x) & (u32::MAX >> (last - hi.x));
        (lo.z..=hi.z).any(|z| {
            (lo.y..=hi.y).any(|y| {
                let hits = chunk.map_or(mask, |c| c.row_mask_xy(y as usize, z as usize) & mask);
                hits != 0 && visit(base + IVec3::new(0, y, z), hits)
            })
        })
    };
    if bounds.is_none()
        || (blocks.count() > MAX_BUCKETS && blocks.count() > model.occupied_blocks() as usize)
    {
        let mut found = false;
        model.for_each_block(|b, slot| found |= !found && blocks.contains(b) && overlaps(b, slot));
        return found;
    }
    blocks
        .iter()
        .any(|b| model.block_slot(b).is_some_and(|s| overlaps(b, s)))
}
