use super::super::{CellCoord, MeshArtifact};
use bootstarp_render::scene::Bounds;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

// Entity buckets permit a complete generation to be detached without scanning
// unrelated cells. Cached counts include spare requested hash-table capacity.
pub(crate) trait CacheValue {
    fn payload_bytes(&self) -> usize;
}
impl CacheValue for Arc<MeshArtifact> {
    // Cache payload accounting must charge owned capacity, not only initialized bytes.
    #[allow(clippy::misnamed_getters)]
    fn payload_bytes(&self) -> usize {
        self.memory().owned_capacity_bytes
    }
}
impl CacheValue for super::super::ContentBaseline {
    fn payload_bytes(&self) -> usize {
        0
    }
}
pub(crate) struct EntityBucket<V> {
    entries: std::collections::HashMap<(bootstarp_render::scene::RenderHandle, CellCoord), V>,
    pub(super) payload_bytes: usize,
}
impl<V> Default for EntityBucket<V> {
    fn default() -> Self {
        Self {
            entries: Default::default(),
            payload_bytes: 0,
        }
    }
}
impl<V> EntityBucket<V> {
    pub(super) fn capacity(&self) -> usize {
        self.entries.capacity()
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
}
pub(crate) struct EntityCellMap<V> {
    buckets: std::collections::HashMap<bootstarp_render::scene::RenderHandle, EntityBucket<V>>,
    len: usize,
    capacity: usize,
}
impl<V> Default for EntityCellMap<V> {
    fn default() -> Self {
        Self {
            buckets: Default::default(),
            len: 0,
            capacity: 0,
        }
    }
}
impl<V: CacheValue> EntityCellMap<V> {
    pub(crate) fn new() -> Self {
        Self::default()
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
    // Outer entries contain an owned inner table; eight slots conservatively
    // account for each outer bucket in the existing slot-byte admission model.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity + 8 * self.buckets.capacity()
    }
    pub(crate) fn get(
        &self,
        key: &(bootstarp_render::scene::RenderHandle, CellCoord),
    ) -> Option<&V> {
        self.buckets.get(&key.0)?.entries.get(key)
    }
    pub(crate) fn contains_key(
        &self,
        key: &(bootstarp_render::scene::RenderHandle, CellCoord),
    ) -> bool {
        self.get(key).is_some()
    }
    pub(crate) fn insert(
        &mut self,
        key: (bootstarp_render::scene::RenderHandle, CellCoord),
        value: V,
    ) -> Option<V> {
        let bucket = self.buckets.entry(key.0).or_default();
        self.capacity -= bucket.capacity();
        bucket.payload_bytes += value.payload_bytes();
        let old = bucket.entries.insert(key, value);
        if let Some(old) = &old {
            bucket.payload_bytes -= old.payload_bytes();
        } else {
            self.len += 1;
        }
        self.capacity += bucket.capacity();
        old
    }
    pub(crate) fn remove(
        &mut self,
        key: &(bootstarp_render::scene::RenderHandle, CellCoord),
    ) -> Option<V> {
        let bucket = self.buckets.get_mut(&key.0)?;
        let old = bucket.entries.remove(key)?;
        bucket.payload_bytes -= old.payload_bytes();
        self.len -= 1;
        Some(old)
    }
    pub(crate) fn entity_iter(
        &self,
        entity: bootstarp_render::scene::RenderHandle,
    ) -> impl Iterator<Item = (&(bootstarp_render::scene::RenderHandle, CellCoord), &V)> {
        self.buckets
            .get(&entity)
            .into_iter()
            .flat_map(|bucket| bucket.entries.iter())
    }
    pub(crate) fn retain_entity(
        &mut self,
        entity: bootstarp_render::scene::RenderHandle,
        mut keep: impl FnMut(&(bootstarp_render::scene::RenderHandle, CellCoord), &mut V) -> bool,
    ) {
        if let Some(bucket) = self.buckets.get_mut(&entity) {
            bucket.entries.retain(|key, value| {
                if keep(key, value) {
                    true
                } else {
                    self.len -= 1;
                    bucket.payload_bytes -= value.payload_bytes();
                    false
                }
            });
        }
    }
    // Global spare capacity cannot admit growth in a different entity's table.
    pub(crate) fn growth_bytes(
        &self,
        entity: bootstarp_render::scene::RenderHandle,
        additional: usize,
        slot_bytes: usize,
    ) -> usize {
        if additional == 0 {
            return 0;
        }
        let bucket = self.buckets.get(&entity);
        let inner = super::super::VoxelScene::hash_growth_bytes(
            bucket.map_or(0, |b| b.capacity()),
            bucket.map_or(0, |b| b.len()).saturating_add(additional),
            slot_bytes,
        );
        inner.saturating_add(self.outer_growth_bytes(entity, slot_bytes))
    }
    pub(super) fn outer_growth_bytes(
        &self,
        entity: bootstarp_render::scene::RenderHandle,
        slot_bytes: usize,
    ) -> usize {
        super::super::VoxelScene::hash_growth_bytes(
            self.buckets.capacity(),
            self.buckets.len() + usize::from(!self.buckets.contains_key(&entity)),
            8 * slot_bytes,
        )
    }
    pub(crate) fn entity_len(&self, entity: bootstarp_render::scene::RenderHandle) -> usize {
        self.buckets.get(&entity).map_or(0, |bucket| bucket.len())
    }
    pub(super) fn take_entity(
        &mut self,
        entity: bootstarp_render::scene::RenderHandle,
    ) -> EntityBucket<V> {
        let bucket = self.buckets.remove(&entity).unwrap_or_default();
        self.len -= bucket.len();
        self.capacity -= bucket.capacity();
        bucket
    }
    pub(super) fn put_entity(
        &mut self,
        entity: bootstarp_render::scene::RenderHandle,
        bucket: EntityBucket<V>,
    ) {
        assert!(!self.buckets.contains_key(&entity));
        self.len += bucket.len();
        self.capacity += bucket.capacity();
        self.buckets.insert(entity, bucket);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Ordered(f64);
impl Eq for Ordered {}
impl PartialOrd for Ordered {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ordered {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Coordinate-ordered storage. Lookup and delta updates are O(log N); iteration is
/// stable. Legacy ordinal indexing is O(N), and should not be used for lookup.
#[derive(Default)]
pub struct CellStore {
    cells: BTreeMap<[i32; 3], Arc<MeshArtifact>>,
    extrema: [BTreeSet<(Ordered, [i32; 3])>; 6],
    artifact_bytes: usize,
    publication_stamp: u64,
}
impl CellStore {
    pub fn len(&self) -> usize {
        self.cells.len()
    }
    /// Pair with the owning geometry handle; neither that handle nor the model
    /// revision necessarily changes when an incremental commit updates this store.
    pub(crate) fn publication_stamp(&self) -> u64 {
        self.publication_stamp
    }
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
    pub fn iter(&self) -> std::collections::btree_map::Values<'_, [i32; 3], Arc<MeshArtifact>> {
        self.cells.values()
    }
    pub fn lookup(&self, cell: CellCoord) -> Option<&Arc<MeshArtifact>> {
        self.cells.get(&cell.0.to_array())
    }
    pub fn get(&self, index: usize) -> Option<&Arc<MeshArtifact>> {
        self.iter().nth(index)
    }
    pub fn artifact_bytes(&self) -> usize {
        self.artifact_bytes
    }
    /// Conservative requested metadata allowance for B-tree entries (including
    /// partially filled nodes); allocator rounding and Arc headers excluded.
    pub fn metadata_bytes_for(len: usize) -> usize {
        len.saturating_add(1).saturating_mul(4096)
    }
    pub fn owned_capacity_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + Self::metadata_bytes_for(self.len()) + self.artifact_bytes
    }
    pub fn bounds(&self) -> Option<Bounds> {
        if self.is_empty() {
            return None;
        }
        Some(Bounds {
            min: glam::DVec3::from_array(std::array::from_fn(|axis| {
                self.extrema[axis].first().unwrap().0.0
            })),
            max: glam::DVec3::from_array(std::array::from_fn(|axis| {
                self.extrema[axis + 3].last().unwrap().0.0
            })),
        })
    }
    fn endpoints(artifact: &MeshArtifact) -> [f64; 6] {
        let bounds = artifact
            .bounds()
            .expect("CellStore only contains nonempty artifacts");
        let origin = artifact.cell.origin_meters();
        let min = bounds.min + origin;
        let max = bounds.max + origin;
        [min.x, min.y, min.z, max.x, max.y, max.z]
    }
    pub(super) fn remove(&mut self, cell: CellCoord) -> Option<Arc<MeshArtifact>> {
        let key = cell.0.to_array();
        let previous = self.cells.remove(&key)?;
        self.advance_publication_stamp();
        self.artifact_bytes -= previous.memory().owned_capacity_bytes;
        for (index, value) in Self::endpoints(&previous).into_iter().enumerate() {
            self.extrema[index].remove(&(Ordered(value), key));
        }
        Some(previous)
    }
    pub(super) fn insert(&mut self, artifact: Arc<MeshArtifact>) {
        self.remove(artifact.cell);
        if artifact.is_empty() {
            return;
        }
        self.advance_publication_stamp();
        let key = artifact.cell.0.to_array();
        for (index, value) in Self::endpoints(&artifact).into_iter().enumerate() {
            self.extrema[index].insert((Ordered(value), key));
        }
        self.artifact_bytes += artifact.memory().owned_capacity_bytes;
        self.cells.insert(key, artifact);
    }
    fn advance_publication_stamp(&mut self) {
        self.publication_stamp = self
            .publication_stamp
            .checked_add(1)
            .expect("CellStore publication stamp exhausted");
    }
}
impl FromIterator<Arc<MeshArtifact>> for CellStore {
    fn from_iter<T: IntoIterator<Item = Arc<MeshArtifact>>>(iter: T) -> Self {
        let mut store = Self::default();
        for artifact in iter {
            store.insert(artifact);
        }
        store
    }
}
impl<'a> IntoIterator for &'a CellStore {
    type Item = &'a Arc<MeshArtifact>;
    type IntoIter = std::collections::btree_map::Values<'a, [i32; 3], Arc<MeshArtifact>>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl std::ops::Index<usize> for CellStore {
    type Output = Arc<MeshArtifact>;
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).expect("CellStore ordinal out of bounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bootstarp_render::scene::{LogicalEntityId, RigidPose};
    use glam::IVec3;

    struct Value(usize);
    impl CacheValue for Value {
        fn payload_bytes(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn entity_buckets_admit_their_own_growth_and_detach_without_touching_others() {
        let mut scene = super::super::super::VoxelScene::default();
        let first = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        let second = scene
            .register(LogicalEntityId(2), RigidPose::default())
            .unwrap();
        let mut map = EntityCellMap::new();
        for x in 0..128 {
            map.insert((first, CellCoord(IVec3::new(x, 0, 0))), Value(10));
        }
        map.retain_entity(first, |(_, cell), _| cell.0.x == 0);
        // A large retained table in first is not free capacity for second.
        assert!(map.capacity() > 128);
        assert!(map.growth_bytes(second, 1, 64) > 0);
        assert_eq!(map.growth_bytes(first, 1, 64), 0);
        map.insert((second, CellCoord(IVec3::ZERO)), Value(20));
        let capacity = map.capacity();
        map.retain_entity(second, |_, value| {
            assert_eq!(value.0, 20);
            true
        });
        let bucket = map.take_entity(first);
        assert_eq!(bucket.payload_bytes, 10);
        assert_eq!(bucket.len(), 1);
        assert_eq!(map.len(), 1);
        assert_eq!(map.entity_iter(second).count(), 1);
        assert_eq!(map.get(&(second, CellCoord(IVec3::ZERO))).unwrap().0, 20);
        assert_eq!(map.capacity() + bucket.capacity(), capacity);
        map.put_entity(first, bucket);
        assert_eq!(map.capacity(), capacity);
        assert_eq!(map.len(), 2);
    }
}
