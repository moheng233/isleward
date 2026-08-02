//! NetId：跨世界实体标识与映射（DESIGN.md §5.5 权威声明 / §16 实体 ID 映射）。
//!
//! 三个世界的 `Entity` 互不通用：SimWorld 给每个可复制实体分配 `NetId(u32)`，
//! ClientWorld 维护 `NetId → Entity` 映射表，跨世界引用一律用 NetId
//! （含组件字段内引用）。

use bootstarp_ecs::hecs::Entity;
use bootstarp_ecs::hecs::World;

/// 网络实体 ID（SimWorld 分配，跨世界唯一）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NetId(pub u32);

impl NetId {
    /// 构造。
    pub fn new(raw: u32) -> Self {
        NetId(raw)
    }

    /// 原始值。
    pub fn raw(self) -> u32 {
        self.0
    }
}

impl bincode_next::Encode for NetId {
    fn encode<E: bincode_next::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode_next::error::EncodeError> {
        self.0.encode(encoder)
    }
}

impl<C> bincode_next::Decode<C> for NetId {
    fn decode<D: bincode_next::de::Decoder<Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode_next::error::DecodeError> {
        Ok(NetId(u32::decode(decoder)?))
    }
}

/// NetId 分配器（SimWorld 侧，单调递增）。
#[derive(Debug, Default)]
pub struct NetIdAllocator {
    next: u32,
}

impl NetIdAllocator {
    /// 新建。
    pub fn new() -> Self {
        Self::default()
    }

    /// 分配一个新 NetId。
    pub fn alloc(&mut self) -> NetId {
        let id = NetId(self.next);
        self.next = self.next.checked_add(1).expect("NetId 溢出");
        id
    }
}

/// ClientWorld 侧的 `NetId ↔ Entity` 映射表。
///
/// 快照到达时按 NetId 查/建本地实体；离开兴趣集合时 despawn 并移除映射。
#[derive(Debug, Default)]
pub struct NetIdMap {
    by_net: ahash::AHashMap<NetId, Entity>,
    by_entity: ahash::AHashMap<Entity, NetId>,
}

impl NetIdMap {
    /// 新建。
    pub fn new() -> Self {
        Self::default()
    }

    /// 查 Entity。
    pub fn entity(&self, net_id: NetId) -> Option<Entity> {
        self.by_net.get(&net_id).copied()
    }

    /// 查 NetId。
    pub fn net_id(&self, entity: Entity) -> Option<NetId> {
        self.by_entity.get(&entity).copied()
    }

    /// 绑定既有实体与 NetId（本地玩家等预置实体用）。
    pub fn bind(&mut self, net_id: NetId, entity: Entity) {
        self.by_net.insert(net_id, entity);
        self.by_entity.insert(entity, net_id);
    }

    /// 按 NetId 取或 spawn 本地实体（`bundle` 仅在首次 spawn 时使用）。
    pub fn get_or_spawn(
        &mut self,
        world: &mut World,
        net_id: NetId,
        bundle: impl bootstarp_ecs::hecs::DynamicBundle,
    ) -> Entity {
        if let Some(entity) = self.entity(net_id) {
            return entity;
        }
        let entity = world.spawn(bundle);
        self.bind(net_id, entity);
        entity
    }

    /// 移除映射并 despawn 实体（实体出范围）。
    pub fn remove_and_despawn(&mut self, world: &mut World, net_id: NetId) {
        if let Some(entity) = self.by_net.remove(&net_id) {
            self.by_entity.remove(&entity);
            let _ = world.despawn(entity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_monotonic() {
        let mut alloc = NetIdAllocator::new();
        assert_eq!(alloc.alloc(), NetId(0));
        assert_eq!(alloc.alloc(), NetId(1));
    }

    #[test]
    fn map_roundtrip() {
        let mut world = World::new();
        let mut map = NetIdMap::new();
        let e1 = map.get_or_spawn(&mut world, NetId(5), ());
        // 再次 get 复用同一实体。
        let e2 = map.get_or_spawn(&mut world, NetId(5), ());
        assert_eq!(e1, e2);
        assert_eq!(map.net_id(e1), Some(NetId(5)));
        map.remove_and_despawn(&mut world, NetId(5));
        assert_eq!(map.entity(NetId(5)), None);
    }
}
