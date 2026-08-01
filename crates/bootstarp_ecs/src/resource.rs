//! Resource<T> 单例模式。
//!
//! hecs 无资源概念，用 query 单例实体承载（DESIGN.md §4.0）。
//! 本模块提供 `Resource<T>` 包装模式：每种资源类型对应世界中一个唯一实体。

use hecs::{Component, Entity, World};

/// 资源标记组件：承载实际数据的单例实体。
///
/// 每种 `T` 在世界中至多一个实例。
#[derive(Debug)]
pub struct Resource<T: Component>(pub T);

impl<T: Component> Resource<T> {
    /// 包装为资源。
    pub fn new(value: T) -> Self {
        Resource(value)
    }

    /// 取出内部值。
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T: Component> std::ops::Deref for Resource<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Component> std::ops::DerefMut for Resource<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// 资源访问扩展：在 [`World`] 上插入/获取/移除单例资源。
pub trait WorldResourceExt {
    /// 插入资源；若已存在同类型资源则覆盖。
    fn insert_resource<T: Component>(&mut self, value: T) -> Entity;

    /// 获取资源的不可变引用；不存在则 `None`。
    fn resource<T: Component>(&self) -> Option<hecs::Ref<'_, T>>;

    /// 获取资源的可变引用；不存在则 `None`。
    fn resource_mut<T: Component>(&mut self) -> Option<hecs::RefMut<'_, T>>;

    /// 移除资源并取出值；不存在则 `None`。
    fn remove_resource<T: Component>(&mut self) -> Option<T>;

    /// 资源是否存在。
    fn has_resource<T: Component>(&self) -> bool;
}

impl WorldResourceExt for World {
    fn insert_resource<T: Component>(&mut self, value: T) -> Entity {
        // 找现有单例实体。query::<(Entity, &T)> 迭代项为 (Entity, &T)。
        let existing: Option<Entity> = self
            .query::<(Entity, &T)>()
            .iter()
            .next()
            .map(|(e, _)| e);
        match existing {
            Some(e) => {
                // 覆盖：先移除再插入（保持组件集合一致）。
                let _ = self.remove_one::<T>(e);
                self.insert_one(e, value).expect("insert_one after remove_one");
                e
            }
            None => {
                // hecs 的 spawn 需要 DynamicBundle；单组件用单元素元组。
                self.spawn((value,))
            }
        }
    }

    fn resource<T: Component>(&self) -> Option<hecs::Ref<'_, T>> {
        let (e, _) = self.query::<(Entity, &T)>().iter().next()?;
        // World::get::<&T>(entity) 返回 Ref。
        self.get::<&T>(e).ok()
    }

    fn resource_mut<T: Component>(&mut self) -> Option<hecs::RefMut<'_, T>> {
        let e = self.query::<(Entity, &T)>().iter().next().map(|(e, _)| e)?;
        // World::get::<&mut T>(entity) 返回 RefMut。
        self.get::<&mut T>(e).ok()
    }

    fn remove_resource<T: Component>(&mut self) -> Option<T> {
        let e = self.query::<(Entity, &T)>().iter().next().map(|(e, _)| e)?;
        self.remove_one::<T>(e).ok()
    }

    fn has_resource<T: Component>(&self) -> bool {
        self.query::<(Entity, &T)>().iter().next().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Score(u32);

    #[test]
    fn insert_and_get() {
        let mut w = World::new();
        w.insert_resource(Score(7));
        assert!(w.has_resource::<Score>());
        assert_eq!(w.resource::<Score>().unwrap().0, 7);
    }

    #[test]
    fn overwrite_keeps_singleton() {
        let mut w = World::new();
        w.insert_resource(Score(1));
        w.insert_resource(Score(2));
        let count = w.query::<&Score>().iter().count();
        assert_eq!(count, 1);
        assert_eq!(w.resource::<Score>().unwrap().0, 2);
    }

    #[test]
    fn remove_resource() {
        let mut w = World::new();
        w.insert_resource(Score(9));
        let v = w.remove_resource::<Score>().unwrap();
        assert_eq!(v.0, 9);
        assert!(!w.has_resource::<Score>());
    }
}
