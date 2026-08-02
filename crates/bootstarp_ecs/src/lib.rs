//! # bootstarp_ecs — hecs 轻量封装（无世界绑定的基础设施）
//!
//! 本 crate 只提供**与具体世界无关**的 ECS 基础设施，供下游聚合 crate（`bootstarp`）
//! 在其上定义世界、系统 trait 与 App。职责边界（DESIGN.md §12：bootstarp_ecs 零渲染依赖）：
//!
//! - **拓扑调度**：[`Schedule<C>`] / [`SystemConfig<C>`] / [`ErasedSystem<C>`] /
//!   [`Before<T>`] / [`After<T>`] / [`IntoSystemConfigs<C, M>`]，泛型于**调度上下文 `C`**。
//! - **调度上下文（组件之外的 Context）**：`C` 在每个调度刻以 `&mut C` 传给系统，
//!   承载不属于组件的外部句柄/帧数据；由驱动线程刻内构造、刻末析构，不入 World。
//! - **Resource**：hecs 无资源概念，用 query 单例实体承载（`Resource<T>` + [`WorldResourceExt`]）。
//! - **事件**：[`GameEvent`] 双通道 + [`Events<T>`] 手动 drain。
//! - **固定 tick 时钟**：[`TickClock`]（sleep 至下一 tick，无累积器）。
//! - **通用组件**：[`Transform`] / [`Velocity`] / [`Camera`]。
//! - **端裁剪**：[`Side`] / [`Server`] / [`Client`] / [`Authority`]。
//!
//! **本 crate 不定义**：`LogicWorld`/`ClientWorld`/`RenderWorld` 世界标记、
//! `LogicSystem`/`ClientSystem`/`RenderSystem` 系统 trait、`ServerApp`/`ClientApp`——
//! 这些由 `bootstarp` 聚合 crate 定义（游戏同时运行 ServerWorld 与 ClientWorld，
//! 且 RenderWorld 的 `Ctx` 含 wgpu 句柄，必须由依赖 wgpu 的聚合 crate 承载）。

pub mod components;
pub mod event;
pub mod resource;
pub mod side;
pub mod system;
pub mod tick;

// 底层库重导出（保证版本一致）。
pub use glam;
pub use hecs;
pub use hecs::{Component, Entity, World};

/// 常用项预导出。
pub mod prelude {
    pub use crate::components::{Camera, Transform, Velocity};
    pub use crate::event::{Events, GameEvent};
    pub use crate::resource::{Resource, WorldResourceExt};
    pub use crate::side::{Authority, Client, Server, Side};
    pub use crate::system::{
        After, Before, ErasedSystem, IntoSystemConfigs, Schedule, ScheduleError, SystemConfig,
    };
    pub use crate::tick::TickClock;
    pub use hecs::{Component, Entity, World};
}
