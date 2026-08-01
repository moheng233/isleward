//! # bootstarp_ecs — hecs 轻量封装
//!
//! 三世界（SimWorld / ClientWorld / RenderWorld）的宿主（DESIGN.md §4.0 / §2）。
//!
//! ## 设计要点
//!
//! - **两个 app 对应两个进程角色**：[`ServerApp`] = LogicWorld（原 SimWorld）**单独启动**；
//!   [`ClientApp`] = ClientWorld + RenderWorld 结合。房主/单机进程内同时跑二者，
//!   经 LoopbackEndpoint 通道通信（铁律二）。
//! - **三个系统特性绑定三个世界**：[`LogicSystem`] → LogicWorld、[`ClientSystem`] → ClientWorld、
//!   [`RenderSystem`] → RenderWorld；类型层面防止系统错配世界。
//! - **无调度段**：系统顺序一律由 `Before<T>`/`After<T>` 拓扑排序声明；语义分隔用零内容系统作锚点。
//! - **无 Startup 段**：一次性初始化由专门的初始化回调承担。
//! - **每个世界只有一个节奏**：一个 schedule 服务一个 world 的一种主循环，不做节奏过滤。
//! - **System = 具名结构体**：显式实现对应世界的系统特性；闭包不自动实现；trait 本身不泛型。
//! - **Side 类型级裁剪**：`struct Sys<S: Side>` 编译期单态化，死分支被消除，零运行期开销。
//! - **Resource<T>**：hecs 无资源概念，用 query 单例实体承载。
//! - **事件桥接**：`GameEvent` 双通道 + `Events<T>` 手动 drain。
//! - **固定 tick 自驱**：模拟线程主循环 sleep 至下一 tick，无累积器。
//! - **零渲染依赖**：headless 服务器直接用（§12）。
//!
//! ## 快速示例
//!
//! ```no_run
//! use bootstarp_ecs::prelude::*;
//!
//! // 系统是具名结构体，显式实现 LogicSystem（运行于 LogicWorld）。
//! struct Gravity;
//! impl LogicSystem for Gravity {
//!     fn run(&mut self, world: &mut World) {
//!         // query_mut::<(&mut Transform, &Velocity)> 迭代项为 (&mut Transform, &Velocity)。
//!         for (t, v) in world.query_mut::<(&mut Transform, &Velocity)>() {
//!             t.position += v.linvel * (1.0 / 30.0);
//!         }
//!     }
//! }
//!
//! // 零内容系统：仅作调度分隔锚点。
//! struct AfterPhysics;
//! impl LogicSystem for AfterPhysics {
//!     fn run(&mut self, _world: &mut World) {}
//! }
//!
//! // ServerApp：LogicWorld 单独启动（构建器 → 运行期两阶段）。
//! let mut b = ServerApp::builder();
//! b.add_system(Gravity.config().and_before::<AfterPhysics>());
//! b.add_system(AfterPhysics.config());
//! let mut server = b.build().unwrap();
//! server.tick();
//! ```

pub mod app;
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
    pub use crate::app::{ClientApp, ClientAppBuilder, ServerApp, ServerAppBuilder};
    pub use crate::components::{Camera, Transform, Velocity};
    pub use crate::event::{Events, GameEvent};
    pub use crate::resource::{Resource, WorldResourceExt};
    pub use crate::side::{Authority, Client, Server, Side};
    pub use crate::system::{
        After, Before, ClientSystem, ClientSystemExt, ClientWorld, IntoSystemConfigs, LogicSystem,
        LogicSystemExt, LogicWorld, RenderSystem, RenderSystemExt, RenderWorld, ScheduleError,
        SystemConfig, WorldKind,
    };
    pub use crate::tick::TickClock;
    pub use hecs::{Component, Entity, World};
}
