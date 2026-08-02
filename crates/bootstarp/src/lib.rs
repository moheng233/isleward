//! # bootstarp — 统一门面（ECS ↔ Render 融合）
//!
//! `bootstarp` 是聚合 crate，把 [`bootstarp_ecs`] 的无世界绑定基础设施实例化为
//! 具体三世界，并与 [`bootstarp_render`] 的 winit + wgpu 渲染框架**融合**为一套游戏框架。
//!
//! ## 架构分层
//!
//! - **`bootstarp_ecs`**（基础设施，零渲染依赖）：[`Schedule`]、[`SystemConfig`]、
//!   [`Resource`]、[`TickClock`]、[`Transform`] 等，泛型于调度上下文 `C`。
//! - **`bootstarp`**（本 crate，App 层 + 融合）：定义三个世界、三个系统 trait、
//!   [`ServerApp`] / [`ClientApp`]，以及 [`ecs_bridge`]（主线程驱动 + Extract）。
//!
//! ## 三个世界 · 调度上下文
//!
//! 每个世界的系统 trait 的 `run(&mut World, ctx: &mut C)` 接收**调度上下文 `C`**
//! （组件之外、每个调度刻传递）：
//!
//! | 世界 | 系统 trait | `Ctx` | 线程 |
//! |------|------------|-------|------|
//! | LogicWorld | [`LogicSystem`] | `()` | 服务器模拟线程 |
//! | ClientWorld | [`ClientSystem`] | `()` | 客户端模拟线程 / 主线程 |
//! | RenderWorld | [`RenderSystem`] | [`RenderFrame`] | **主线程**（部分平台强制）|
//!
//! 游戏进程同时运行 [`ServerApp`]（ServerWorld）与 [`ClientApp`]（ClientWorld + RenderWorld），
//! 经通道通信（铁律二：单机不抄近路）；世界之间只许消息 + Extract 拷贝（铁律一）。
//!
//! ## 快速开始
//!
//! ```no_run
//! use bootstarp::prelude::*;
//!
//! struct Draw;
//! impl RenderSystem for Draw {
//!     fn run(&mut self, world: &mut World, frame: &mut RenderCtx) {
//!         let Some(tex) = frame.acquire() else { return };
//!         // 用 frame.device/queue 录制命令、画到 tex、frame.present(tex)
//!     }
//! }
//!
//! let (conf, event_loop) = ContextBuilder::new("game", "me").build().unwrap();
//! bootstarp::ecs_bridge::run(conf, event_loop, |_ctx, app| {
//!     app.add_render_system(Draw.config());
//! }).unwrap();
//! ```

// ── 子 crate 重导出（保证版本一致，游戏只依赖 bootstarp）──
pub use bootstarp_ecs as ecs;
pub use bootstarp_render as render;

pub mod app;
pub mod ecs_bridge;
pub mod net;

// ── 渲染框架公共 API 平铺重导出 ──
pub use bootstarp_render::{
    AudioContext, BootError, Conf, Context, ContextBuilder, ErrorOrigin, EventHandler, Frame,
    FpsConfig, GameResult, GraphicsContext, KeyboardContext, MouseContext, SoundData, Source,
    TimeContext, WindowMode, WindowSetup, wgpu, winit,
};
#[cfg(feature = "egui")]
pub use bootstarp_render::egui;

// ── ECS 基础设施平铺重导出（无世界绑定部分）──
pub use bootstarp_ecs::prelude::{
    After, Authority, Before, Camera, Client, Component, Entity, ErasedSystem, Events, GameEvent,
    IntoSystemConfigs, Resource, Schedule, ScheduleError, Server, Side, TickClock, Transform,
    Velocity, World, WorldResourceExt,
};
pub use bootstarp_ecs::{glam, hecs};

// ── 网络栈平铺重导出（传输无关部分；体素同步与移动校验由游戏侧定义）──
pub use bootstarp_net::prelude::{
    Anchored, ChannelId, ChannelRegistry, ClientControlled, ClientEpochState, ColliderHandle,
    Direction, ForceMovementPacket, Interpolated, MoveMode, NetClientEndpoint, NetId,
    NetIdAllocator, NetIdMap, NetServerEndpoint, NetTransform, NetVelocity, PackedPose,
    PlayerMovePacket, QuantizedQuat, QuantizedVec3, Reliability, RigidBodyHandle,
    ServerEpochState, SnapshotData, SnapshotReader, SnapshotWriter, snapshot_pair,
};
#[cfg(feature = "local")]
pub use bootstarp_net::prelude::{LoopbackClient, LoopbackServer, loopback_pair, loopback_pair_with};
#[cfg(feature = "renet")]
pub use bootstarp_net::prelude::{RenetClientEndpoint, RenetEndpointConfig, RenetServerEndpoint};

// ── App ↔ Net 融合层重导出（通道 ID 编译期绑定 + 类型化收发）──
pub use net::{
    ClientChannels, ServerChannels, client_drain, client_send, server_broadcast, server_drain,
    server_send,
};

// ── App 层重导出（本 crate 定义）──
pub use app::{
    ClientApp, ClientAppBuilder, ClientCtx, ClientSystem, ClientSystemExt, ClientWorld, InitFn,
    LogicCtx, LogicSystem, LogicSystemExt, LogicWorld, RenderCtx, RenderSystem, RenderSystemExt,
    RenderWorld, ServerApp, ServerAppBuilder,
};

// ── 融合桥接层重导出 ──
pub use ecs_bridge::{EcsHandler, ExtractFn, InputSnapshot, RenderFrame};

/// 统一 Prelude：融合后的完整 API 一处引入。
pub mod prelude {
    pub use crate::app::{
        ClientApp, ClientAppBuilder, ClientCtx, ClientSystem, ClientSystemExt, ClientWorld,
        LogicCtx, LogicSystem, LogicSystemExt, LogicWorld, RenderCtx, RenderSystem,
        RenderSystemExt, RenderWorld, ServerApp, ServerAppBuilder,
    };
    pub use crate::ecs_bridge::{EcsHandler, ExtractFn, InputSnapshot, RenderFrame, run, run_with};
    pub use crate::{
        After, AudioContext, Authority, Before, BootError, Camera, Client, Component, Conf,
        Context, ContextBuilder, Entity, ErrorOrigin, EventHandler, Events, Frame, FpsConfig,
        GameEvent, GameResult, GraphicsContext, IntoSystemConfigs, KeyboardContext, MouseContext,
        Resource, Schedule, ScheduleError, Server, Side, SoundData, Source, TickClock, TimeContext,
        Transform, Velocity, WindowMode, WindowSetup, World, WorldResourceExt,
    };
    // 网络栈（传输无关部分）
    pub use crate::{
        Anchored, ChannelId, ChannelRegistry, ClientControlled, ClientEpochState, ColliderHandle,
        Direction, ForceMovementPacket, Interpolated, MoveMode, NetClientEndpoint, NetId,
        NetIdAllocator, NetIdMap, NetServerEndpoint, NetTransform, NetVelocity, PackedPose,
        PlayerMovePacket, QuantizedQuat, QuantizedVec3, Reliability, RigidBodyHandle,
        ServerEpochState, SnapshotData, SnapshotReader, SnapshotWriter, snapshot_pair,
    };
    // App ↔ Net 融合层
    pub use crate::{
        ClientChannels, ServerChannels, client_drain, client_send, server_broadcast, server_drain,
        server_send,
    };
    #[cfg(feature = "local")]
    pub use crate::{LoopbackClient, LoopbackServer, loopback_pair, loopback_pair_with};
    #[cfg(feature = "renet")]
    pub use crate::{RenetClientEndpoint, RenetEndpointConfig, RenetServerEndpoint};
    pub use crate::{glam, hecs, wgpu, winit};
    #[cfg(feature = "egui")]
    pub use crate::egui;
}
