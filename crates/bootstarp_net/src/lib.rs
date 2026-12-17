//! # bootstarp_net — renet 网络栈封装（DESIGN.md §5）
//!
//! 基于 **renet（renet_netcode，netcode.io 协议）** 的网络栈封装，直接桥接
//! `hecs::World`。不引入实体复制框架——空间实体大块体素数据、物理高频位姿、
//! 实体快照都走自研通道，统一在此实现。
//!
//! ## 模块地图（对照 DESIGN.md）
//!
//! - [`channel`] — **通道模型**（§5.0）：声明注册通道 + 泛型消息类型 +
//!   三等级 × S2C/C2S；通道 ID = bincode-next Schema Fingerprint；握手注册表（§13）。
//! - [`endpoint`] — **传输无关网络端点**（§5.0 / §5.2）：`NetServerEndpoint` /
//!   `NetClientEndpoint` 只搬字节；注册表与序列化由调用方（bootstarp App 融合层）持有。
//! - [`loopback`]（feature `local`）— LoopbackEndpoint（§11，铁律二）：
//!   单人/房主进程内 mpsc 回环，可注入延迟/丢包。
//! - [`renet_transport`]（feature `renet`）— RenetEndpoint（§11）：
//!   renet + renet_netcode（UDP，局域网直连，无 NAT 穿透）。
//! - [`snapshot`] — **双缓冲快照存储**（§5.5 A）：简单复制高频小数据
//!   零队列开销，网络线程直写、模拟线程直读。
//! - [`netid`] — **NetId(u32)**（§5.5 / §16）：SimWorld 分配，ClientWorld 映射。
//! - [`components`] — 内置通用组件（§5.4）：`NetTransform` / `NetVelocity` /
//!   `Anchored` / `ClientControlled` / `Interpolated` / 物理句柄（不复制）。
//! - [`authority`] — **epoch 权威交接**（§8.4）：`PlayerMovePacket` /
//!   `ForceMovementPacket` / 双端纪元状态机。
//! - [`quant`] — **量化属性**（§10）：fixed-point 位置 + 16bit 旋转 + 差分。
//! - [`messages`] — 内置协议消息（§5.1 / §6.4）：握手 / 实体快照。
//!
//! 体素同步消息与 L1 移动校验与游戏逻辑耦合，不在本 crate——由游戏 crate
//! 在通道模型上自行定义（§3 依赖铁律）。
//!
//! ## 铁律
//!
//! - **铁律二**：单机不抄近路——`LoopbackEndpoint` 与 `RenetEndpoint` 同一
//!   通道端点抽象，协议与游戏逻辑零改动（§5.0）。
//! - **网络线程模型**（§5.2）：端点只搬字节，序列化/反序列化在调用点完成；
//!   简单复制快照经双缓冲存储直写直读，不进消息队列（§5.5 A）。

pub mod authority;
pub mod channel;
pub mod components;
pub mod endpoint;
#[cfg(feature = "local")]
pub mod loopback;
pub mod messages;
pub mod netid;
pub mod quant;
#[cfg(feature = "renet")]
pub mod renet_transport;
pub mod snapshot;

// 底层库重导出（保证版本一致）。
pub use bincode_next;
pub use bootstarp_ecs;
pub use glam;

/// 常用项预导出。
pub mod prelude {
    pub use crate::authority::{
        ClientEpochState, ForceMovementPacket, MoveMode, PlayerMovePacket, ServerEpochState,
    };
    pub use crate::channel::{
        ChannelId, ChannelRegistry, Direction, Reliability, WireConfig, decode_message,
        encode_message,
    };
    pub use crate::components::{
        Anchored, ClientControlled, ColliderHandle, Interpolated, NetTransform, NetVelocity,
        RigidBodyHandle,
    };
    pub use crate::endpoint::{
        ClientTransport, NetClientEndpoint, NetServerEndpoint, ServerTransport,
    };
    #[cfg(feature = "local")]
    pub use crate::loopback::{LoopbackClient, LoopbackServer, loopback_pair, loopback_pair_with};
    pub use crate::messages::{HandshakeRequest, HandshakeResponse};
    pub use crate::netid::{NetId, NetIdAllocator, NetIdMap};
    pub use crate::quant::{PackedPose, QuantizedQuat, QuantizedVec3};
    #[cfg(feature = "renet")]
    pub use crate::renet_transport::{
        RenetClientEndpoint, RenetEndpointConfig, RenetServerEndpoint,
    };
    pub use crate::snapshot::{SnapshotData, SnapshotReader, SnapshotWriter, snapshot_pair};
}
