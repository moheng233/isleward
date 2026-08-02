//! 内置协议消息（DESIGN.md §5.1 / §8.1）。
//!
//! 框架预置的通用消息；游戏特定消息由游戏 crate 经协议注册入口追加（§13）。
//!
//! - 连接握手：通道注册表比对（§13，协议漂移握手期捕获）。
//! - 权威交接：`PlayerMovePacket` / `ForceMovementPacket` 见 [`crate::authority`]。
//! - 实体快照：服务器权威实体的状态下发（S2C · Unreliable）。
//!
//! 体素同步、移动校验等与游戏逻辑耦合的部分不属于本 crate（§3 依赖铁律），
//! 由游戏 crate 在通道模型上自行定义消息与校验器。

use bincode_next::{Decode, Encode, Fingerprint};

/// 握手：客户端 → 服务器，通道注册表字节（C2S · ReliableOrdered，§13）。
///
/// 服务器逐项比对——任一通道指纹不一致即协议版本不匹配，断开连接。
#[derive(Debug, Clone, PartialEq, Encode, Decode, Fingerprint)]
pub struct HandshakeRequest {
    /// 客户端通道注册表字节（`ChannelRegistry::entry_bytes`）。
    pub registry_bytes: Vec<u8>,
}

/// 握手：服务器 → 客户端，比对结果（S2C · ReliableOrdered）。
#[derive(Debug, Clone, PartialEq, Encode, Decode, Fingerprint)]
pub struct HandshakeResponse {
    /// 服务器通道注册表字节（客户端可二次比对）。
    pub registry_bytes: Vec<u8>,
    /// 本地缺失的远端指纹清单（空 = 协议一致，接受连接）。
    pub mismatched_fingerprints: Vec<u64>,
}

/// tick 头：服务器消息公共前缀（tick 与序列号，§8.1）。
///
/// 用于快照排序、插值缓冲与丢包检测；客户端据此做插值与外推。
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode, Fingerprint)]
pub struct TickHeader {
    /// 服务器 tick（单调递增）。
    pub tick: u64,
    /// tick 内序列号（同 tick 多帧快照时标定时序，§8.1）。
    pub seq_in_tick: u16,
}

/// 实体状态快照：单实体（S2C · Unreliable，§5.5 简单复制）。
///
/// 高频小字段量化位姿 + 速度；客户端插值（§8.3）。
#[derive(Debug, Clone, PartialEq, Encode, Decode, Fingerprint)]
pub struct EntitySnapshot {
    /// tick 头。
    pub header: TickHeader,
    /// 实体 NetId。
    pub net_id: u32,
    /// 位置。
    pub pos: [f32; 3],
    /// 旋转四元数 xyzw。
    pub rot: [f32; 4],
    /// 线速度。
    pub linvel: [f32; 3],
    /// 角速度。
    pub angvel: [f32; 3],
}

/// 实体状态快照：批量（archetype 批量序列化，§10）。
#[derive(Debug, Clone, PartialEq, Encode, Decode, Fingerprint)]
pub struct EntitySnapshotBatch {
    /// tick 头。
    pub header: TickHeader,
    /// 本批实体快照。
    pub entities: Vec<EntitySnapshot>,
}

/// 实体移除（离开兴趣集合/消失，S2C · ReliableOrdered）。
#[derive(Debug, Clone, PartialEq, Encode, Decode, Fingerprint)]
pub struct EntityRemove {
    /// 移除的实体 NetId 清单。
    pub net_ids: Vec<u32>,
}
