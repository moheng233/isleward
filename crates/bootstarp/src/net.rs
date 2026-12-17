//! App ↔ Net 融合层：通道 ID 编译期绑定 + 类型化收发（DESIGN.md §5.0 / §8.4 / §13）。
//!
//! 本模块是 `bootstarp` 聚合 crate 的核心职责之一：把 [`bootstarp_net`] 的纯字节
//! 端点与 [`ServerApp`] / [`ClientApp`] 结合——**通道 ID 收敛在此**（net crate 只留
//! 裸注册表），编译期绑定到本 crate 的具体通道集合：
//!
//! | 通道 | 类型 | 方向 | 可靠性 | 用途 |
//! |------|------|------|--------|------|
//! | 0 | [`HandshakeRequest`] | C2S | ReliableOrdered | 握手：通道注册表比对（§13） |
//! | 1 | [`HandshakeResponse`] | S2C | ReliableOrdered | 握手结果（§13） |
//! | 2 | [`PlayerMovePacket`] | C2S | Unreliable | 客户端权威移动上行（§8.4） |
//! | 3 | [`ForceMovementPacket`] | S2C | ReliableOrdered | epoch 强制修正（§8.4） |
//!
//! ## 游戏自定义通道
//!
//! 游戏 crate 经 [`ServerChannels::register_game`] / [`ClientChannels::register_game`]
//! 追加自定义消息通道（**两端同序、在 build 前注册完**，§13：指纹握手期捕获协议漂移）。
//!
//! ## 零拷贝语义（§5.2）
//!
//! 序列化/反序列化在调用点完成；入站字节经 [`bootstarp_net::channel::decode_message`]
//! 从 `&[u8]` 直接解码，不留中间缓冲。

use bootstarp_net::authority::{ForceMovementPacket, PlayerMovePacket};
use bootstarp_net::bincode_next::{Decode, Encode, Fingerprint};
use bootstarp_net::channel::{
    ChannelId, ChannelRegistry, Direction, Reliability, WireConfig, decode_message, encode_message,
};
use bootstarp_net::endpoint::{NetClientEndpoint, NetServerEndpoint};
use bootstarp_net::messages::{HandshakeRequest, HandshakeResponse};

// ===========================================================================
// 通道绑定（编译期固定索引，两端一致）
// ===========================================================================

/// 服务器侧通道绑定：编译期固定索引 + 游戏自定义追加。
///
/// 索引即 `ChannelId.index`（方向内递增），与客户端**同序注册**保证一致（§13）。
pub struct ServerChannels {
    registry: ChannelRegistry,
    /// 握手请求（C2S · ReliableOrdered）。
    pub handshake_req: ChannelId,
    /// 握手响应（S2C · ReliableOrdered）。
    pub handshake_resp: ChannelId,
    /// 客户端权威移动上行（C2S · Unreliable，§8.4）。
    pub player_move: ChannelId,
    /// epoch 强制修正（S2C · ReliableOrdered，§8.4）。
    pub force_movement: ChannelId,
}

impl ServerChannels {
    /// 注册内置通道（固定顺序，两端一致）。
    pub fn new() -> Self {
        let mut registry = ChannelRegistry::new();
        let handshake_req = registry
            .register::<HandshakeRequest, WireConfig>(Direction::C2S, Reliability::ReliableOrdered);
        let handshake_resp = registry.register::<HandshakeResponse, WireConfig>(
            Direction::S2C,
            Reliability::ReliableOrdered,
        );
        let player_move = registry
            .register::<PlayerMovePacket, WireConfig>(Direction::C2S, Reliability::Unreliable);
        let force_movement = registry.register::<ForceMovementPacket, WireConfig>(
            Direction::S2C,
            Reliability::ReliableOrdered,
        );
        ServerChannels {
            registry,
            handshake_req,
            handshake_resp,
            player_move,
            force_movement,
        }
    }

    /// 追加游戏自定义通道（build 前、两端同序调用，§13）。
    pub fn register_game<M: Fingerprint<WireConfig>>(
        &mut self,
        direction: Direction,
        reliability: Reliability,
    ) -> ChannelId {
        self.registry
            .register::<M, WireConfig>(direction, reliability)
    }

    /// 注册表字节（握手比对用，§13）。
    pub fn entry_bytes(&self) -> Vec<u8> {
        self.registry.entry_bytes()
    }

    /// 比对一个远端注册表（握手验证，§13）。
    ///
    /// 返回本地缺失的远端指纹清单（空 = 协议一致）。
    pub fn verify(&self, remote: &[u8]) -> Vec<u64> {
        self.registry.verify_handshake(remote)
    }
}

impl Default for ServerChannels {
    fn default() -> Self {
        Self::new()
    }
}

/// 客户端侧通道绑定（与服务器同序，§13）。
pub struct ClientChannels {
    registry: ChannelRegistry,
    /// 握手请求（C2S · ReliableOrdered）。
    pub handshake_req: ChannelId,
    /// 握手响应（S2C · ReliableOrdered）。
    pub handshake_resp: ChannelId,
    /// 客户端权威移动上行（C2S · Unreliable，§8.4）。
    pub player_move: ChannelId,
    /// epoch 强制修正（S2C · ReliableOrdered，§8.4）。
    pub force_movement: ChannelId,
}

impl ClientChannels {
    /// 注册内置通道（与服务器同序）。
    pub fn new() -> Self {
        let mut registry = ChannelRegistry::new();
        let handshake_req = registry
            .register::<HandshakeRequest, WireConfig>(Direction::C2S, Reliability::ReliableOrdered);
        let handshake_resp = registry.register::<HandshakeResponse, WireConfig>(
            Direction::S2C,
            Reliability::ReliableOrdered,
        );
        let player_move = registry
            .register::<PlayerMovePacket, WireConfig>(Direction::C2S, Reliability::Unreliable);
        let force_movement = registry.register::<ForceMovementPacket, WireConfig>(
            Direction::S2C,
            Reliability::ReliableOrdered,
        );
        ClientChannels {
            registry,
            handshake_req,
            handshake_resp,
            player_move,
            force_movement,
        }
    }

    /// 追加游戏自定义通道（build 前、与服务器同序调用，§13）。
    pub fn register_game<M: Fingerprint<WireConfig>>(
        &mut self,
        direction: Direction,
        reliability: Reliability,
    ) -> ChannelId {
        self.registry
            .register::<M, WireConfig>(direction, reliability)
    }

    /// 注册表字节（握手比对用，§13）。
    pub fn entry_bytes(&self) -> Vec<u8> {
        self.registry.entry_bytes()
    }
}

impl Default for ClientChannels {
    fn default() -> Self {
        Self::new()
    }
}

// ===========================================================================
// 类型化收发助手（零拷贝：入站 &[u8] 直接解码）
// ===========================================================================

/// 服务器侧类型化发送（序列化在调用点，§5.2）。
pub fn server_send<M: Encode + Fingerprint<WireConfig>>(
    endpoint: &mut NetServerEndpoint,
    session: u64,
    channel: ChannelId,
    msg: &M,
) {
    endpoint.send_bytes(session, channel, encode_message(msg));
}

/// 服务器侧类型化广播。
pub fn server_broadcast<M: Encode + Fingerprint<WireConfig>>(
    endpoint: &mut NetServerEndpoint,
    channel: ChannelId,
    msg: &M,
) {
    endpoint.broadcast_bytes(channel, encode_message(msg));
}

/// 服务器侧类型化 drain（入站字节直接解码，零拷贝）。
pub fn server_drain<M: Decode<()> + Fingerprint<WireConfig>>(
    endpoint: &mut NetServerEndpoint,
    channel: ChannelId,
) -> Vec<(u64, M)> {
    endpoint
        .drain_channel_bytes(channel)
        .into_iter()
        .filter_map(|(session, bytes)| decode_message::<M>(&bytes).map(|msg| (session, msg)))
        .collect()
}

/// 客户端侧类型化发送。
pub fn client_send<M: Encode + Fingerprint<WireConfig>>(
    endpoint: &mut NetClientEndpoint,
    channel: ChannelId,
    msg: &M,
) {
    endpoint.send_bytes(channel, encode_message(msg));
}

/// 客户端侧类型化 drain。
pub fn client_drain<M: Decode<()> + Fingerprint<WireConfig>>(
    endpoint: &mut NetClientEndpoint,
    channel: ChannelId,
) -> Vec<M> {
    endpoint
        .drain_channel_bytes(channel)
        .into_iter()
        .filter_map(|bytes| decode_message::<M>(&bytes))
        .collect()
}

// ===========================================================================
// tick 内置收发的组件函数（避免 App self 借用冲突：取端点/通道/world 为参数）
// ===========================================================================

/// 服务器 tick 内置：drain 握手请求 → 比对注册表 → 回包（§13）。
pub fn handle_server_handshakes(endpoint: &mut NetServerEndpoint, channels: &ServerChannels) {
    let requests = server_drain::<HandshakeRequest>(endpoint, channels.handshake_req);
    for (session, request) in requests {
        let mismatched = channels.verify(&request.registry_bytes);
        let response = HandshakeResponse {
            registry_bytes: channels.entry_bytes(),
            mismatched_fingerprints: mismatched,
        };
        server_send(endpoint, session, channels.handshake_resp, &response);
    }
}

/// 客户端 tick 内置：首 tick 发起握手（上送本地注册表，§13）。
pub fn begin_client_handshake(endpoint: &mut NetClientEndpoint, channels: &ClientChannels) {
    let request = HandshakeRequest {
        registry_bytes: channels.entry_bytes(),
    };
    client_send(endpoint, channels.handshake_req, &request);
}

/// 客户端 tick 内置：处理握手响应（协议不一致记日志；断开由游戏侧决定）。
pub fn handle_client_handshake_response(
    endpoint: &mut NetClientEndpoint,
    channels: &ClientChannels,
) {
    for response in client_drain::<HandshakeResponse>(endpoint, channels.handshake_resp) {
        if !response.mismatched_fingerprints.is_empty() {
            log::warn!(
                "协议不匹配：本地缺失 {} 个通道指纹 {:?}",
                response.mismatched_fingerprints.len(),
                response.mismatched_fingerprints
            );
        }
    }
}

/// 客户端 tick 内置：drain epoch 强制修正并硬重置本地玩家组件（§8.4）。
///
/// 本地玩家实体经 `ClientControlled` 标记 + `NetTransform`/`NetVelocity` 组件承载；
/// 取同 tick 最新一包写入（游戏系统随后消费）。
pub fn apply_client_force_movements(
    endpoint: &mut NetClientEndpoint,
    channels: &ClientChannels,
    world: &mut bootstarp_ecs::World,
) {
    use bootstarp_net::components::{ClientControlled, NetTransform, NetVelocity};
    let packets = client_drain::<ForceMovementPacket>(endpoint, channels.force_movement);
    if packets.is_empty() {
        return;
    }
    let packet = packets[packets.len() - 1];
    for (_controlled, transform, velocity) in world
        .query::<(&ClientControlled, &mut NetTransform, &mut NetVelocity)>()
        .iter()
    {
        transform.position = bootstarp_net::glam::Vec3::from_array(packet.pos);
        velocity.linvel = bootstarp_net::glam::Vec3::from_array(packet.vel);
    }
}
