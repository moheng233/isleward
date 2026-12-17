//! RenetEndpoint：多人远端传输（DESIGN.md §5.0 / §11，feature `renet`）。
//!
//! renet（renet_netcode，netcode.io 协议，UDP）实现，与 LoopbackEndpoint 同一
//! 通道端点抽象：收发以字节为界，序列化/反序列化在网络线程完成（§5.2）。
//!
//! - 通道三等级映射 renet `SendType`（§5.0）。
//! - 通道 ID（注册表索引）直接作 renet u8 ChannelId，S2C/C2S 分离天然对应
//!   `server_channels_config` / `client_channels_config`。
//! - 联机方式为玩家输入服务器地址直连（局域网/可直连，无 NAT 穿透，§11）。
//!
//! 默认 `ServerAuthentication::Unsecure`（可信玩家信任模型，§16 反作弊决策）；
//! 令牌握手验证由应用层握手消息承担（§13 通道注册表比对）。

use std::collections::VecDeque;
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, SystemTime};

use renet::{ChannelConfig, ConnectionConfig, RenetClient, RenetServer, SendType};
use renet_netcode::{
    ClientAuthentication, NetcodeClientTransport, NetcodeServerTransport, ServerAuthentication,
    ServerConfig,
};

use crate::channel::{ChannelId, ChannelRegistry, Reliability};

/// 端点更新时的网络事件（连接/断开，模拟线程消费）。
#[derive(Debug, Clone)]
pub enum NetEvent {
    /// 客户端连接（server 侧；`client_id` 为会话 ID）。
    ClientConnected(u64),
    /// 客户端断开（server 侧）。
    ClientDisconnected(u64),
    /// 与服务器断开（client 侧）。
    Disconnected,
}

/// renet 发送配置（RenetServer / RenetClient 同一 ConnectionConfig）。
#[derive(Debug, Clone)]
pub struct RenetEndpointConfig {
    /// 协议 ID（同一游戏/版本两端一致，netcode 层过滤异版本连接）。
    pub protocol_id: u64,
    /// 最大客户端数（仅 server 用）。
    pub max_clients: usize,
    /// 每 update tick 可用发送字节数（renet 带宽分配，`available_bytes_per_tick`）。
    pub available_bytes_per_tick: u64,
}

impl Default for RenetEndpointConfig {
    fn default() -> Self {
        RenetEndpointConfig {
            protocol_id: 0,
            max_clients: 64,
            // 60Hz update 下 ≈ 28.8 Mbps（renet 默认值）。
            available_bytes_per_tick: 60_000,
        }
    }
}

/// Renet 服务器端端点（独立网络线程驱动，§5.2）。
pub struct RenetServerEndpoint {
    server: RenetServer,
    transport: NetcodeServerTransport,
    /// 待发送队列：模拟线程 push，网络线程 flush。
    outbox: VecDeque<(u64, ChannelId, Vec<u8>)>,
    /// 广播队列。
    broadcast: VecDeque<(ChannelId, Vec<u8>)>,
    /// 已缓冲的连接事件（update 期间产生）。
    events: Vec<NetEvent>,
    /// 通道注册表（channel id → reliability）。
    registry: ChannelRegistry,
}

impl RenetServerEndpoint {
    /// 绑定 `addr` 启动服务器（局域网直连，无 NAT 穿透）。
    pub fn bind(
        addr: SocketAddr,
        config: RenetEndpointConfig,
        registry: ChannelRegistry,
    ) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        let current_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        let server_config = ServerConfig {
            current_time,
            max_clients: config.max_clients,
            protocol_id: config.protocol_id,
            public_addresses: vec![addr],
            authentication: ServerAuthentication::Unsecure,
        };
        let transport = NetcodeServerTransport::new(server_config, socket)?;
        let server = RenetServer::new(connection_config(
            &registry,
            config.available_bytes_per_tick,
        ));
        Ok(RenetServerEndpoint {
            server,
            transport,
            outbox: VecDeque::new(),
            broadcast: VecDeque::new(),
            events: Vec::new(),
            registry,
        })
    }

    /// 网络线程更新：驱动 transport/renet 收包，产出连接事件。
    pub fn update(&mut self, delta: Duration) {
        self.transport
            .update(delta, &mut self.server)
            .unwrap_or_else(|err| eprintln!("[bootstarp_net] transport update 失败: {err}"));
        self.server.update(delta);
        while let Some(event) = self.server.get_event() {
            match event {
                renet::ServerEvent::ClientConnected { client_id } => {
                    self.events.push(NetEvent::ClientConnected(client_id));
                }
                renet::ServerEvent::ClientDisconnected { client_id, reason } => {
                    eprintln!("[bootstarp_net] 客户端 {client_id} 断开: {reason}");
                    self.events.push(NetEvent::ClientDisconnected(client_id));
                }
            }
        }
        self.transport.send_packets(&mut self.server);
    }

    /// 取走本 tick 产生的连接事件。
    pub fn drain_events(&mut self) -> Vec<NetEvent> {
        std::mem::take(&mut self.events)
    }

    /// 向指定客户端发送一条通道消息（入队，`flush` 时发出）。
    pub fn send_bytes(&mut self, client_id: u64, channel: ChannelId, bytes: Vec<u8>) {
        self.outbox.push_back((client_id, channel, bytes));
    }

    /// 向全部客户端广播一条通道消息。
    pub fn broadcast_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        self.broadcast.push_back((channel, bytes));
    }

    /// 把待发队列推入 renet（网络线程在 `update` 前调用）。
    pub fn flush(&mut self) {
        while let Some((client_id, channel, bytes)) = self.outbox.pop_front() {
            self.server.send_message(client_id, channel.index, bytes);
        }
        while let Some((channel, bytes)) = self.broadcast.pop_front() {
            self.server.broadcast_message(channel.index, bytes);
        }
    }

    /// drain 全部客户端 C2S 通道的已就绪消息（反序列化在网络线程完成）。
    pub fn drain_incoming(&mut self) -> Vec<(u64, ChannelId, Vec<u8>)> {
        let mut out = Vec::new();
        let clients = self.server.clients_id();
        for client_id in clients {
            for (index, info) in self
                .registry
                .channels(crate::channel::Direction::C2S)
                .iter()
                .enumerate()
            {
                while let Some(bytes) = self.server.receive_message(client_id, index as u8) {
                    out.push((
                        client_id,
                        ChannelId {
                            index: index as u8,
                            fingerprint: info.fingerprint,
                        },
                        bytes.to_vec(),
                    ));
                }
            }
        }
        out
    }

    /// 当前已连接客户端会话 ID。
    pub fn sessions(&self) -> Vec<u64> {
        self.server.clients_id()
    }

    /// 客户端 RTT（秒）。
    pub fn rtt(&self, client_id: u64) -> f64 {
        self.server.rtt(client_id)
    }

    /// 断开指定客户端。
    pub fn disconnect(&mut self, client_id: u64) {
        self.server.disconnect(client_id);
    }
}

/// Renet 客户端端点（ClientWorld 侧，独立网络线程驱动）。
pub struct RenetClientEndpoint {
    client: RenetClient,
    transport: NetcodeClientTransport,
    outbox: VecDeque<(ChannelId, Vec<u8>)>,
    events: Vec<NetEvent>,
    registry: ChannelRegistry,
}

impl RenetClientEndpoint {
    /// 连接 `server_addr`（局域网直连）。
    pub fn connect(
        server_addr: SocketAddr,
        config: RenetEndpointConfig,
        registry: ChannelRegistry,
    ) -> io::Result<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0")?;
        let current_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        let client_id = current_time.as_millis() as u64;
        let authentication = ClientAuthentication::Unsecure {
            protocol_id: config.protocol_id,
            client_id,
            server_addr,
            user_data: None,
        };
        let transport = NetcodeClientTransport::new(current_time, authentication, socket)
            .map_err(io::Error::other)?;
        let client = RenetClient::new(connection_config(
            &registry,
            config.available_bytes_per_tick,
        ));
        Ok(RenetClientEndpoint {
            client,
            transport,
            outbox: VecDeque::new(),
            events: Vec::new(),
            registry,
        })
    }

    /// 网络线程更新：驱动 transport/renet 收包。
    pub fn update(&mut self, delta: Duration) {
        if let Err(err) = self.transport.update(delta, &mut self.client) {
            eprintln!("[bootstarp_net] client transport update 失败: {err}");
            self.events.push(NetEvent::Disconnected);
        }
        self.client.update(delta);
        if self.client.is_disconnected() {
            self.events.push(NetEvent::Disconnected);
        }
        let _ = self.transport.send_packets(&mut self.client);
    }

    /// 取走事件。
    pub fn drain_events(&mut self) -> Vec<NetEvent> {
        std::mem::take(&mut self.events)
    }

    /// 向服务器发送一条通道消息。
    pub fn send_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        self.outbox.push_back((channel, bytes));
    }

    /// 把待发队列推入 renet。
    pub fn flush(&mut self) {
        while let Some((channel, bytes)) = self.outbox.pop_front() {
            self.client.send_message(channel.index, bytes);
        }
    }

    /// drain 全部 S2C 通道的已就绪消息。
    pub fn drain_incoming(&mut self) -> Vec<(ChannelId, Vec<u8>)> {
        let mut out = Vec::new();
        for (index, info) in self
            .registry
            .channels(crate::channel::Direction::S2C)
            .iter()
            .enumerate()
        {
            while let Some(bytes) = self.client.receive_message(index as u8) {
                out.push((
                    ChannelId {
                        index: index as u8,
                        fingerprint: info.fingerprint,
                    },
                    bytes.to_vec(),
                ));
            }
        }
        out
    }

    /// 是否已连接。
    pub fn is_connected(&self) -> bool {
        self.client.is_connected()
    }

    /// RTT（秒）。
    pub fn rtt(&self) -> f64 {
        self.client.rtt()
    }
}

/// 从通道注册表构建 renet `ConnectionConfig`（三等级 → `SendType`）。
fn connection_config(
    registry: &ChannelRegistry,
    available_bytes_per_tick: u64,
) -> ConnectionConfig {
    use crate::channel::Direction;
    let server_channels_config = registry
        .channels(Direction::S2C)
        .iter()
        .enumerate()
        .map(|(index, info)| channel_config(index, info.reliability))
        .collect();
    let client_channels_config = registry
        .channels(Direction::C2S)
        .iter()
        .enumerate()
        .map(|(index, info)| channel_config(index, info.reliability))
        .collect();
    ConnectionConfig {
        available_bytes_per_tick,
        server_channels_config,
        client_channels_config,
    }
}

/// 单条 renet 通道配置（§5.0：等级 → `SendType`）。
fn channel_config(index: usize, reliability: Reliability) -> ChannelConfig {
    const RESEND_TIME: Duration = Duration::from_millis(100);
    let send_type = match reliability {
        Reliability::ReliableOrdered => SendType::ReliableOrdered {
            resend_time: RESEND_TIME,
        },
        Reliability::ReliableUnordered => SendType::ReliableUnordered {
            resend_time: RESEND_TIME,
        },
        Reliability::Unreliable => SendType::Unreliable,
    };
    ChannelConfig {
        channel_id: index as u8,
        max_memory_usage_bytes: 8 * 1024 * 1024,
        send_type,
    }
}
