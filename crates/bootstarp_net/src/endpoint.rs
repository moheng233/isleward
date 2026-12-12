//! 传输无关的网络端点（DESIGN.md §5.0 / §5.2，铁律二）。
//!
//! [`NetServerEndpoint`] / [`NetClientEndpoint`] 只搬字节——通道注册表与
//! 序列化/反序列化由**调用方**（bootstarp 的 App 融合层 / 游戏代码）持有，
//! 端点不感知消息类型（§5.2：端点只搬字节）。
//!
//! - 传输枚举静态分发：Loopback（单人/房主）/ Renet（多人远端），
//!   协议与游戏逻辑零改动（铁律二）。
//! - 通道 ID 的编译期绑定在 bootstarp App 层完成；游戏追加自定义通道时
//!   向 App 层注册（两端同序，§13 握手验证）。

// 传输 feature 至少要启用一个（铁律二：单机=Loopback，多人=Renet）。
#[cfg(not(any(feature = "local", feature = "renet")))]
compile_error!(
    "bootstarp_net: 必须启用至少一个传输 feature（`local` 或 `renet`）；\
     单机=Loopback（local），多人远端=Renet（renet），铁律二"
);

use crate::channel::ChannelId;

/// 服务器侧传输抽象（字节级，Loopback / Renet 均可适配）。
///
/// 为保持 `bootstarp_net` 单一形态且避免 `dyn` 热路径开销，
/// 用枚举静态分发（端点种类闭集：Loopback + Renet）。
#[cfg(all(feature = "local", feature = "renet"))]
pub enum ServerTransport {
    /// Loopback 回环（单人/房主）。
    Loopback(crate::loopback::LoopbackServer),
    /// Renet（多人远端）。
    Renet(Box<crate::renet_transport::RenetServerEndpoint>),
}

/// 服务器侧传输抽象（字节级，Loopback / Renet 均可适配）。
#[cfg(all(feature = "local", not(feature = "renet")))]
pub enum ServerTransport {
    /// Loopback 回环（单人/房主）。
    Loopback(crate::loopback::LoopbackServer),
}

/// 服务器侧传输抽象（字节级，Loopback / Renet 均可适配）。
#[cfg(all(feature = "renet", not(feature = "local")))]
pub enum ServerTransport {
    /// Renet（多人远端）。
    Renet(Box<crate::renet_transport::RenetServerEndpoint>),
}

impl ServerTransport {
    /// 字节发送。
    pub fn send_bytes(
        &mut self,
        #[allow(unused_variables)] session: u64,
        channel: ChannelId,
        bytes: Vec<u8>,
    ) {
        match self {
            #[cfg(feature = "local")]
            ServerTransport::Loopback(endpoint) => endpoint.send_bytes(channel, bytes),
            #[cfg(feature = "renet")]
            ServerTransport::Renet(endpoint) => endpoint.send_bytes(session, channel, bytes),
        }
    }

    /// 字节广播。
    pub fn broadcast_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        match self {
            #[cfg(feature = "local")]
            ServerTransport::Loopback(endpoint) => endpoint.broadcast_bytes(channel, bytes),
            #[cfg(feature = "renet")]
            ServerTransport::Renet(endpoint) => endpoint.broadcast_bytes(channel, bytes),
        }
    }

    /// drain 入站字节。
    pub fn drain_bytes(&mut self) -> Vec<(u64, ChannelId, Vec<u8>)> {
        match self {
            #[cfg(feature = "local")]
            ServerTransport::Loopback(endpoint) => endpoint.drain_incoming(),
            #[cfg(feature = "renet")]
            ServerTransport::Renet(endpoint) => endpoint.drain_incoming(),
        }
    }

    /// 已连接会话。
    pub fn sessions(&self) -> Vec<u64> {
        match self {
            #[cfg(feature = "local")]
            ServerTransport::Loopback(endpoint) => endpoint.sessions(),
            #[cfg(feature = "renet")]
            ServerTransport::Renet(endpoint) => endpoint.sessions(),
        }
    }
}

/// 客户端侧传输抽象（字节级）。
#[cfg(all(feature = "local", feature = "renet"))]
pub enum ClientTransport {
    /// Loopback 回环（单人/房主）。
    Loopback(crate::loopback::LoopbackClient),
    /// Renet（多人远端）。
    Renet(Box<crate::renet_transport::RenetClientEndpoint>),
}

/// 客户端侧传输抽象（字节级）。
#[cfg(all(feature = "local", not(feature = "renet")))]
pub enum ClientTransport {
    /// Loopback 回环（单人/房主）。
    Loopback(crate::loopback::LoopbackClient),
}

/// 客户端侧传输抽象（字节级）。
#[cfg(all(feature = "renet", not(feature = "local")))]
pub enum ClientTransport {
    /// Renet（多人远端）。
    Renet(Box<crate::renet_transport::RenetClientEndpoint>),
}

impl ClientTransport {
    /// 字节发送。
    pub fn send_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        match self {
            #[cfg(feature = "local")]
            ClientTransport::Loopback(endpoint) => endpoint.send_bytes(channel, bytes),
            #[cfg(feature = "renet")]
            ClientTransport::Renet(endpoint) => endpoint.send_bytes(channel, bytes),
        }
    }

    /// drain 入站字节。
    pub fn drain_bytes(&mut self) -> Vec<(ChannelId, Vec<u8>)> {
        match self {
            #[cfg(feature = "local")]
            ClientTransport::Loopback(endpoint) => endpoint.drain_incoming(),
            #[cfg(feature = "renet")]
            ClientTransport::Renet(endpoint) => endpoint.drain_incoming(),
        }
    }

    /// 是否已连接。
    pub fn is_connected(&self) -> bool {
        match self {
            #[cfg(feature = "local")]
            ClientTransport::Loopback(endpoint) => endpoint.is_connected(),
            #[cfg(feature = "renet")]
            ClientTransport::Renet(endpoint) => endpoint.is_connected(),
        }
    }
}

/// 服务器侧网络端点：只搬字节（注册表/序列化在调用方，§5.2）。
pub struct NetServerEndpoint {
    transport: ServerTransport,
    /// 入站字节缓冲（`poll` 拉取后暂存，`drain_channel_bytes` 读取）。
    incoming: Vec<(u64, ChannelId, Vec<u8>)>,
}

impl NetServerEndpoint {
    /// 包装一个字节传输。
    pub fn new(transport: ServerTransport) -> Self {
        NetServerEndpoint {
            transport,
            incoming: Vec::new(),
        }
    }

    /// 字节发送（序列化在调用方完成）。
    pub fn send_bytes(&mut self, session: u64, channel: ChannelId, bytes: Vec<u8>) {
        self.transport.send_bytes(session, channel, bytes);
    }

    /// 字节广播。
    pub fn broadcast_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        self.transport.broadcast_bytes(channel, bytes);
    }

    /// 拉取底层字节（每 tick/网络循环调用一次）。
    pub fn poll(&mut self) {
        self.incoming.extend(self.transport.drain_bytes());
    }

    /// drain 指定通道的入站字节（反序列化在调用方完成）。
    ///
    /// 字节所有权随接收时的一次堆分配转移，drain 不再复制。
    pub fn drain_channel_bytes(&mut self, channel: ChannelId) -> Vec<(u64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut rest = Vec::with_capacity(self.incoming.len());
        for (session, chan, bytes) in self.incoming.drain(..) {
            if chan == channel {
                out.push((session, bytes));
            } else {
                rest.push((session, chan, bytes));
            }
        }
        self.incoming = rest;
        out
    }

    /// 会话清单。
    pub fn sessions(&self) -> Vec<u64> {
        self.transport.sessions()
    }

    /// 访问底层传输（如 Renet 端点的 RTT / 断开）。
    pub fn transport(&mut self) -> &mut ServerTransport {
        &mut self.transport
    }
}

/// 客户端侧网络端点：只搬字节。
pub struct NetClientEndpoint {
    transport: ClientTransport,
    incoming: Vec<(ChannelId, Vec<u8>)>,
}

impl NetClientEndpoint {
    /// 包装一个字节传输。
    pub fn new(transport: ClientTransport) -> Self {
        NetClientEndpoint {
            transport,
            incoming: Vec::new(),
        }
    }

    /// 字节发送。
    pub fn send_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        self.transport.send_bytes(channel, bytes);
    }

    /// 拉取底层字节。
    pub fn poll(&mut self) {
        self.incoming.extend(self.transport.drain_bytes());
    }

    /// drain 指定通道的入站字节。
    pub fn drain_channel_bytes(&mut self, channel: ChannelId) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut rest = Vec::with_capacity(self.incoming.len());
        for (chan, bytes) in self.incoming.drain(..) {
            if chan == channel {
                out.push(bytes);
            } else {
                rest.push((chan, bytes));
            }
        }
        self.incoming = rest;
        out
    }

    /// 是否已连接。
    pub fn is_connected(&self) -> bool {
        self.transport.is_connected()
    }

    /// 访问底层传输。
    pub fn transport(&mut self) -> &mut ClientTransport {
        &mut self.transport
    }
}
