//! LoopbackEndpoint：单人/房主的进程内 mpsc 回环（DESIGN.md §5.0 / §11，铁律二）。
//!
//! 单人与多人同协议栈，仅换传输实现：房主/单机进程内 SimWorld 与 ClientWorld
//! 经本回环互发字节消息，代码路径与多人完全一致；可注入延迟/丢包做本地鲁棒性测试。
//!
//! 端点收发以字节为界，序列化/反序列化由调用方（网络线程）完成（§5.2）。

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::channel::ChannelId;

/// 单端会话 ID：loopback 对只有一个对端，恒为 0。
pub const LOOPBACK_SESSION_ID: u64 = 0;

/// 回环中的待投递消息（延迟注入时暂存）。
struct PendingMessage {
    /// 目标通道。
    channel: ChannelId,
    /// 原始字节。
    bytes: Vec<u8>,
    /// 最早可投递时刻。
    deliver_at: Instant,
}

/// 回环链路的一端邮箱（对端 send → 本端 recv）。
struct Mailbox {
    /// 已就绪消息（延迟注入后到期才被移入）。
    ready: VecDeque<(ChannelId, Vec<u8>)>,
    /// 延迟注入暂存队列（按 deliver_at 排序）。
    pending: VecDeque<PendingMessage>,
}

impl Mailbox {
    fn new() -> Self {
        Mailbox {
            ready: VecDeque::new(),
            pending: VecDeque::new(),
        }
    }

    /// 投递一条消息（注入延迟则暂存，否则直接就绪）。
    fn deliver(&mut self, channel: ChannelId, bytes: Vec<u8>, now: Instant, delay: Duration) {
        if delay.is_zero() {
            self.ready.push_back((channel, bytes));
        } else {
            self.pending.push_back(PendingMessage {
                channel,
                bytes,
                deliver_at: now + delay,
            });
        }
    }

    /// 把到期暂存消息移入就绪队列，然后 drain 全部就绪消息。
    fn drain_ready(&mut self, now: Instant) -> Vec<(ChannelId, Vec<u8>)> {
        // pending 按 deliver_at 入队（近似有序），把到期项逐个移出。
        while let Some(front) = self.pending.front() {
            if front.deliver_at > now {
                break;
            }
            let msg = self.pending.pop_front().expect("front 存在");
            self.ready.push_back((msg.channel, msg.bytes));
        }
        self.ready.drain(..).collect()
    }
}

/// 回环链路两端共享的传输状态。
struct LoopbackLink {
    /// server 端邮箱（client → server 方向投递进此）。
    server_box: Arc<Mutex<Mailbox>>,
    /// client 端邮箱（server → client 方向投递进此）。
    client_box: Arc<Mutex<Mailbox>>,
    /// 延迟注入（每个方向各自的单程延迟）。
    delay: Duration,
    /// 丢包注入（0.0 ~ 1.0 概率，仅对 Unreliable 语义通道生效由调用方决定；此处按字节无差别丢弃）。
    packet_loss: f64,
}

impl LoopbackLink {
    /// 是否按丢包注入丢弃本条消息。
    fn should_drop(&self) -> bool {
        self.packet_loss > 0.0 && rand::random::<f64>() < self.packet_loss
    }
}

/// Loopback 服务器端端点（SimWorld 侧）。
pub struct LoopbackServer {
    link: Arc<LoopbackLink>,
    /// 暂存待发的（本会话只有对端一个）。
    _marker: (),
}

impl LoopbackServer {
    /// 向客户端发送一条通道消息（字节已在网络线程序列化好）。
    pub fn send_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        if self.link.should_drop() {
            return;
        }
        let delay = self.link.delay;
        let now = Instant::now();
        self.link
            .client_box
            .lock()
            .expect("client_box 中毒")
            .deliver(channel, bytes, now, delay);
    }

    /// 向客户端广播（回环只有一个对端，与 `send_bytes` 相同）。
    pub fn broadcast_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        self.send_bytes(channel, bytes);
    }

    /// drain 本端已就绪的入站消息（`loopback_pair` 的 client → server 方向）。
    pub fn drain_incoming(&mut self) -> Vec<(u64, ChannelId, Vec<u8>)> {
        let now = Instant::now();
        let mut box_guard = self.link.server_box.lock().expect("server_box 中毒");
        box_guard
            .drain_ready(now)
            .into_iter()
            .map(|(c, b)| (LOOPBACK_SESSION_ID, c, b))
            .collect()
    }

    /// 当前已连接会话（回环恒有一个对端）。
    pub fn sessions(&self) -> Vec<u64> {
        vec![LOOPBACK_SESSION_ID]
    }

    /// 回环延迟恒为 0（注入延迟模拟的是链路而非 RTT 统计）。
    pub fn rtt(&self, _session: u64) -> f64 {
        0.0
    }
}

/// Loopback 客户端端点（ClientWorld 侧）。
pub struct LoopbackClient {
    link: Arc<LoopbackLink>,
}

impl LoopbackClient {
    /// 向服务器发送一条通道消息（字节已在网络线程序列化好）。
    pub fn send_bytes(&mut self, channel: ChannelId, bytes: Vec<u8>) {
        if self.link.should_drop() {
            return;
        }
        let delay = self.link.delay;
        let now = Instant::now();
        self.link
            .server_box
            .lock()
            .expect("server_box 中毒")
            .deliver(channel, bytes, now, delay);
    }

    /// drain 本端已就绪的入站消息（`loopback_pair` 的 server → client 方向）。
    pub fn drain_incoming(&mut self) -> Vec<(ChannelId, Vec<u8>)> {
        let now = Instant::now();
        let mut box_guard = self.link.client_box.lock().expect("client_box 中毒");
        box_guard.drain_ready(now)
    }

    /// 回环恒连接。
    pub fn is_connected(&self) -> bool {
        true
    }

    /// 回环 RTT 恒为 0。
    pub fn rtt(&self) -> f64 {
        0.0
    }
}

/// 创建一对连通的 Loopback 端点（无延迟/丢包注入）。
pub fn loopback_pair() -> (LoopbackServer, LoopbackClient) {
    loopback_pair_with(Duration::ZERO, 0.0)
}

/// 创建一对带延迟/丢包注入的 Loopback 端点（§11：本地鲁棒性测试）。
///
/// - `delay`：单程延迟（RTT = 2 × delay）。
/// - `packet_loss`：0.0~1.0 丢包概率（对每个方向的每条消息独立判定）。
pub fn loopback_pair_with(delay: Duration, packet_loss: f64) -> (LoopbackServer, LoopbackClient) {
    let link = Arc::new(LoopbackLink {
        server_box: Arc::new(Mutex::new(Mailbox::new())),
        client_box: Arc::new(Mutex::new(Mailbox::new())),
        delay,
        packet_loss,
    });
    (
        LoopbackServer {
            link: Arc::clone(&link),
            _marker: (),
        },
        LoopbackClient { link },
    )
}

/// 跨线程对：与 [`loopback_pair`] 语义相同，端点可 `move` 进两个模拟线程。
///
/// 内部共享 `Mutex<Mailbox>` 跨线程安全（铁律一允许的通道消息传递，
/// 邮箱只承载不可变字节消息，不包裹游戏状态）。
pub fn threaded_loopback_pair() -> (LoopbackServer, LoopbackClient) {
    let link = Arc::new(LoopbackLink {
        server_box: Arc::new(Mutex::new(Mailbox::new())),
        client_box: Arc::new(Mutex::new(Mailbox::new())),
        delay: Duration::ZERO,
        packet_loss: 0.0,
    });
    (
        LoopbackServer {
            link: Arc::clone(&link),
            _marker: (),
        },
        LoopbackClient { link },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::ChannelId;

    fn chan(index: u8) -> ChannelId {
        ChannelId {
            index,
            fingerprint: 0xABCD,
        }
    }

    #[test]
    fn loopback_roundtrip_zero_latency() {
        let (mut server, mut client) = loopback_pair();
        client.send_bytes(chan(1), b"hello".to_vec());
        let incoming = server.drain_incoming();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].1, chan(1));
        assert_eq!(incoming[0].2, b"hello");

        server.send_bytes(chan(2), b"world".to_vec());
        let incoming = client.drain_incoming();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].0, chan(2));
        assert_eq!(incoming[0].1, b"world");
    }

    #[test]
    fn loopback_delay_injection() {
        let (mut server, mut client) = loopback_pair_with(Duration::from_millis(50), 0.0);
        client.send_bytes(chan(0), b"ping".to_vec());
        // 立即 drain：消息还在暂存队列。
        assert!(server.drain_incoming().is_empty());
        // 等待超过延迟后 drain：消息就绪。
        std::thread::sleep(Duration::from_millis(60));
        let incoming = server.drain_incoming();
        assert_eq!(incoming.len(), 1);
    }

    #[test]
    fn loopback_full_packet_loss() {
        let (mut server, mut client) = loopback_pair_with(Duration::ZERO, 1.0);
        client.send_bytes(chan(0), b"lost".to_vec());
        assert!(server.drain_incoming().is_empty());
    }

    #[test]
    fn threaded_pair_is_send_across_threads() {
        let (mut server, mut client) = threaded_loopback_pair();
        let handle = std::thread::spawn(move || {
            client.send_bytes(chan(3), b"from-thread".to_vec());
        });
        handle.join().expect("线程 panic");
        let incoming = server.drain_incoming();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].2, b"from-thread");
    }
}
