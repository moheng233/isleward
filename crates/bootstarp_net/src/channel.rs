//! 通道模型（DESIGN.md §5.0 / §13）。
//!
//! 单机与多人唯一区别是传输实现（铁律二）：SimWorld 与 ClientWorld 之间
//! 通过**声明并注册通道**通信，消息类型 `M` 在编译期绑定到通道：
//!
//! - 三等级 [`Reliability`]（renet 原生）× 方向 [`Direction`]（S2C / C2S）。
//! - 通道 ID = bincode-next 的消息类型 **Schema Fingerprint**（u64），
//!   注册时映射为方向内递增索引（renet 端点把索引直接用作 renet 的 u8 ChannelId）。
//! - 指纹同时进入握手通道注册表（[`ChannelRegistry::entry_bytes`]），
//!   两端比对：类型定义变了 → 指纹变 → 协议漂移在握手期即可捕获（§13）。
//!
//! 端点收发以**字节**为界（`send_bytes` / `drain_incoming`），
//! 序列化/反序列化在**网络线程内**完成（§5.2：模拟线程不被包处理阻塞）。

use std::any::type_name;

use bincode_next::Fingerprint;
use bincode_next::config::Config;

/// 通道可靠性等级（§5.0，映射 renet `SendType`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reliability {
    /// 可靠 + 按序不丢（连接生命周期事件、体素全量快照、体素差分编辑、关键游戏事件）。
    ReliableOrdered,
    /// 可靠不保序（通道间独立流，避免大快照通道阻塞小消息的队头阻塞，§18 待定项）。
    ReliableUnordered,
    /// 允许丢，新到覆盖旧（物理实体高频位姿快照、实体状态快照、插值数据）。
    Unreliable,
}

/// 通道方向（§5.0）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// 服务器 → 客户端。
    S2C,
    /// 客户端 → 服务器。
    C2S,
}

/// 通道 ID：消息类型的 Schema Fingerprint 映射出的方向内索引。
///
/// - `index` 为注册顺序号（方向内递增）；renet 端点直接用它作 renet u8 ChannelId。
/// - `fingerprint` 为消息类型的 bincode-next Schema Fingerprint（u64），用于握手验证。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChannelId {
    /// 方向内索引（renet 端点映射为 u8 ChannelId）。
    pub index: u8,
    /// 消息类型的 Schema Fingerprint（握手验证，§13）。
    pub fingerprint: u64,
}

/// 通道元数据（不含 ID 本体，注册表按 `ChannelId.index` 索引）。
#[derive(Debug, Clone, Copy)]
pub struct ChannelInfo {
    /// 消息类型的 Schema Fingerprint。
    pub fingerprint: u64,
    /// 消息类型名（诊断 / 握手日志）。
    pub type_name: &'static str,
    /// 可靠性等级。
    pub reliability: Reliability,
    /// 方向。
    pub direction: Direction,
}

/// 通道注册表：按方向分槽，指纹 → 方向内索引。
///
/// 两端用**同一注册顺序**构建（同一协议定义，§13），保证索引一致。
#[derive(Debug, Default)]
pub struct ChannelRegistry {
    /// S2C 方向槽位（`index` 即 Vec 下标）。
    s2c: Vec<ChannelInfo>,
    /// C2S 方向槽位。
    c2s: Vec<ChannelInfo>,
}

impl ChannelRegistry {
    /// 新建空注册表。
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册通道：消息类型 `M` 在编译期绑定到通道，指纹由 `M` 的 schema 唯一确定。
    ///
    /// 同一 `M` 重复注册同一方向返回既有 ID；方向内通道数超过 `u8::MAX` 会 panic
    /// （协议不可能有 255+ 条单向通道）。
    ///
    /// `C` 为 bincode 编码配置（两端须一致，指纹含配置哈希）。
    pub fn register<M, C>(&mut self, direction: Direction, reliability: Reliability) -> ChannelId
    where
        M: Fingerprint<C>,
        C: Config,
    {
        let fingerprint = M::SCHEMA_HASH;
        let slots = match direction {
            Direction::S2C => &mut self.s2c,
            Direction::C2S => &mut self.c2s,
        };
        // 已注册（同类型同方向）→ 返回既有 ID。
        if let Some(index) = slots
            .iter()
            .position(|info| info.fingerprint == fingerprint)
        {
            return ChannelId {
                index: index as u8,
                fingerprint,
            };
        }
        let index = u8::try_from(slots.len()).expect("方向内通道数超过 u8::MAX");
        slots.push(ChannelInfo {
            fingerprint,
            type_name: type_name::<M>(),
            reliability,
            direction,
        });
        ChannelId { index, fingerprint }
    }

    /// 按 ID 取通道元数据。
    pub fn info(&self, id: ChannelId, direction: Direction) -> Option<&ChannelInfo> {
        let slots = match direction {
            Direction::S2C => &self.s2c,
            Direction::C2S => &self.c2s,
        };
        slots.get(id.index as usize)
    }

    /// 某方向的通道清单（握手交换用）。
    pub fn channels(&self, direction: Direction) -> &[ChannelInfo] {
        match direction {
            Direction::S2C => &self.s2c,
            Direction::C2S => &self.c2s,
        }
    }

    /// 握手通道注册表字节（§13）：两端比对，任一指纹/索引不一致即协议漂移。
    ///
    /// 格式：S2C 条数(varint u64) + 每条 (index u8 + fingerprint u64 LE)
    ///      + C2S 条数(varint u64) + 每条 (index u8 + fingerprint u64 LE)。
    /// 方向/可靠性由索引隐含（同一注册顺序两端一致），指纹是唯一比对面。
    pub fn entry_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + (self.s2c.len() + self.c2s.len()) * 9);
        for slots in [&self.s2c, &self.c2s] {
            encode_varint(&mut out, slots.len() as u64);
            for (index, info) in slots.iter().enumerate() {
                out.push(index as u8);
                out.extend_from_slice(&info.fingerprint.to_le_bytes());
            }
        }
        out
    }

    /// 比对远端握手字节与本地注册表；返回不匹配的指纹（空 = 一致）。
    pub fn verify_handshake(&self, remote: &[u8]) -> Vec<u64> {
        let local = self.entry_bytes();
        if local == remote {
            return Vec::new();
        }
        // 解析远端指纹集合，报告本地缺失的（诊断信息）。
        let remote_fps = parse_handshake_fingerprints(remote);
        let local_fps: std::collections::HashSet<u64> = self
            .s2c
            .iter()
            .chain(self.c2s.iter())
            .map(|info| info.fingerprint)
            .collect();
        remote_fps
            .into_iter()
            .filter(|fp| !local_fps.contains(fp))
            .collect()
    }
}

/// bincode-next 编码配置类型：standard + 指纹随包嵌入（§16 决策记录）。
///
/// `with_fingerprint` 使每条消息头携带 64 位 schema 指纹，
/// 类型定义变更 → 指纹变 → `decode_from_slice` 返回 `SchemaHashMismatch`。
/// 两端必须用同一配置类型（指纹含配置哈希）。
pub type WireConfig = bincode_next::config::Configuration<
    bincode_next::config::LittleEndian,
    bincode_next::config::Varint,
    bincode_next::config::NoLimit,
    bincode_next::config::SkipBitPacking,
    bincode_next::config::LsbFirst,
    bincode_next::config::FingerprintEnabled<0>,
    bincode_next::config::BincodeFormat,
>;

/// 构造编码配置（每次调用返回同类型值）。
pub fn bincode_config() -> WireConfig {
    bincode_next::config::standard().with_fingerprint()
}

/// 序列化消息（在网络线程调用，§5.2）。
pub fn encode_message<M>(msg: &M) -> Vec<u8>
where
    M: bincode_next::Encode + Fingerprint<WireConfig>,
{
    bincode_next::encode_to_vec(msg, bincode_config()).expect("消息序列化失败")
}

/// 反序列化消息（在网络线程调用，§5.2）。
///
/// 返回 `None` 表示指纹不匹配或字节损坏（协议漂移/丢包损坏，静默丢弃）。
pub fn decode_message<M>(bytes: &[u8]) -> Option<M>
where
    M: bincode_next::Decode<()> + Fingerprint<WireConfig>,
{
    bincode_next::decode_from_slice(bytes, bincode_config())
        .ok()
        .map(|(msg, _)| msg)
}

/// 简单 varint 编码（LEB128，握手注册表用，不引外部依赖）。
fn encode_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// 简单 varint 解码，返回 (值, 消耗字节数)。
fn decode_varint(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    let mut shift = 0;
    for (i, &byte) in bytes.iter().enumerate() {
        value |= u64::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Some((value, i + 1));
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

/// 解析握手字节中的全部指纹（顺序无关，诊断用）。
fn parse_handshake_fingerprints(bytes: &[u8]) -> Vec<u64> {
    let mut fps = Vec::new();
    let mut rest = bytes;
    for _ in 0..2 {
        let Some((count, used)) = decode_varint(rest) else {
            return fps;
        };
        rest = &rest[used..];
        for _ in 0..count {
            if rest.len() < 9 {
                return fps;
            }
            // 跳过 index（1B），读 fingerprint（8B LE）。
            fps.push(u64::from_le_bytes(rest[1..9].try_into().unwrap()));
            rest = &rest[9..];
        }
    }
    fps
}

#[cfg(test)]
mod tests {
    use bincode_next::{Decode, Encode};

    use super::*;

    #[derive(Encode, Decode, Fingerprint, PartialEq, Debug)]
    struct MsgA {
        x: u32,
    }

    #[derive(Encode, Decode, Fingerprint, PartialEq, Debug)]
    struct MsgB {
        y: String,
    }

    #[test]
    fn register_assigns_sequential_indices_per_direction() {
        let mut reg = ChannelRegistry::new();
        let a = reg.register::<MsgA, WireConfig>(Direction::S2C, Reliability::Unreliable);
        let b = reg.register::<MsgB, WireConfig>(Direction::S2C, Reliability::ReliableOrdered);
        let c = reg.register::<MsgA, WireConfig>(Direction::C2S, Reliability::Unreliable);
        assert_eq!(a.index, 0);
        assert_eq!(b.index, 1);
        assert_eq!(c.index, 0, "C2S 方向独立编号");
        assert_eq!(a.fingerprint, c.fingerprint);
        // 重复注册返回既有 ID。
        let a2 = reg.register::<MsgA, WireConfig>(Direction::S2C, Reliability::ReliableOrdered);
        assert_eq!(a, a2);
    }

    #[test]
    fn handshake_bytes_match_when_same_registrations() {
        let mut r1 = ChannelRegistry::new();
        r1.register::<MsgA, WireConfig>(Direction::S2C, Reliability::Unreliable);
        r1.register::<MsgB, WireConfig>(Direction::C2S, Reliability::ReliableOrdered);
        let mut r2 = ChannelRegistry::new();
        r2.register::<MsgA, WireConfig>(Direction::S2C, Reliability::Unreliable);
        r2.register::<MsgB, WireConfig>(Direction::C2S, Reliability::ReliableOrdered);
        assert_eq!(r1.entry_bytes(), r2.entry_bytes());
        assert!(r1.verify_handshake(&r2.entry_bytes()).is_empty());
    }

    #[test]
    fn handshake_detects_protocol_drift() {
        let mut r1 = ChannelRegistry::new();
        r1.register::<MsgA, WireConfig>(Direction::S2C, Reliability::Unreliable);
        let mut r2 = ChannelRegistry::new();
        // r2 未注册 MsgA → 本地缺远端指纹。
        r2.register::<MsgB, WireConfig>(Direction::S2C, Reliability::Unreliable);
        let missing = r1.verify_handshake(&r2.entry_bytes());
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0], <MsgB as Fingerprint<WireConfig>>::SCHEMA_HASH);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let msg = MsgA { x: 42 };
        let bytes = encode_message(&msg);
        assert_eq!(decode_message::<MsgA>(&bytes), Some(msg));
        // 指纹不匹配（按 MsgB 解码）→ None。
        assert!(decode_message::<MsgB>(&bytes).is_none());
    }
}
