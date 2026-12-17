//! 客户端权威移动的 epoch 权威交接协议（DESIGN.md §7 / §8.4，三次转向）。
//!
//! **客户端权威移动 + 服务器一票否决**：服务器永远不直接积分玩家位置，
//! 只发修正令。修正用 **epoch 状态纪元**使交接显式、有序、可 ack：
//!
//! 1. 客户端收到 [`ForceMovementPacket`]：状态**硬重置**为包内值，
//!    `base_epoch` 更新，后续上行带新纪元。
//! 2. 服务端收到 [`PlayerMovePacket`]：`base_epoch` 落后 → **直接丢弃**
//!    （基于被推翻的旧状态算出）；一致 → 接受并校验（§8.4 L1/L2）。
//! 3. 击退类"只改速度"的介入走同一通道：客户端把 `vel` 叠加进自己的模拟继续跑。

use bincode_next::{Decode, Encode, Fingerprint};

/// 移动坐标模式（§5.3 双坐标模式）。
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode, Fingerprint)]
pub enum MoveMode {
    /// 世界坐标（在地上/自由空间）：客户端发自身 pos/vel。
    World {
        /// 位置。
        pos: [f32; 3],
        /// 速度。
        vel: [f32; 3],
    },
    /// 锚定坐标（在载具上，§9.2）：客户端发 `(载具ID, localPos, localRot)`。
    /// 站在船上的角色同步免费：船动他自动跟着动，只在走动时发局部坐标增量。
    Anchored {
        /// 承载载具的 NetId。
        body: u32,
        /// 载具局部位置。
        local_pos: [f32; 3],
        /// 载具局部朝向（四元数 xyzw）。
        local_rot: [f32; 4],
    },
}

/// 客户端 → 服务端：移动状态上行（C2S · Unreliable 通道）。
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode, Fingerprint)]
pub struct PlayerMovePacket {
    /// 客户端本地递增序列号。
    pub seq: u32,
    /// 客户端当前承认的权威纪元。
    pub base_epoch: u32,
    /// 移动坐标模式（世界/锚定）。
    pub mode: MoveMode,
    /// 朝向（yaw, pitch，弧度）。
    pub yaw_pitch: (f32, f32),
    /// 是否着地。
    pub on_ground: bool,
}

/// 服务端 → 客户端：强制修正（S2C · ReliableOrdered 通道）。
///
/// 服务器每次强制介入（传送/击退/坠落重生/反作弊纠正）`epoch` +1。
#[derive(Debug, Clone, Copy, PartialEq, Encode, Decode, Fingerprint)]
pub struct ForceMovementPacket {
    /// 服务端递增的权威纪元。
    pub epoch: u32,
    /// 权威位置。
    pub pos: [f32; 3],
    /// 权威速度（击退 = 给一个速度冲量）。
    pub vel: [f32; 3],
}

/// 客户端侧权威纪元状态机。
///
/// 持有本地承认的纪元与当前位姿；收到 [`ForceMovementPacket`] 硬重置。
#[derive(Debug, Clone, Default)]
pub struct ClientEpochState {
    /// 客户端当前承认的权威纪元。
    pub base_epoch: u32,
    /// 本端上行序列号（递增）。
    pub seq: u32,
}

impl ClientEpochState {
    /// 新建。
    pub fn new() -> Self {
        Self::default()
    }

    /// 构造一个上行包（携带当前纪元，seq 递增）。
    pub fn next_move_packet(
        &mut self,
        mode: MoveMode,
        yaw_pitch: (f32, f32),
        on_ground: bool,
    ) -> PlayerMovePacket {
        self.seq = self.seq.wrapping_add(1);
        PlayerMovePacket {
            seq: self.seq,
            base_epoch: self.base_epoch,
            mode,
            yaw_pitch,
            on_ground,
        }
    }

    /// 收到强制修正：纪元更新（硬重置位姿由调用方用包内 pos/vel 执行）。
    ///
    /// 返回 `true` 表示纪元前进（应硬重置）；`false` 表示过期修正包（丢弃）。
    pub fn accept_force(&mut self, packet: &ForceMovementPacket) -> bool {
        if packet.epoch <= self.base_epoch {
            return false;
        }
        self.base_epoch = packet.epoch;
        true
    }
}

/// 服务端侧纪元状态（每个受控玩家一份）。
#[derive(Debug, Clone, Default)]
pub struct ServerEpochState {
    /// 当前权威纪元（每次强制介入 +1）。
    pub epoch: u32,
    /// 已收到的最大上行 seq（乱序检测用）。
    pub last_seq: u32,
}

impl ServerEpochState {
    /// 新建。
    pub fn new() -> Self {
        Self::default()
    }

    /// 收到上行包：纪元一致才接受（落后纪元直接丢弃，§8.4 规则 2）。
    pub fn accept_move(&mut self, packet: &PlayerMovePacket) -> bool {
        if packet.base_epoch != self.epoch {
            return false;
        }
        self.last_seq = packet.seq;
        true
    }

    /// 发起强制介入（纪元 +1，返回待下发修正包）。
    pub fn force(&mut self, pos: [f32; 3], vel: [f32; 3]) -> ForceMovementPacket {
        self.epoch += 1;
        ForceMovementPacket {
            epoch: self.epoch,
            pos,
            vel,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_mode() -> MoveMode {
        MoveMode::World {
            pos: [0.0; 3],
            vel: [0.0; 3],
        }
    }

    #[test]
    fn stale_epoch_packets_dropped() {
        let mut server = ServerEpochState::new();
        let mut client = ClientEpochState::new();
        // 客户端上行（纪元 0）→ 接受。
        let packet = client.next_move_packet(world_mode(), (0.0, 0.0), true);
        assert!(server.accept_move(&packet));
        // 服务器强制介入 → epoch 1。
        let force = server.force([1.0, 0.0, 0.0], [0.0; 3]);
        assert_eq!(force.epoch, 1);
        // 客户端尚未收到修正，仍用纪元 0 上行 → 丢弃。
        let stale = client.next_move_packet(world_mode(), (0.0, 0.0), true);
        assert!(!server.accept_move(&stale));
        // 客户端收到修正 → 纪元前进，后续上行被接受。
        assert!(client.accept_force(&force));
        let fresh = client.next_move_packet(world_mode(), (0.0, 0.0), true);
        assert!(server.accept_move(&fresh));
        // 过期修正包不再重置。
        assert!(!client.accept_force(&force));
    }

    #[test]
    fn knockback_uses_same_channel() {
        let mut server = ServerEpochState::new();
        // 击退 = vel 冲量，走同一修正通道。
        let knockback = server.force([0.0; 3], [0.0, 5.0, 0.0]);
        assert_eq!(knockback.vel[1], 5.0);
    }

    #[test]
    fn packet_serde_roundtrip() {
        let packet = PlayerMovePacket {
            seq: 7,
            base_epoch: 2,
            mode: MoveMode::Anchored {
                body: 42,
                local_pos: [1.0, 2.0, 3.0],
                local_rot: [0.0, 0.0, 0.0, 1.0],
            },
            yaw_pitch: (0.5, -0.2),
            on_ground: false,
        };
        let bytes = crate::channel::encode_message(&packet);
        let decoded = crate::channel::decode_message::<PlayerMovePacket>(&bytes).expect("解码");
        assert_eq!(decoded, packet);
    }
}
