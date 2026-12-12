//! 房主/单机融合示例：ServerApp + ClientApp 经 Loopback 对连通（铁律二）。
//!
//! 演示 App ↔ Net 融合：`ServerApp::loopback_pair()` 组装一对 builder，
//! tick 内置握手 + epoch 权威交接，游戏系统经 `endpoint()`/`channels()` 收发自定义消息。
//!
//! 运行：`cargo run -p bootstarp --example loopback_apps`

use bootstarp::prelude::*;

/// 服务器逻辑系统：drain 客户端移动包并回显。
struct MoveEcho;

impl LogicSystem for MoveEcho {
    fn run(&mut self, _world: &mut World, _ctx: &mut LogicCtx) {
        // 游戏系统经 world resource / 通道拿 App 句柄的范式见 DESIGN §5.2；
        // 本示例聚焦 App 层接线，服务器 tick 内置已完成握手与入站拉取。
    }
}

fn main() {
    // 组装一对房主/单机 App（Loopback 回环，通道绑定内置一致）。
    let (mut server_builder, client_builder) = ServerApp::loopback_pair();

    // 游戏在 builder 上追加系统与自定义通道（两端同序）。
    server_builder.add_system(MoveEcho.config());

    let mut server = server_builder.build().expect("ServerApp 构建失败");
    let mut client = client_builder.build().expect("ClientApp 构建失败");

    // 跑 3 个 tick：客户端首 tick 自动发起握手，服务器内置处理并回包。
    for tick in 1..=3 {
        client.tick_client();
        server.tick();
        println!(
            "tick {tick}: server sessions={:?} client connected={}",
            server.sessions(),
            client.is_connected()
        );
    }

    // 客户端权威移动上行（epoch 状态机 → PlayerMovePacket）。
    let mut epoch = ClientEpochState::new();
    let packet = epoch.next_move_packet(
        MoveMode::World {
            pos: [1.0, 0.0, 0.0],
            vel: [1.0, 0.0, 0.0],
        },
        (0.0, 0.0),
        true,
    );
    let player_move_chan = client.channels().player_move;
    if let Some(endpoint) = client.endpoint() {
        client_send(endpoint, player_move_chan, &packet);
        println!(
            "→ 客户端上行移动包 seq={} epoch={}",
            packet.seq, packet.base_epoch
        );
    }

    // 服务器 drain 移动包（epoch 一致 → 接受）。
    server.tick();
    let server_move_chan = server.channels().player_move;
    if let Some(endpoint) = server.endpoint() {
        let received = server_drain::<PlayerMovePacket>(endpoint, server_move_chan);
        for (session, pkt) in received {
            println!(
                "← 服务器收到会话 {session} 移动包 seq={} on_ground={}",
                pkt.seq, pkt.on_ground
            );
        }
    }
}
