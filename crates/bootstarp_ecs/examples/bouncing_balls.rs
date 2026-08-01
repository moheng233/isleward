//! bouncing_balls — bootstarp_ecs 三世界最小示例。
//!
//! 演示框架核心能力（无渲染/网络，纯控制台输出）：
//! - **LogicWorld**（ServerApp）：权威模拟——重力、边界反弹，tick 节奏。
//! - **ClientWorld**（ClientApp）：本地表现——把球的位置画成 ASCII 圆点。
//! - **RenderWorld**：渲染快照——经 Extract 从 ClientWorld 拷贝（`worlds_mut`）。
//! - **拓扑调度**：`Before`/`After` + 零内容锚点系统。
//! - **Resource<T>**：单例资源承载模拟参数。
//! - **世界绑定**：三个系统特性分别注册进对应世界。
//!
//! 运行：`cargo run -p bootstarp_ecs --example bouncing_balls`

use bootstarp_ecs::prelude::*;

// ---------------------------------------------------------------------------
// 模拟参数（Resource 单例）
// ---------------------------------------------------------------------------

/// 模拟参数：作为 Resource 存入 LogicWorld。
struct SimParams {
    gravity: f32,
    /// 边界（球在 [-bound, bound] 内反弹）。
    bound: f32,
    /// 反弹能量保留系数。
    restitution: f32,
}

// ---------------------------------------------------------------------------
// LogicWorld 系统（服务端权威模拟）
// ---------------------------------------------------------------------------

/// 零内容系统：调度分隔锚点（"物理之后、表现之前"）。
struct AfterPhysics;
impl LogicSystem for AfterPhysics {
    fn run(&mut self, _world: &mut World) {}
}

/// 重力积分：v += g·dt；p += v·dt。
struct Gravity;
impl LogicSystem for Gravity {
    fn run(&mut self, world: &mut World) {
        const DT: f32 = 1.0 / 30.0; // tick_interval（30tps）
        let g = world
            .resource::<SimParams>()
            .map(|p| p.gravity)
            .unwrap_or(9.8);
        for (t, v) in world.query_mut::<(&mut Transform, &mut Velocity)>() {
            v.linvel.y -= g * DT;
            t.position += v.linvel * DT;
        }
    }
}

/// 边界反弹：y 越界则钳制并反转 y 速度。
struct Bounce;
impl LogicSystem for Bounce {
    fn run(&mut self, world: &mut World) {
        let (bound, rest) = world
            .resource::<SimParams>()
            .map(|p| (p.bound, p.restitution))
            .unwrap_or((10.0, 0.8));
        for (t, v) in world.query_mut::<(&mut Transform, &mut Velocity)>() {
            if t.position.y < -bound {
                t.position.y = -bound;
                v.linvel.y = v.linvel.y.abs() * rest; // 反弹向上
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ClientWorld 系统（本地表现）
// ---------------------------------------------------------------------------

/// 客户端表现系统：驱动 ClientWorld（本例为零操作，仅演示注册与拓扑）。
///
/// 真实场景中这里做动画机/音效/相机/插值。打印统一由 `print_heights` 完成。
struct AsciiDraw;
impl ClientSystem for AsciiDraw {
    fn run(&mut self, _world: &mut World) {
        // 零操作：仅演示 ClientSystem 的注册与驱动。
    }
}

// ---------------------------------------------------------------------------
// RenderWorld 系统（渲染快照：Extract 产物计数）
// ---------------------------------------------------------------------------

/// 渲染系统：消费 RenderWorld 快照（本例为零操作，仅演示注册）。
///
/// 真实场景中这里是六阶段管线的 Render 阶段。打印统一由 `print_heights` 完成。
struct CountSprites;
impl RenderSystem for CountSprites {
    fn run(&mut self, _world: &mut World) {
        // 零操作：仅演示 RenderSystem 的注册与驱动。
    }
}

/// 渲染快照组件：Extract 时从 ClientWorld 的 Transform 投影而来。
struct Sprite {
    y: f32,
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    // --- ServerApp：LogicWorld 权威模拟 ---
    let mut server_b = ServerApp::builder();
    server_b.init(|w| {
        // 模拟参数（Resource 单例）。
        w.insert_resource(SimParams {
            gravity: 40.0, // 加大重力，20 tick 内可见明显下落与反弹
            bound: 10.0,
            restitution: 0.85,
        });
        // 三个球：不同初始高度与初始速度（让运动在少量 tick 内可见）。
        let spawns = [
            (8.0_f32, 6.0_f32),  // 高起上抛 → 顶点后下落
            (5.0, 0.0),          // 中起自由落体
            (9.0, -8.0),         // 高起快速下抛 → 先触地反弹
        ];
        for (i, &(y, vy)) in spawns.iter().enumerate() {
            w.spawn((
                Transform::from_position(glam::Vec3::new(i as f32, y, 0.0)),
                Velocity::linear(glam::Vec3::new(0.0, vy, 0.0)),
            ));
        }
    });
    // 拓扑：Gravity、Bounce 都在 AfterPhysics 锚点之前。
    server_b.add_systems((
        Gravity.config().and_before::<AfterPhysics>(),
        Bounce.config().and_before::<AfterPhysics>(),
        AfterPhysics.config(),
    ));
    let mut server = server_b.build().unwrap();

    // --- ClientApp：ClientWorld（表现）+ RenderWorld（快照）---
    let mut client_b = ClientApp::builder();
    client_b.add_client_system(AsciiDraw.config());
    client_b.add_render_system(CountSprites.config());
    let mut client = client_b.build().unwrap();

    // --- 模拟 60 个 tick（每 5 tick 打印一次，可见触地反弹） ---
    println!("=== bouncing_balls（格 = 映射到 [0,20] 的高度，触 -10 反弹） ===");
    for tick in 0..60 {
        // 1) LogicWorld 权威模拟一个 tick。
        server.tick();

        // 2) 服务器 → 客户端下发（此处简化为直接搬运到 ClientWorld，真实场景走通道）。
        //    单机/房主：经 LoopbackEndpoint 通道（铁律二）；本例聚焦 ECS，省略传输。
        sync_logic_to_client(&mut server, &mut client);

        // 3) ClientWorld 表现一个 tick。
        client.tick_client();

        // 4) Extract：ClientWorld → RenderWorld（跨 world 纯数据拷贝）。
        extract(&mut client);

        // 5) RenderWorld 一帧。
        client.frame_render();

        // 每 5 tick 打印一次当前高度。
        if tick % 5 == 0 || tick == 59 {
            print_heights(tick, &mut client);
        }
    }
}

/// 打印当前 RenderWorld 快照高度（格）。
fn print_heights(tick: u32, client: &mut ClientApp) {
    let mut line = format!("tick {:>2}  ", tick);
    for s in client.render_world().query::<&Sprite>().iter() {
        let cell = ((s.y + 10.0).clamp(0.0, 20.0)) as usize;
        line.push_str(&format!("{:>3}", cell));
    }
    println!("{}", line);
}

/// 把 LogicWorld 的球同步到 ClientWorld（简化：清空后重建，真实走 NetId 映射）。
fn sync_logic_to_client(server: &mut ServerApp, client: &mut ClientApp) {
    let cw = client.client_world();
    // 清空 ClientWorld 旧球（简化；真实用 NetId → Entity 映射增量更新）。
    let entities: Vec<Entity> = {
        let mut v = Vec::new();
        for (e, _) in cw.query::<(Entity, &Transform)>().iter() {
            v.push(e);
        }
        v
    };
    for e in entities {
        let _ = cw.despawn(e);
    }
    // 从 LogicWorld 拷贝 Transform/Velocity 到 ClientWorld。
    for (t, v) in server.world().query::<(&Transform, &Velocity)>().iter() {
        cw.spawn((*t, *v));
    }
}

/// Extract：把 ClientWorld 的 Transform 投影为 RenderWorld 的 Sprite。
fn extract(client: &mut ClientApp) {
    let (cw, rw) = client.worlds_mut();
    // 清空 RenderWorld 旧快照（真实用 Entity ID 预保留按 ID 更新）。
    let entities: Vec<Entity> = {
        let mut v = Vec::new();
        for (e, _) in rw.query::<(Entity, &Sprite)>().iter() {
            v.push(e);
        }
        v
    };
    for e in entities {
        let _ = rw.despawn(e);
    }
    // 纯数据拷贝：Transform → Sprite（只取渲染所需的最小字段 y）。
    for t in cw.query::<&Transform>().iter() {
        rw.spawn((Sprite { y: t.position.y },));
    }
}
