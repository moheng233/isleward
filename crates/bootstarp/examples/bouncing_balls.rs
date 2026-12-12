//! bouncing_balls — bootstarp 融合示例（ECS ↔ Render，三世界 + 调度上下文）。
//!
//! 演示 `bootstarp` 聚合 crate 的完整融合：
//! - **LogicWorld**（ServerApp）：权威模拟——重力 + 边界反弹，游戏状态持有之，update 钩子驱动。
//! - **ClientWorld**：本地表现——经 sync（模拟 loopback 下发）接收球位置。
//! - **RenderWorld**：渲染快照——Extract 从 ClientWorld 拷贝，RenderSystem 用
//!   **调度上下文 `RenderCtx`**（device/queue/surface/format）画彩色三角形。
//! - **调度上下文（组件之外的 Context）**：渲染所需 GPU 句柄不是组件/Resource，
//!   而是每个渲染刻以 `&mut RenderCtx` 传入——这是本示例的核心演示点。
//! - **单机不抄近路（铁律二）**：ServerApp 与 ClientApp 同进程，经 sync 函数模拟 loopback 下发。
//!
//! 运行：`cargo run -p bootstarp --example bouncing_balls`

use bootstarp::prelude::*;

// ---------------------------------------------------------------------------
// 模拟参数与世界状态
// ---------------------------------------------------------------------------

/// 模拟参数（Resource 单例，存 LogicWorld）。
struct SimParams {
    gravity: f32,
    bound: f32,
    restitution: f32,
}

// ---------------------------------------------------------------------------
// LogicWorld 系统（服务端权威模拟）
// ---------------------------------------------------------------------------

/// 零内容系统：调度分隔锚点（"物理之后、下发之前"）。
struct AfterPhysics;
impl LogicSystem for AfterPhysics {
    fn run(&mut self, _world: &mut World, _ctx: &mut LogicCtx) {}
}

/// 重力积分 + 边界反弹。
struct GravityBounce;
impl LogicSystem for GravityBounce {
    fn run(&mut self, world: &mut World, _ctx: &mut LogicCtx) {
        const DT: f32 = 1.0 / 30.0;
        let (g, bound, rest) = world
            .resource::<SimParams>()
            .map(|p| (p.gravity, p.bound, p.restitution))
            .unwrap_or((9.8, 10.0, 0.8));
        for (t, v) in world.query_mut::<(&mut Transform, &mut Velocity)>() {
            v.linvel.y -= g * DT;
            t.position += v.linvel * DT;
            if t.position.y < -bound {
                t.position.y = -bound;
                v.linvel.y = v.linvel.y.abs() * rest;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ClientWorld 系统（本地表现）
// ---------------------------------------------------------------------------

/// 客户端表现系统（本例零操作，仅演示注册；真实做动画/相机/插值）。
struct Present;
impl ClientSystem for Present {
    fn run(&mut self, _world: &mut World, _ctx: &mut ClientCtx) {}
}

// ---------------------------------------------------------------------------
// RenderWorld 系统（用调度上下文 RenderCtx 渲染）
// ---------------------------------------------------------------------------

/// 渲染快照组件：Extract 时从 ClientWorld 的 Transform 投影而来（NDC y 偏移）。
#[derive(Clone, Copy)]
struct BallSprite {
    offset: f32,
}

/// 渲染系统：读 RenderWorld 快照，用 `ctx: &mut RenderCtx` 画一组彩色三角形。
///
/// 核心演示：渲染所需 GPU 句柄经**调度上下文**传入——`ctx.acquire()` 取帧、
/// `ctx.device/queue` 录制、`ctx.present()` 提交。
struct DrawBalls {
    pipeline: std::sync::Mutex<Option<wgpu::RenderPipeline>>,
}

impl DrawBalls {
    fn new() -> Self {
        DrawBalls {
            pipeline: std::sync::Mutex::new(None),
        }
    }

    /// 惰性创建渲染管线（首个渲染刻，拿到 surface_format 后）。
    fn ensure_pipeline(&self, ctx: &RenderCtx) -> wgpu::RenderPipeline {
        let mut guard = self.pipeline.lock().unwrap();
        if let Some(p) = guard.as_ref() {
            return p.clone();
        }
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("balls"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
struct VsOut { @builtin(position) pos: vec4f, @location(0) col: vec4f };

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @location(0) offset: f32) -> VsOut {
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f((xy * 2.0 - 1.0) * 0.2 + vec2f(0.0, offset), 0.0, 1.0);
    out.col = vec4f(xy, 1.0 - xy.x, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return in.col;
}
"#
                .into(),
            ),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("balls"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("balls"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<f32>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32,
                    }],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ctx.surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        *guard = Some(pipeline.clone());
        pipeline
    }
}

impl RenderSystem for DrawBalls {
    fn run(&mut self, world: &mut World, ctx: &mut RenderCtx) {
        let pipeline = self.ensure_pipeline(ctx);

        // 收集本帧所有球的 NDC 偏移（渲染快照）。
        let offsets: Vec<f32> = world
            .query::<&BallSprite>()
            .iter()
            .map(|s| s.offset)
            .collect();
        if offsets.is_empty() {
            return;
        }

        // 上传实例数据（NDC 偏移）。
        use bytemuck::cast_slice;
        let vbuf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offsets"),
            size: (offsets.len() * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&vbuf, 0, cast_slice(&offsets));

        // 取帧 → 录制 → 提交 → present（全程用调度上下文 ctx）。
        let Some(tex) = ctx.acquire() else { return };
        let view = tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("balls"),
            });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("balls"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..3, 0..offsets.len() as u32);
        }
        ctx.queue.submit([enc.finish()]);
        ctx.present(tex);
    }
}

// ---------------------------------------------------------------------------
// 游戏状态：持有 ServerApp（铁律二：ServerApp 与 ClientApp 同进程）
// ---------------------------------------------------------------------------

/// 游戏状态：服务器模拟（LogicWorld）+ 客户端下发的同步逻辑。
struct Game {
    server: ServerApp,
}

impl Game {
    /// 每帧：服务器模拟一个 tick → sync（模拟 loopback 下发到 ClientWorld）。
    fn drive_server(&mut self, client_app: &mut ClientApp) {
        // 1) LogicWorld 权威模拟一个 tick。
        self.server.tick();
        // 2) 服务器 → 客户端下发（简化：直接搬运；真实走 NetId 映射 + 通道）。
        sync_logic_to_client(&mut self.server, client_app);
    }
}

/// 把 LogicWorld 的球同步到 ClientWorld（简化：清空后重建；真实用 NetId 增量映射）。
fn sync_logic_to_client(server: &mut ServerApp, client_app: &mut ClientApp) {
    let cw = client_app.client_world();
    let entities: Vec<Entity> = cw
        .query::<(Entity, &Transform)>()
        .iter()
        .map(|(e, _)| e)
        .collect();
    for e in entities {
        let _ = cw.despawn(e);
    }
    for (t, v) in server.world().query::<(&Transform, &Velocity)>().iter() {
        cw.spawn((*t, *v));
    }
}

/// Extract：把 ClientWorld 的 Transform 投影为 RenderWorld 的 BallSprite（纯数据拷贝）。
fn extract_balls(cw: &mut World, rw: &mut World, _frame: &RenderFrame) -> GameResult {
    let entities: Vec<Entity> = rw
        .query::<(Entity, &BallSprite)>()
        .iter()
        .map(|(e, _)| e)
        .collect();
    for e in entities {
        let _ = rw.despawn(e);
    }
    for t in cw.query::<&Transform>().iter() {
        // 世界高度 [-10, 10] → NDC [-1, 1]。
        let offset = (t.position.y / 10.0).clamp(-1.0, 1.0);
        rw.spawn((BallSprite { offset },));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> GameResult {
    let (conf, event_loop) = ContextBuilder::new("bouncing_balls", "isleward")
        .window_mode(WindowMode::default().dimensions(800.0, 600.0))
        .build()?;

    bootstarp::ecs_bridge::run_with(
        conf,
        event_loop,
        // 注册系统到 ClientAppBuilder。
        |_ctx, app| {
            app.add_client_system(Present.config());
            app.add_render_system(DrawBalls::new().config());
        },
        // 构造游戏状态：ServerApp（LogicWorld 权威模拟）。
        |_ctx| {
            let mut server_b = ServerApp::builder();
            server_b.init(|w| {
                w.insert_resource(SimParams {
                    gravity: 40.0,
                    bound: 10.0,
                    restitution: 0.85,
                });
                let spawns = [(8.0_f32, 6.0_f32), (5.0, 0.0), (9.0, -8.0)];
                for (i, &(y, vy)) in spawns.iter().enumerate() {
                    w.spawn((
                        Transform::from_position(glam::Vec3::new(i as f32, y, 0.0)),
                        Velocity::linear(glam::Vec3::new(0.0, vy, 0.0)),
                    ));
                }
            });
            server_b.add_systems((
                GravityBounce.config().and_before::<AfterPhysics>(),
                AfterPhysics.config(),
            ));
            Game {
                server: server_b.build().unwrap(),
            }
        },
        // 配置钩子：update 驱动 server+sync；Extract 拷贝到 RenderWorld。
        |handler| {
            handler
                .with_update(|client_app, game, _ctx| {
                    game.drive_server(client_app);
                    Ok(())
                })
                .with_extract(extract_balls)
        },
    )
}
