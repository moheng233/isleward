//! App 层：三个世界 + 三个系统 trait + 两个进程角色容器。
//!
//! 游戏进程同时运行 **ServerWorld** 与 **ClientWorld**（铁律二：单机不抄近路，
//! 房主/单机进程内同时跑 ServerApp 与 ClientApp，经通道通信）。本模块把
//! `bootstarp_ecs` 的无世界绑定基础设施实例化为具体三世界（DESIGN.md §2）：
//!
//! - [`LogicWorld`]：服务端权威模拟（`Ctx = ()`，headless）。
//! - [`ClientWorld`]：本地玩家权威 + 表现（`Ctx = ()`，输入经 Resource/通道进入）。
//! - [`RenderWorld`]：渲染快照（`Ctx = RenderFrame`，主线程帧渲染句柄）。
//!
//! ## 调度上下文（组件之外的 Context）
//!
//! 每个世界的系统 trait 的 `run(&mut World, ctx: &mut C)` 接收**调度上下文 `C`**：
//! 由驱动线程在每个调度刻构造、刻末析构，承载不属于组件的外部句柄。
//! - Logic/Client 世界 `Ctx = ()`（无外部句柄）。
//! - Render 世界 `Ctx = RenderFrame`（device/queue/surface/format），
//!   **主线程**（部分平台强制渲染在主线程）在帧内构造，RenderSystem 用它自主 acquire/present。
//!
//! ## 线程模型（DESIGN.md §6）
//!
//! - **RenderWorld 跑主线程**（winit/wgpu 帧循环，部分平台强制）。
//! - **ClientWorld 跑客户端模拟线程**（30Hz tick 自驱）。
//! - **LogicWorld 跑服务器模拟线程**（30Hz tick 自驱）。
//!
//! 世界之间只许消息 + Extract 拷贝，不许共享内存（铁律一）。

use bootstarp_ecs::World;
use bootstarp_ecs::prelude::{
    ErasedSystem, IntoSystemConfigs, Schedule, ScheduleError, SystemConfig, TickClock,
};

use crate::RenderFrame;
use crate::net::{ClientChannels, ServerChannels};
use bootstarp_net::endpoint::{NetClientEndpoint, NetServerEndpoint};

// ---------------------------------------------------------------------------
// 三个世界的调度上下文类型
// ---------------------------------------------------------------------------

/// LogicWorld 调度上下文：headless 服务端，无外部句柄。
pub type LogicCtx = ();
/// ClientWorld 调度上下文：输入经 Resource/通道进入，不占用 ctx。
pub type ClientCtx = ();
/// RenderWorld 调度上下文：主线程帧渲染句柄（device/queue/surface/format）。
pub type RenderCtx = RenderFrame;

// ---------------------------------------------------------------------------
// 世界标记
// ---------------------------------------------------------------------------

/// 世界标记：LogicWorld（服务端权威模拟）。
pub struct LogicWorld;
/// 世界标记：ClientWorld（本地玩家权威 + 表现）。
pub struct ClientWorld;
/// 世界标记：RenderWorld（渲染快照）。
pub struct RenderWorld;

// ---------------------------------------------------------------------------
// 三个系统 trait
// ---------------------------------------------------------------------------

/// 逻辑系统：运行于 LogicWorld（服务端权威模拟）。
///
/// AI、物理（除玩家自身）、伤害结算、世界规则——tick 节奏（30Hz 模拟主循环）。
/// `ctx` 为 LogicWorld 调度上下文（`()`，无外部句柄）。
pub trait LogicSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = LogicWorld，ctx = LogicWorld 调度上下文）。
    fn run(&mut self, world: &mut World, ctx: &mut LogicCtx);
}

/// 客户端系统：运行于 ClientWorld（本地玩家权威 + 表现）。
///
/// 本地玩家移动控制（权威）、动画、音效、相机、乐观反馈——tick 节奏（30Hz 模拟）。
/// `ctx` 为 ClientWorld 调度上下文（`()`；输入经 Resource/通道进入）。
pub trait ClientSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = ClientWorld，ctx = ClientWorld 调度上下文）。
    fn run(&mut self, world: &mut World, ctx: &mut ClientCtx);
}

/// 渲染系统：运行于 RenderWorld（渲染快照）。
///
/// extract / prepare / queue / 自定义 pass——frame 节奏（主线程渲染循环）。
/// `ctx` 为 [`RenderFrame`]：主线程在帧内构造的渲染句柄，RenderSystem 用它
/// 自主 acquire_frame / 录制命令 / present。
pub trait RenderSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = RenderWorld，ctx = RenderWorld 帧渲染上下文）。
    fn run(&mut self, world: &mut World, ctx: &mut RenderCtx);
}

// ---------------------------------------------------------------------------
// ErasedSystem 包装（把系统 trait 接入 bootstarp_ecs 调度）
// ---------------------------------------------------------------------------

struct LogicErased<S: LogicSystem>(S);
impl<S: LogicSystem> ErasedSystem<LogicCtx> for LogicErased<S> {
    fn type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        LogicSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World, ctx: &mut LogicCtx) {
        LogicSystem::run(&mut self.0, world, ctx);
    }
}

struct ClientErased<S: ClientSystem>(S);
impl<S: ClientSystem> ErasedSystem<ClientCtx> for ClientErased<S> {
    fn type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        ClientSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World, ctx: &mut ClientCtx) {
        ClientSystem::run(&mut self.0, world, ctx);
    }
}

struct RenderErased<S: RenderSystem>(S);
impl<S: RenderSystem> ErasedSystem<RenderCtx> for RenderErased<S> {
    fn type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        RenderSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World, ctx: &mut RenderCtx) {
        RenderSystem::run(&mut self.0, world, ctx);
    }
}

// ---------------------------------------------------------------------------
// 各世界系统扩展（产出对应世界 Ctx 的 SystemConfig）
// ---------------------------------------------------------------------------

use std::any::TypeId;

/// 逻辑系统扩展：产出 `SystemConfig<LogicCtx>`。
pub trait LogicSystemExt: LogicSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: LogicSystem>(self) -> SystemConfig<LogicCtx> {
        SystemConfig::new(Box::new(LogicErased(self)), vec![TypeId::of::<T>()], vec![])
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: LogicSystem>(self) -> SystemConfig<LogicCtx> {
        SystemConfig::new(Box::new(LogicErased(self)), vec![], vec![TypeId::of::<T>()])
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<LogicCtx> {
        SystemConfig::new(Box::new(LogicErased(self)), vec![], vec![])
    }
}
impl<S: LogicSystem> LogicSystemExt for S {}

/// 客户端系统扩展：产出 `SystemConfig<ClientCtx>`。
pub trait ClientSystemExt: ClientSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: ClientSystem>(self) -> SystemConfig<ClientCtx> {
        SystemConfig::new(
            Box::new(ClientErased(self)),
            vec![TypeId::of::<T>()],
            vec![],
        )
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: ClientSystem>(self) -> SystemConfig<ClientCtx> {
        SystemConfig::new(
            Box::new(ClientErased(self)),
            vec![],
            vec![TypeId::of::<T>()],
        )
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<ClientCtx> {
        SystemConfig::new(Box::new(ClientErased(self)), vec![], vec![])
    }
}
impl<S: ClientSystem> ClientSystemExt for S {}

/// 渲染系统扩展：产出 `SystemConfig<RenderCtx>`。
pub trait RenderSystemExt: RenderSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: RenderSystem>(self) -> SystemConfig<RenderCtx> {
        SystemConfig::new(
            Box::new(RenderErased(self)),
            vec![TypeId::of::<T>()],
            vec![],
        )
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: RenderSystem>(self) -> SystemConfig<RenderCtx> {
        SystemConfig::new(
            Box::new(RenderErased(self)),
            vec![],
            vec![TypeId::of::<T>()],
        )
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<RenderCtx> {
        SystemConfig::new(Box::new(RenderErased(self)), vec![], vec![])
    }
}
impl<S: RenderSystem> RenderSystemExt for S {}

// ---------------------------------------------------------------------------
// 初始化回调
// ---------------------------------------------------------------------------

/// 初始化回调：一次性初始化（无 Startup 段）。
pub type InitFn = Box<dyn FnOnce(&mut World) + Send>;

// ===========================================================================
// ServerApp
// ===========================================================================

/// ServerApp 构建器：注册 LogicWorld 的逻辑系统与初始化回调。
///
/// 只接受 [`LogicSystem`]（`SystemConfig<LogicCtx>`）。`build()` 消耗本构建器，
/// 产出运行期的 [`ServerApp`]。
pub struct ServerAppBuilder {
    world: World,
    configs: Vec<SystemConfig<LogicCtx>>,
    inits: Vec<InitFn>,
    /// 网络通道绑定（编译期固定索引，游戏可追加自定义通道）。
    channels: ServerChannels,
    /// 网络端点（可选：headless 权威服务器/房主有，纯旁观无）。
    endpoint: Option<NetServerEndpoint>,
}

impl ServerAppBuilder {
    /// 新建空构建器。
    pub fn new() -> Self {
        ServerAppBuilder {
            world: World::new(),
            configs: Vec::new(),
            inits: Vec::new(),
            channels: ServerChannels::new(),
            endpoint: None,
        }
    }

    /// 注册逻辑系统（LogicWorld）。
    pub fn add_systems<M>(&mut self, systems: impl IntoSystemConfigs<LogicCtx, M>) -> &mut Self {
        self.configs.extend(systems.into_configs());
        self
    }

    /// 单个逻辑系统注册（含语义分隔锚点）。
    pub fn add_system(&mut self, system: SystemConfig<LogicCtx>) -> &mut Self {
        self.configs.push(system);
        self
    }

    /// 注册初始化回调（无 Startup 段）。
    pub fn init(&mut self, init: impl FnOnce(&mut World) + Send + 'static) -> &mut Self {
        self.inits.push(Box::new(init));
        self
    }

    /// 追加游戏自定义网络通道（build 前、与客户端同序调用，§13）。
    pub fn register_channel<
        M: bootstarp_net::bincode_next::Fingerprint<bootstarp_net::channel::WireConfig>,
    >(
        &mut self,
        direction: bootstarp_net::channel::Direction,
        reliability: bootstarp_net::channel::Reliability,
    ) -> bootstarp_net::channel::ChannelId {
        self.channels.register_game::<M>(direction, reliability)
    }

    /// 装配网络端点（Loopback/Renet，由 [`ServerApp::loopback_pair`] / Renet 构造器提供）。
    pub fn with_endpoint(&mut self, endpoint: NetServerEndpoint) -> &mut Self {
        self.endpoint = Some(endpoint);
        self
    }

    /// 构建：执行初始化回调并构建拓扑调度，产出运行期 [`ServerApp`]。
    pub fn build(mut self) -> Result<ServerApp, ScheduleError> {
        for init in self.inits.drain(..) {
            init(&mut self.world);
        }
        let schedule = Schedule::build(self.configs)?;
        Ok(ServerApp {
            world: self.world,
            schedule,
            channels: self.channels,
            endpoint: self.endpoint,
        })
    }
}

impl Default for ServerAppBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// ServerApp：LogicWorld 服务端权威模拟，**单独启动**（独立模拟线程）。
///
/// 世界绑定编译期强制：把客户端/渲染系统注册进 `ServerAppBuilder` 会编译失败。
///
/// ```compile_fail
/// # use bootstarp::prelude::*;
/// struct Rs;
/// impl RenderSystem for Rs { fn run(&mut self, _w: &mut World, _c: &mut RenderCtx) {} }
/// let mut app = ServerApp::builder();
/// app.add_system(Rs.config()); // 错误：SystemConfig<RenderCtx> 不是 SystemConfig<LogicCtx>
/// ```
pub struct ServerApp {
    world: World,
    schedule: Schedule<LogicCtx>,
    channels: ServerChannels,
    endpoint: Option<NetServerEndpoint>,
}

impl ServerApp {
    /// 创建构建器。
    pub fn builder() -> ServerAppBuilder {
        ServerAppBuilder::new()
    }

    /// 运行一个 tick（逻辑系统 + 内置网络收发）。
    ///
    /// tick 内置顺序：拉取入站字节 → 处理握手 → 逻辑系统 →（游戏系统内已 drain/
    /// 发送自定义消息）→ 出站由端点即时发出。
    pub fn tick(&mut self) {
        // 内置网络收发：拉取入站 + 握手验证（§13）。
        if let Some(endpoint) = &mut self.endpoint {
            endpoint.poll();
            let channels = &self.channels;
            crate::net::handle_server_handshakes(endpoint, channels);
        }
        let mut ctx = ();
        self.schedule.run(&mut self.world, &mut ctx);
    }

    /// 访问 LogicWorld。
    pub fn world(&mut self) -> &mut World {
        &mut self.world
    }

    /// 访问通道绑定（游戏系统取 ChannelId 收发自定义消息）。
    pub fn channels(&self) -> &ServerChannels {
        &self.channels
    }

    /// 访问网络端点（游戏系统 drain/发送；无端点时 None）。
    pub fn endpoint(&mut self) -> Option<&mut NetServerEndpoint> {
        self.endpoint.as_mut()
    }

    /// 会话清单（无端点返回空）。
    pub fn sessions(&mut self) -> Vec<u64> {
        self.endpoint
            .as_mut()
            .map(|e| e.sessions())
            .unwrap_or_default()
    }

    /// 模拟主循环（自驱，独立模拟线程内调用）。
    pub fn run_loop(&mut self, clock: &mut TickClock) {
        while !clock.should_stop() {
            self.tick();
            clock.wait_next();
        }
    }

    /// 组装一对房主/单机的 ServerApp + ClientApp（Loopback 回环，铁律二）。
    ///
    /// 两端各持半侧 loopback 端点，通道绑定内置一致；游戏在返回的 builder 上
    /// 追加系统与自定义通道后 `build()`。
    #[cfg(feature = "local")]
    pub fn loopback_pair() -> (ServerAppBuilder, ClientAppBuilder) {
        let (server_endpoint, client_endpoint) = bootstarp_net::loopback::loopback_pair();
        let mut server = ServerApp::builder();
        server.with_endpoint(NetServerEndpoint::new(
            bootstarp_net::endpoint::ServerTransport::Loopback(server_endpoint),
        ));
        let mut client = ClientApp::builder();
        client.with_endpoint(NetClientEndpoint::new(
            bootstarp_net::endpoint::ClientTransport::Loopback(client_endpoint),
        ));
        (server, client)
    }

    /// 组装一对带延迟/丢包注入的 Loopback 对（本地鲁棒性测试，§11）。
    #[cfg(feature = "local")]
    pub fn loopback_pair_with(
        delay: std::time::Duration,
        packet_loss: f64,
    ) -> (ServerAppBuilder, ClientAppBuilder) {
        let (server_endpoint, client_endpoint) =
            bootstarp_net::loopback::loopback_pair_with(delay, packet_loss);
        let mut server = ServerApp::builder();
        server.with_endpoint(NetServerEndpoint::new(
            bootstarp_net::endpoint::ServerTransport::Loopback(server_endpoint),
        ));
        let mut client = ClientApp::builder();
        client.with_endpoint(NetClientEndpoint::new(
            bootstarp_net::endpoint::ClientTransport::Loopback(client_endpoint),
        ));
        (server, client)
    }
}

// ===========================================================================
// ClientApp
// ===========================================================================

/// ClientApp 构建器：注册 ClientWorld 的客户端系统与 RenderWorld 的渲染系统。
///
/// `add_client_system*` 只接受 `SystemConfig<ClientCtx>`，
/// `add_render_system*` 只接受 `SystemConfig<RenderCtx>`。
/// `build()` 消耗本构建器，产出运行期的 [`ClientApp`]。
pub struct ClientAppBuilder {
    client_world: World,
    render_world: World,

    client_configs: Vec<SystemConfig<ClientCtx>>,
    render_configs: Vec<SystemConfig<RenderCtx>>,

    client_inits: Vec<InitFn>,
    render_inits: Vec<InitFn>,

    /// 网络通道绑定（与服务器同序，§13）。
    channels: ClientChannels,
    /// 网络端点（可选：旁观客户端无渲染进程也可无）。
    endpoint: Option<NetClientEndpoint>,
}

impl ClientAppBuilder {
    /// 新建空构建器。
    pub fn new() -> Self {
        ClientAppBuilder {
            client_world: World::new(),
            render_world: World::new(),
            client_configs: Vec::new(),
            render_configs: Vec::new(),
            client_inits: Vec::new(),
            render_inits: Vec::new(),
            channels: ClientChannels::new(),
            endpoint: None,
        }
    }

    /// 注册客户端系统：本地玩家移动控制（权威）、动画、音效、相机、乐观反馈。
    pub fn add_client_systems<M>(
        &mut self,
        systems: impl IntoSystemConfigs<ClientCtx, M>,
    ) -> &mut Self {
        self.client_configs.extend(systems.into_configs());
        self
    }

    /// 注册渲染系统：extract / prepare / queue / 自定义 pass。
    pub fn add_render_systems<M>(
        &mut self,
        systems: impl IntoSystemConfigs<RenderCtx, M>,
    ) -> &mut Self {
        self.render_configs.extend(systems.into_configs());
        self
    }

    /// 单个客户端系统注册（含语义分隔锚点）。
    pub fn add_client_system(&mut self, system: SystemConfig<ClientCtx>) -> &mut Self {
        self.client_configs.push(system);
        self
    }

    /// 单个渲染系统注册。
    pub fn add_render_system(&mut self, system: SystemConfig<RenderCtx>) -> &mut Self {
        self.render_configs.push(system);
        self
    }

    /// 注册 ClientWorld 初始化回调（无 Startup 段）。
    pub fn init_client(&mut self, init: impl FnOnce(&mut World) + Send + 'static) -> &mut Self {
        self.client_inits.push(Box::new(init));
        self
    }

    /// 注册 RenderWorld 初始化回调。
    pub fn init_render(&mut self, init: impl FnOnce(&mut World) + Send + 'static) -> &mut Self {
        self.render_inits.push(Box::new(init));
        self
    }

    /// 追加游戏自定义网络通道（build 前、与服务器同序调用，§13）。
    pub fn register_channel<
        M: bootstarp_net::bincode_next::Fingerprint<bootstarp_net::channel::WireConfig>,
    >(
        &mut self,
        direction: bootstarp_net::channel::Direction,
        reliability: bootstarp_net::channel::Reliability,
    ) -> bootstarp_net::channel::ChannelId {
        self.channels.register_game::<M>(direction, reliability)
    }

    /// 装配网络端点。
    pub fn with_endpoint(&mut self, endpoint: NetClientEndpoint) -> &mut Self {
        self.endpoint = Some(endpoint);
        self
    }

    /// 构建：执行两个世界的初始化回调并构建各自拓扑调度，产出运行期 [`ClientApp`]。
    pub fn build(mut self) -> Result<ClientApp, ScheduleError> {
        for init in self.client_inits.drain(..) {
            init(&mut self.client_world);
        }
        for init in self.render_inits.drain(..) {
            init(&mut self.render_world);
        }
        let client_schedule = Schedule::build(self.client_configs)?;
        let render_schedule = Schedule::build(self.render_configs)?;
        Ok(ClientApp {
            client_world: self.client_world,
            render_world: self.render_world,
            client_schedule,
            render_schedule,
            channels: self.channels,
            endpoint: self.endpoint,
            handshake_done: false,
        })
    }
}

impl Default for ClientAppBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// ClientApp：ClientWorld + RenderWorld 结合。
///
/// - **ClientWorld**：本地玩家权威 + 表现，由 [`ClientSystem`] 驱动，tick 节奏（30Hz 模拟线程）。
/// - **RenderWorld**：渲染快照，由 [`RenderSystem`] 驱动，frame 节奏（**主线程**渲染循环，
///   部分平台强制渲染在主线程）。
///
/// 两个世界各有独立 schedule（每个世界只有一个节奏）；Extract 同步窗口（§4.1）由
/// [`crate::ecs_bridge`] 在主线程驱动（跨 world 纯数据拷贝）。
pub struct ClientApp {
    client_world: World,
    render_world: World,

    client_schedule: Schedule<ClientCtx>,
    render_schedule: Schedule<RenderCtx>,

    channels: ClientChannels,
    endpoint: Option<NetClientEndpoint>,
    /// 握手是否已发起（§13：连上后首 tick 自动发起）。
    handshake_done: bool,
}

impl ClientApp {
    /// 创建构建器。
    pub fn builder() -> ClientAppBuilder {
        ClientAppBuilder::new()
    }

    /// 运行 ClientWorld 一个 tick（内置网络收发 + 客户端系统）。
    ///
    /// tick 内置顺序：拉取入站 → 首 tick 自动发起握手 → 处理握手响应 →
    /// drain epoch 强制修正并写入 ClientWorld（§8.4）→ 客户端系统。
    pub fn tick_client(&mut self) {
        if let Some(endpoint) = &mut self.endpoint {
            endpoint.poll();
            let channels = &self.channels;
            if !self.handshake_done {
                crate::net::begin_client_handshake(endpoint, channels);
                self.handshake_done = true;
            }
            crate::net::handle_client_handshake_response(endpoint, channels);
            crate::net::apply_client_force_movements(endpoint, channels, &mut self.client_world);
        }
        let mut ctx = ();
        self.client_schedule.run(&mut self.client_world, &mut ctx);
    }

    /// 访问通道绑定。
    pub fn channels(&self) -> &ClientChannels {
        &self.channels
    }

    /// 访问网络端点（游戏系统 drain/发送；无端点时 None）。
    pub fn endpoint(&mut self) -> Option<&mut NetClientEndpoint> {
        self.endpoint.as_mut()
    }

    /// 是否已连接（无端点返回 false）。
    pub fn is_connected(&mut self) -> bool {
        self.endpoint
            .as_mut()
            .map(|e| e.is_connected())
            .unwrap_or(false)
    }

    /// 运行 RenderWorld 一帧（渲染系统）。
    ///
    /// `frame` 为主线程在帧内构造的 [`RenderFrame`] 渲染句柄，
    /// 各 RenderSystem 用它自主 acquire_frame / 录制命令 / present。
    pub fn frame_render(&mut self, frame: &mut RenderFrame) {
        self.render_schedule.run(&mut self.render_world, frame);
    }

    /// 访问 ClientWorld。
    pub fn client_world(&mut self) -> &mut World {
        &mut self.client_world
    }

    /// 访问 RenderWorld。
    pub fn render_world(&mut self) -> &mut World {
        &mut self.render_world
    }

    /// 同时可变访问两个世界（Extract 同步窗口用：从 ClientWorld 拷入 RenderWorld）。
    pub fn worlds_mut(&mut self) -> (&mut World, &mut World) {
        (&mut self.client_world, &mut self.render_world)
    }

    /// ClientWorld 模拟主循环（自驱，独立模拟线程内调用）。
    pub fn run_client_loop(&mut self, clock: &mut TickClock) {
        while !clock.should_stop() {
            self.tick_client();
            clock.wait_next();
        }
    }
}
