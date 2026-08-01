//! App：进程角色容器（DESIGN.md §4.0 / §2 三世界）。
//!
//! 两个 app 对应两个进程角色，三个世界各由对应系统特性驱动：
//! - [`ServerApp`]：**LogicWorld**（原 SimWorld，服务端权威模拟），由 [`LogicSystem`] 驱动，**单独启动**。
//! - [`ClientApp`]：ClientWorld + RenderWorld 结合，分别由 [`ClientSystem`] / [`RenderSystem`] 驱动。
//!
//! 房主/单机进程内同时跑一个 [`ServerApp`]（独立模拟线程）与一个 [`ClientApp`]，
//! 二者经 LoopbackEndpoint 通道通信（铁律二：单机不抄近路）。
//!
//! - **初始化（无 Startup 段）**：一次性初始化不走调度段，由专门的初始化回调承担。
//! - **调度（无调度段）**：系统顺序一律由 `Before<T>`/`After<T>` 拓扑排序声明；
//!   语义分隔用零内容系统作锚点。
//! - **每个世界只有一个节奏**：一个 schedule 服务一个世界的一种主循环，不做节奏过滤。
//! - **世界绑定编译期强制**：`ServerAppBuilder::add_system*` 只接受 `SystemConfig<LogicWorld>`，
//!   `ClientAppBuilder::add_client_system*` 只接受 `SystemConfig<ClientWorld>`，
//!   `ClientAppBuilder::add_render_system*` 只接受 `SystemConfig<RenderWorld>`——错配世界即编译错误。
//! - **两阶段类型（构建期/运行期分离）**：add/init 在 `*Builder` 上，`build()` 消耗 Builder
//!   产出 App；此后 schedule 必存在（非 Option），编译期保证"未 build 就 tick"不可能发生。

use hecs::World;

use crate::system::{
    ClientWorld, IntoSystemConfigs, LogicWorld, RenderWorld, Schedule, ScheduleError, SystemConfig,
};
use crate::tick::TickClock;

/// 初始化回调：一次性初始化（无 Startup 段）。
pub type InitFn = Box<dyn FnOnce(&mut World) + Send>;

// ===========================================================================
// ServerApp
// ===========================================================================

/// ServerApp 构建器：注册 LogicWorld 的逻辑系统与初始化回调。
///
/// 只接受 [`LogicSystem`](crate::system::LogicSystem)（`SystemConfig<LogicWorld>`）。
/// `build()` 消耗本构建器，产出运行期的 [`ServerApp`]。
pub struct ServerAppBuilder {
    world: World,
    configs: Vec<SystemConfig<LogicWorld>>,
    inits: Vec<InitFn>,
}

impl ServerAppBuilder {
    /// 新建空构建器。
    pub fn new() -> Self {
        ServerAppBuilder {
            world: World::new(),
            configs: Vec::new(),
            inits: Vec::new(),
        }
    }

    /// 注册逻辑系统（LogicWorld）。
    pub fn add_systems<M>(
        &mut self,
        systems: impl IntoSystemConfigs<LogicWorld, M>,
    ) -> &mut Self {
        self.configs.extend(systems.into_configs());
        self
    }

    /// 单个逻辑系统注册（含语义分隔锚点，零内容系统）。
    pub fn add_system(&mut self, system: SystemConfig<LogicWorld>) -> &mut Self {
        self.configs.push(system);
        self
    }

    /// 注册初始化回调（无 Startup 段）。
    pub fn init(&mut self, init: impl FnOnce(&mut World) + Send + 'static) -> &mut Self {
        self.inits.push(Box::new(init));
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
        })
    }
}

impl Default for ServerAppBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// ServerApp：LogicWorld（服务端权威模拟世界），单独启动。
///
/// dedicated server / 房主内嵌服务器均为本类型。
/// 系统：AI、物理（除玩家自身）、伤害结算、世界规则——tick 节奏（30Hz 模拟主循环）。
/// 由 [`ServerAppBuilder::build`] 产出；schedule 必存在（非 Option）。
///
/// 世界绑定编译期强制：把渲染/客户端系统注册进 ServerAppBuilder 会编译失败。
///
/// ```compile_fail
/// # use bootstarp_ecs::prelude::*;
/// struct Rs;
/// impl RenderSystem for Rs { fn run(&mut self, _w: &mut World) {} }
/// let mut app = ServerApp::builder();
/// app.add_system(Rs.config()); // 错误：SystemConfig<RenderWorld> 不是 SystemConfig<LogicWorld>
/// ```
pub struct ServerApp {
    world: World,
    schedule: Schedule<LogicWorld>,
}

impl ServerApp {
    /// 创建构建器。
    pub fn builder() -> ServerAppBuilder {
        ServerAppBuilder::new()
    }

    /// 运行一个 tick（逻辑系统，tick 节奏）。
    pub fn tick(&mut self) {
        self.schedule.run(&mut self.world);
    }

    /// 访问 LogicWorld。
    pub fn world(&mut self) -> &mut World {
        &mut self.world
    }

    /// 模拟主循环（自驱，独立模拟线程内调用）。
    ///
    /// 按 `clock` 节奏运行 tick 系统直至停止标志置位。
    pub fn run_loop(&mut self, clock: &mut TickClock) {
        while !clock.should_stop() {
            self.tick();
            clock.wait_next();
        }
    }
}

// ===========================================================================
// ClientApp
// ===========================================================================

/// ClientApp 构建器：注册 ClientWorld 的客户端系统与 RenderWorld 的渲染系统。
///
/// `add_client_system*` 只接受 `SystemConfig<ClientWorld>`，
/// `add_render_system*` 只接受 `SystemConfig<RenderWorld>`。
/// `build()` 消耗本构建器，产出运行期的 [`ClientApp`]。
pub struct ClientAppBuilder {
    client_world: World,
    render_world: World,

    client_configs: Vec<SystemConfig<ClientWorld>>,
    render_configs: Vec<SystemConfig<RenderWorld>>,

    client_inits: Vec<InitFn>,
    render_inits: Vec<InitFn>,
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
        }
    }

    /// 注册客户端系统：本地玩家移动控制（权威）、动画、音效、相机、乐观反馈。
    pub fn add_client_systems<M>(
        &mut self,
        systems: impl IntoSystemConfigs<ClientWorld, M>,
    ) -> &mut Self {
        self.client_configs.extend(systems.into_configs());
        self
    }

    /// 注册渲染系统：extract / prepare / queue / 自定义 pass。
    pub fn add_render_systems<M>(
        &mut self,
        systems: impl IntoSystemConfigs<RenderWorld, M>,
    ) -> &mut Self {
        self.render_configs.extend(systems.into_configs());
        self
    }

    /// 单个客户端系统注册（含语义分隔锚点）。
    pub fn add_client_system(&mut self, system: SystemConfig<ClientWorld>) -> &mut Self {
        self.client_configs.push(system);
        self
    }

    /// 单个渲染系统注册。
    pub fn add_render_system(&mut self, system: SystemConfig<RenderWorld>) -> &mut Self {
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
/// - **ClientWorld**：本地玩家权威 + 表现，由 [`ClientSystem`](crate::system::ClientSystem) 驱动，
///   tick 节奏（30Hz 模拟：角色控制器/锚定/插值/影子物理）。
/// - **RenderWorld**：渲染快照，由 [`RenderSystem`](crate::system::RenderSystem) 驱动，
///   frame 节奏（渲染线程驱动六阶段管线，Extract 从 ClientWorld 拷贝）。
///
/// 两个世界各有独立 schedule（每个世界只有一个节奏，均非 Option）；Extract 同步窗口由
/// `bootstarp_render` 驱动（§4.1，跨 world 纯数据拷贝）。由 [`ClientAppBuilder::build`] 产出。
pub struct ClientApp {
    client_world: World,
    render_world: World,

    client_schedule: Schedule<ClientWorld>,
    render_schedule: Schedule<RenderWorld>,
}

impl ClientApp {
    /// 创建构建器。
    pub fn builder() -> ClientAppBuilder {
        ClientAppBuilder::new()
    }

    /// 运行 ClientWorld 一个 tick（客户端系统：角色控制/锚定/插值）。
    pub fn tick_client(&mut self) {
        self.client_schedule.run(&mut self.client_world);
    }

    /// 运行 RenderWorld 一帧（渲染系统；六阶段管线由 bootstarp_render 驱动）。
    pub fn frame_render(&mut self) {
        self.render_schedule.run(&mut self.render_world);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{ClientSystem, ClientSystemExt, LogicSystem, LogicSystemExt};

    struct LogicInc;
    impl LogicSystem for LogicInc {
        fn run(&mut self, world: &mut World) {
            // query_mut::<&mut u32> 迭代项为 &mut u32。
            for v in world.query_mut::<&mut u32>() {
                *v += 1;
            }
        }
    }

    struct ClientInc;
    impl ClientSystem for ClientInc {
        fn run(&mut self, world: &mut World) {
            for v in world.query_mut::<&mut u32>() {
                *v += 1;
            }
        }
    }

    #[test]
    fn server_app_tick() {
        let mut b = ServerApp::builder();
        b.init(|w| {
            w.spawn((0u32,));
        });
        b.add_system(LogicInc.config());
        let mut app = b.build().unwrap();

        app.tick();
        app.tick();

        let v = *app.world().query::<&u32>().iter().next().unwrap();
        assert_eq!(v, 2);
    }

    #[test]
    fn client_app_two_worlds() {
        let mut b = ClientApp::builder();
        b.init_client(|w| {
            w.spawn((10u32,));
        });
        b.init_render(|w| {
            w.spawn((100u32,));
        });
        b.add_client_system(ClientInc.config());
        let mut app = b.build().unwrap();

        app.tick_client();

        let cv = *app.client_world().query::<&u32>().iter().next().unwrap();
        let rv = *app.render_world().query::<&u32>().iter().next().unwrap();
        assert_eq!(cv, 11);
        assert_eq!(rv, 100); // render world 不受 client tick 影响
    }

    #[test]
    fn client_app_worlds_mut_extract() {
        let mut b = ClientApp::builder();
        b.init_client(|w| {
            w.spawn((5u32,));
        });
        let mut app = b.build().unwrap();

        // 模拟 Extract：从 ClientWorld 读，写入 RenderWorld。
        let (client, render) = app.worlds_mut();
        let v = *client.query::<&u32>().iter().next().unwrap();
        render.spawn((v,));

        let rv = *app.render_world().query::<&u32>().iter().next().unwrap();
        assert_eq!(rv, 5);
    }

    #[test]
    fn empty_schedule_runs_zero_systems() {
        // 未注册任何系统：build 后 tick/frame 安全（空 Schedule 执行零系统）。
        let mut app = ServerApp::builder().build().unwrap();
        app.tick();

        let mut capp = ClientApp::builder().build().unwrap();
        capp.tick_client();
        capp.frame_render();
    }
}
