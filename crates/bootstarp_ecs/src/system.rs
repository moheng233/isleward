//! 系统特性与 Before/After 拓扑调度。
//!
//! 三个系统特性对应三个世界（DESIGN.md §2 三世界 / §4.0）：
//! - [`LogicSystem`]：运行于 **LogicWorld**（原 SimWorld，服务端权威模拟）。
//! - [`ClientSystem`]：运行于 **ClientWorld**（本地玩家权威 + 表现）。
//! - [`RenderSystem`]：运行于 **RenderWorld**（渲染快照）。
//!
//! 设计要点：
//! - 系统 = 具名结构体，显式实现对应世界的系统特性；闭包不自动实现。
//! - 特性本身不泛型；端能力泛型放系统类型上（`struct Sys<A: Authority>`）。
//! - 系统身份 = `TypeId`；排序约束用类型不用字符串。
//! - 无调度段；语义分隔用零内容系统作锚点。
//! - **每个世界只有一个节奏**：一个 [`Schedule`] 服务一个世界的一种主循环，不做节奏过滤。
//! - **世界绑定编译期强制**：[`SystemConfig<W>`] 携带世界标记 `W`（[`WorldKind`]），
//!   `ServerApp` 只接受 `SystemConfig<LogicWorld>`，`ClientApp` 只接受
//!   `SystemConfig<ClientWorld>`/`SystemConfig<RenderWorld>`——错配世界即编译错误。

use std::any::TypeId;
use std::collections::HashMap;
use std::marker::PhantomData;

use hecs::World;

// ---------------------------------------------------------------------------
// 三个世界系统特性
// ---------------------------------------------------------------------------

/// 逻辑系统：运行于 LogicWorld（服务端权威模拟）。
///
/// AI、物理（除玩家自身）、伤害结算、世界规则——tick 节奏（30Hz 模拟主循环）。
pub trait LogicSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = LogicWorld）。
    fn run(&mut self, world: &mut World);
}

/// 客户端系统：运行于 ClientWorld（本地玩家权威 + 表现）。
///
/// 本地玩家移动控制（权威）、动画、音效、相机、乐观反馈——tick 节奏（30Hz 模拟）。
pub trait ClientSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = ClientWorld）。
    fn run(&mut self, world: &mut World);
}

/// 渲染系统：运行于 RenderWorld（渲染快照）。
///
/// extract / prepare / queue / 自定义 pass——frame 节奏（渲染线程驱动六阶段管线）。
pub trait RenderSystem: std::any::Any + Send + 'static {
    /// 系统名（默认取类型名）。
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    /// 执行系统（world = RenderWorld）。
    fn run(&mut self, world: &mut World);
}

// ---------------------------------------------------------------------------
// 世界标记（类型级）
// ---------------------------------------------------------------------------

/// 世界标记：把系统特性绑定到世界，并让 [`SystemConfig<W>`] 携带世界身份。
///
/// 关联函数 `run_boxed` 由 crate 内部用于统一擦除执行（拓扑调度只关心 TypeId 与 run）。
pub trait WorldKind: 'static {
    /// 世界名（调试）。
    const NAME: &'static str;
}

/// 世界标记：LogicWorld（原 SimWorld）。
pub struct LogicWorld;
impl WorldKind for LogicWorld {
    const NAME: &'static str = "LogicWorld";
}

/// 世界标记：ClientWorld。
pub struct ClientWorld;
impl WorldKind for ClientWorld {
    const NAME: &'static str = "ClientWorld";
}

/// 世界标记：RenderWorld。
pub struct RenderWorld;
impl WorldKind for RenderWorld {
    const NAME: &'static str = "RenderWorld";
}

// ---------------------------------------------------------------------------
// 排序约束
// ---------------------------------------------------------------------------

/// 排序约束：先于某系统类型执行。
pub struct Before<T: 'static>(PhantomData<T>);

/// 排序约束：后于某系统类型执行。
pub struct After<T: 'static>(PhantomData<T>);

// ---------------------------------------------------------------------------
// 系统配置（携带世界标记）
// ---------------------------------------------------------------------------

/// 系统配置：包装系统实例，附带拓扑约束与世界标记 `W`。
///
/// `W` 为 [`WorldKind`] 标记类型（[`LogicWorld`]/[`ClientWorld`]/[`RenderWorld`]），
/// 由对应 `*SystemExt` 的 `before`/`after`/`config` 构建；世界绑定编译期强制。
pub struct SystemConfig<W: WorldKind> {
    pub(crate) system: Box<dyn ErasedSystem>,
    /// 本系统必须先于这些 TypeId 的系统执行。
    pub(crate) before: Vec<TypeId>,
    /// 本系统必须后于这些 TypeId 的系统执行。
    pub(crate) after: Vec<TypeId>,
    pub(crate) _world: PhantomData<fn() -> W>,
}

impl<W: WorldKind> SystemConfig<W> {
    /// 追加“先于”约束（`T` 为同一世界的系统类型）。
    pub fn and_before<T: 'static>(mut self) -> Self {
        self.before.push(TypeId::of::<T>());
        self
    }
    /// 追加“后于”约束。
    pub fn and_after<T: 'static>(mut self) -> Self {
        self.after.push(TypeId::of::<T>());
        self
    }
}

/// 统一擦除的系统对象：拓扑调度只关心身份与执行。
pub(crate) trait ErasedSystem: Send {
    fn type_id(&self) -> TypeId;
    fn name(&self) -> &'static str;
    fn run(&mut self, world: &mut World);
}

struct LogicErased<S: LogicSystem>(S);
impl<S: LogicSystem> ErasedSystem for LogicErased<S> {
    fn type_id(&self) -> TypeId {
        TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        LogicSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World) {
        LogicSystem::run(&mut self.0, world);
    }
}

struct ClientErased<S: ClientSystem>(S);
impl<S: ClientSystem> ErasedSystem for ClientErased<S> {
    fn type_id(&self) -> TypeId {
        TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        ClientSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World) {
        ClientSystem::run(&mut self.0, world);
    }
}

struct RenderErased<S: RenderSystem>(S);
impl<S: RenderSystem> ErasedSystem for RenderErased<S> {
    fn type_id(&self) -> TypeId {
        TypeId::of::<S>()
    }
    fn name(&self) -> &'static str {
        RenderSystem::name(&self.0)
    }
    fn run(&mut self, world: &mut World) {
        RenderSystem::run(&mut self.0, world);
    }
}

// ---------------------------------------------------------------------------
// 各世界系统扩展（产出对应世界的 SystemConfig<W>）
// ---------------------------------------------------------------------------

/// 逻辑系统扩展：产出 `SystemConfig<LogicWorld>`。
pub trait LogicSystemExt: LogicSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: LogicSystem>(self) -> SystemConfig<LogicWorld> {
        SystemConfig {
            system: Box::new(LogicErased(self)),
            before: vec![TypeId::of::<T>()],
            after: Vec::new(),
            _world: PhantomData,
        }
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: LogicSystem>(self) -> SystemConfig<LogicWorld> {
        SystemConfig {
            system: Box::new(LogicErased(self)),
            before: Vec::new(),
            after: vec![TypeId::of::<T>()],
            _world: PhantomData,
        }
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<LogicWorld> {
        SystemConfig {
            system: Box::new(LogicErased(self)),
            before: Vec::new(),
            after: Vec::new(),
            _world: PhantomData,
        }
    }
}
impl<S: LogicSystem> LogicSystemExt for S {}

/// 客户端系统扩展：产出 `SystemConfig<ClientWorld>`。
pub trait ClientSystemExt: ClientSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: ClientSystem>(self) -> SystemConfig<ClientWorld> {
        SystemConfig {
            system: Box::new(ClientErased(self)),
            before: vec![TypeId::of::<T>()],
            after: Vec::new(),
            _world: PhantomData,
        }
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: ClientSystem>(self) -> SystemConfig<ClientWorld> {
        SystemConfig {
            system: Box::new(ClientErased(self)),
            before: Vec::new(),
            after: vec![TypeId::of::<T>()],
            _world: PhantomData,
        }
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<ClientWorld> {
        SystemConfig {
            system: Box::new(ClientErased(self)),
            before: Vec::new(),
            after: Vec::new(),
            _world: PhantomData,
        }
    }
}
impl<S: ClientSystem> ClientSystemExt for S {}

/// 渲染系统扩展：产出 `SystemConfig<RenderWorld>`。
pub trait RenderSystemExt: RenderSystem + Sized {
    /// 声明本系统先于 `T` 执行。
    fn before<T: RenderSystem>(self) -> SystemConfig<RenderWorld> {
        SystemConfig {
            system: Box::new(RenderErased(self)),
            before: vec![TypeId::of::<T>()],
            after: Vec::new(),
            _world: PhantomData,
        }
    }
    /// 声明本系统后于 `T` 执行。
    fn after<T: RenderSystem>(self) -> SystemConfig<RenderWorld> {
        SystemConfig {
            system: Box::new(RenderErased(self)),
            before: Vec::new(),
            after: vec![TypeId::of::<T>()],
            _world: PhantomData,
        }
    }
    /// 默认配置（无拓扑约束）。
    fn config(self) -> SystemConfig<RenderWorld> {
        SystemConfig {
            system: Box::new(RenderErased(self)),
            before: Vec::new(),
            after: Vec::new(),
            _world: PhantomData,
        }
    }
}
impl<S: RenderSystem> RenderSystemExt for S {}

// ---------------------------------------------------------------------------
// IntoSystemConfigs（携带世界标记）
// ---------------------------------------------------------------------------

/// 将可注册项转换为系统配置列表（世界 `W` 由元素携带，须一致）。
///
/// 接受单个 [`SystemConfig<W>`]（`M = ()`）或元组 `(A, B, ...)`。
pub trait IntoSystemConfigs<W: WorldKind, M> {
    /// 转换。
    fn into_configs(self) -> Vec<SystemConfig<W>>;
}

impl<W: WorldKind> IntoSystemConfigs<W, ()> for SystemConfig<W> {
    fn into_configs(self) -> Vec<SystemConfig<W>> {
        vec![self]
    }
}

macro_rules! impl_into_configs_tuple {
    ($($name:ident),+) => {
        #[allow(non_snake_case)]
        impl<W: WorldKind, $($name),+> IntoSystemConfigs<W, ($($name,)+)> for ($($name,)+)
        where
            $($name: IntoSystemConfigs<W, ()>,)+
        {
            fn into_configs(self) -> Vec<SystemConfig<W>> {
                let ($($name,)+) = self;
                let mut out = Vec::new();
                $(out.extend($name.into_configs());)+
                out
            }
        }
    };
}

impl_into_configs_tuple!(A, B);
impl_into_configs_tuple!(A, B, C);
impl_into_configs_tuple!(A, B, C, D);
impl_into_configs_tuple!(A, B, C, D, E);
impl_into_configs_tuple!(A, B, C, D, E, F);
impl_into_configs_tuple!(A, B, C, D, E, F, G);
impl_into_configs_tuple!(A, B, C, D, E, F, G, H);

// ---------------------------------------------------------------------------
// 拓扑排序错误
// ---------------------------------------------------------------------------

/// 拓扑排序错误。
#[derive(Debug, Clone)]
pub enum ScheduleError {
    /// 存在循环依赖（或同一类型重复注册）。
    Cycle(Vec<String>),
    /// 约束引用了未注册的系统类型。
    MissingDependency { system: String, missing: String },
}

impl std::fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScheduleError::Cycle(names) => {
                write!(f, "system schedule cycle detected: {:?}", names)
            }
            ScheduleError::MissingDependency { system, missing } => write!(
                f,
                "system '{}' depends on unregistered system type '{}'",
                system, missing
            ),
        }
    }
}

impl std::error::Error for ScheduleError {}

// ---------------------------------------------------------------------------
// Schedule（泛型于世界）
// ---------------------------------------------------------------------------

/// 已排序系统集合：按拓扑序存储系统（世界 `W` 单一节奏）。
///
/// 每个世界只有一个节奏：一个 [`Schedule<W>`] 服务一个世界的一种主循环。
pub(crate) struct Schedule<W: WorldKind> {
    /// 拓扑序执行序列。
    order: Vec<Box<dyn ErasedSystem>>,
    pub(crate) _world: PhantomData<fn() -> W>,
}

impl<W: WorldKind> Schedule<W> {
    /// 从系统配置列表构建拓扑排序后的调度。
    pub(crate) fn build(configs: Vec<SystemConfig<W>>) -> Result<Self, ScheduleError> {
        let n = configs.len();
        if n == 0 {
            return Ok(Schedule { order: Vec::new(), _world: PhantomData });
        }

        // 每个系统的 TypeId 与名称（TypeId 取自被包裹的具体系统类型）。
        let mut ids: Vec<TypeId> = Vec::with_capacity(n);
        let mut names: Vec<String> = Vec::with_capacity(n);
        for cfg in &configs {
            ids.push(cfg.system.type_id());
            names.push(cfg.system.name().to_string());
        }

        // TypeId → 索引；同一类型只注册一次。
        let mut index_of: HashMap<TypeId, usize> = HashMap::with_capacity(n);
        for (i, id) in ids.iter().enumerate() {
            if index_of.insert(*id, i).is_some() {
                return Err(ScheduleError::Cycle(vec![names[i].clone()]));
            }
        }

        // 建图：边 u → v 表示 u 先于 v。
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg: Vec<usize> = vec![0; n];

        for (i, cfg) in configs.iter().enumerate() {
            for t in &cfg.before {
                match index_of.get(t) {
                    Some(&j) => {
                        adj[i].push(j);
                        indeg[j] += 1;
                    }
                    None => {
                        return Err(ScheduleError::MissingDependency {
                            system: names[i].clone(),
                            missing: format!("{:?}", t),
                        });
                    }
                }
            }
            for t in &cfg.after {
                match index_of.get(t) {
                    Some(&j) => {
                        adj[j].push(i);
                        indeg[i] += 1;
                    }
                    None => {
                        return Err(ScheduleError::MissingDependency {
                            system: names[i].clone(),
                            missing: format!("{:?}", t),
                        });
                    }
                }
            }
        }

        // Kahn 拓扑排序；同度时按注册序稳定输出。
        let mut queue: std::collections::VecDeque<usize> =
            (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut sorted: Vec<usize> = Vec::with_capacity(n);

        while let Some(u) = queue.pop_front() {
            sorted.push(u);
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if sorted.len() != n {
            let in_cycle: Vec<String> = (0..n)
                .filter(|&i| !sorted.contains(&i))
                .map(|i| names[i].clone())
                .collect();
            return Err(ScheduleError::Cycle(in_cycle));
        }

        let mut order: Vec<Box<dyn ErasedSystem>> = Vec::with_capacity(n);
        let mut configs_opt: Vec<Option<SystemConfig<W>>> =
            configs.into_iter().map(Some).collect();
        for idx in sorted {
            let cfg = configs_opt[idx].take().expect("config taken twice");
            order.push(cfg.system);
        }

        Ok(Schedule { order, _world: PhantomData })
    }

    /// 按拓扑序执行全部系统。
    pub(crate) fn run(&mut self, world: &mut World) {
        for sys in self.order.iter_mut() {
            sys.run(world);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct A;
    impl LogicSystem for A {
        fn run(&mut self, _world: &mut World) {}
    }
    struct B;
    impl LogicSystem for B {
        fn run(&mut self, _world: &mut World) {}
    }
    struct C;
    impl LogicSystem for C {
        fn run(&mut self, _world: &mut World) {}
    }

    #[test]
    fn topo_order_respects_before_after() {
        // C 先于 A，A 先于 B → C, A, B
        let configs = vec![B.config(), A.before::<B>(), C.before::<A>()];
        let sched: Schedule<LogicWorld> = Schedule::build(configs).unwrap();
        let names: Vec<&str> = sched.order.iter().map(|s| s.name()).collect();
        let pos = |n: &str| names.iter().position(|x| x.contains(n)).unwrap();
        assert!(pos("C") < pos("A"));
        assert!(pos("A") < pos("B"));
    }

    #[test]
    fn cycle_detected() {
        struct X;
        impl ClientSystem for X {
            fn run(&mut self, _world: &mut World) {}
        }
        struct Y;
        impl ClientSystem for Y {
            fn run(&mut self, _world: &mut World) {}
        }
        // X 后于 Y，Y 后于 X → 环
        let configs = vec![X.after::<Y>(), Y.after::<X>()];
        match Schedule::<ClientWorld>::build(configs) {
            Err(ScheduleError::Cycle(_)) => {}
            other => panic!("expected cycle error, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn run_executes_all_in_order() {
        use std::sync::{Arc, Mutex};
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));

        struct First(Arc<Mutex<Vec<&'static str>>>);
        impl RenderSystem for First {
            fn run(&mut self, _world: &mut World) {
                self.0.lock().unwrap().push("first");
            }
        }
        struct Second(Arc<Mutex<Vec<&'static str>>>);
        impl RenderSystem for Second {
            fn run(&mut self, _world: &mut World) {
                self.0.lock().unwrap().push("second");
            }
        }

        let configs = vec![
            Second(log.clone()).config(),
            First(log.clone()).before::<Second>(),
        ];
        let mut sched: Schedule<RenderWorld> = Schedule::build(configs).unwrap();
        let mut world = World::new();

        sched.run(&mut world);

        assert_eq!(*log.lock().unwrap(), vec!["first", "second"]);
    }
}
