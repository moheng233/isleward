//! 拓扑调度基础设施：泛型于**调度上下文 `C`**。
//!
//! 本 crate 是**无世界绑定**的底层框架：不定义具体世界，也不定义系统 trait——
//! 二者由下游聚合 crate（`bootstarp`）定义。这里只提供：
//!
//! - [`ErasedSystem<C>`]：统一擦除的系统对象（拓扑调度只关心 TypeId 与 run）。
//! - [`SystemConfig<C>`]：系统实例 + 拓扑约束，携带调度上下文类型 `C`。
//! - [`Schedule<C>`]：拓扑排序后的执行序列，每调度刻把 `&mut C` 传给各系统。
//! - [`Before<T>`]/[`After<T>`]：排序约束（用类型不用字符串）。
//! - [`IntoSystemConfigs<C, M>`]：单个/元组 → 配置列表。
//!
//! ## 设计要点
//!
//! - **泛型轴 = 调度上下文 `C`**：同一世界绑定一种 `C`，用 `C` 即可唯一标识世界。
//!   系统的 `run(&mut World, &mut C)` 中，`C` 直接就是该世界的调度上下文。
//! - **调度上下文（组件之外的 Context）**：`C` 在每个调度刻由驱动线程构造、刻末析构，
//!   以 `&mut C` 传给系统，承载**不属于组件**的外部句柄/帧数据（如渲染帧句柄）。
//!   与 `Resource<T>`（`'static`、存于 World、跨帧存活）不同，`C` 不入 World。
//! - **每个世界只有一个节奏**：一个 [`Schedule<C>`] 服务一个世界的一种主循环。
//! - **无调度段**：系统顺序一律由 `Before<T>`/`After<T>` 拓扑排序声明；
//!   语义分隔用零内容系统作锚点。
//! - **世界绑定编译期强制**：下游用 `SystemConfig<LogicCtx>` vs `SystemConfig<RenderFrame>`
//!   区分世界，错配即编译错误（`C` 不同即类型不同）。

use std::any::TypeId;
use std::collections::HashMap;
use std::marker::PhantomData;

use hecs::World;

// ---------------------------------------------------------------------------
// 排序约束
// ---------------------------------------------------------------------------

/// 排序约束：先于某系统类型执行。
pub struct Before<T: 'static>(PhantomData<T>);

/// 排序约束：后于某系统类型执行。
pub struct After<T: 'static>(PhantomData<T>);

// ---------------------------------------------------------------------------
// 统一擦除的系统对象
// ---------------------------------------------------------------------------

/// 统一擦除的系统对象：拓扑调度只关心身份与执行。
///
/// `C` 为调度上下文类型，每调度刻以 `&mut C` 传入。
/// 由下游把各自的系统 trait 包装进实现本 trait 的结构。
pub trait ErasedSystem<C>: Send {
    /// 系统的具体类型 ID（调度身份）。
    fn type_id(&self) -> TypeId;
    /// 系统名（调试/错误信息）。
    fn name(&self) -> &'static str;
    /// 执行系统。
    fn run(&mut self, world: &mut World, ctx: &mut C);
}

// ---------------------------------------------------------------------------
// 系统配置（携带调度上下文类型）
// ---------------------------------------------------------------------------

/// 系统配置：包装系统实例，附带拓扑约束与调度上下文类型 `C`。
///
/// `C` 由下游系统扩展 trait 的 `before`/`after`/`config` 构建；
/// 不同世界用不同 `C`，世界绑定编译期强制。
pub struct SystemConfig<C> {
    system: Box<dyn ErasedSystem<C>>,
    /// 本系统必须先于这些 TypeId 的系统执行。
    before: Vec<TypeId>,
    /// 本系统必须后于这些 TypeId 的系统执行。
    after: Vec<TypeId>,
}

impl<C> SystemConfig<C> {
    /// 构造配置（由下游系统扩展 trait 调用）。
    pub fn new(system: Box<dyn ErasedSystem<C>>, before: Vec<TypeId>, after: Vec<TypeId>) -> Self {
        SystemConfig {
            system,
            before,
            after,
        }
    }

    /// 追加"先于"约束（`T` 为同一世界的系统类型）。
    pub fn and_before<T: 'static>(mut self) -> Self {
        self.before.push(TypeId::of::<T>());
        self
    }
    /// 追加"后于"约束。
    pub fn and_after<T: 'static>(mut self) -> Self {
        self.after.push(TypeId::of::<T>());
        self
    }
}

// ---------------------------------------------------------------------------
// IntoSystemConfigs（携带调度上下文类型）
// ---------------------------------------------------------------------------

/// 将可注册项转换为系统配置列表（`C` 由元素携带，须一致）。
///
/// 接受单个 [`SystemConfig<C>`]（`M = ()`）或元组 `(A, B, ...)`。
pub trait IntoSystemConfigs<C, M> {
    /// 转换。
    fn into_configs(self) -> Vec<SystemConfig<C>>;
}

impl<C> IntoSystemConfigs<C, ()> for SystemConfig<C> {
    fn into_configs(self) -> Vec<SystemConfig<C>> {
        vec![self]
    }
}

macro_rules! impl_into_configs_tuple {
    ($($name:ident),+) => {
        #[allow(non_snake_case)]
        impl<Ctx, $($name),+> IntoSystemConfigs<Ctx, ($($name,)+)> for ($($name,)+)
        where
            $($name: IntoSystemConfigs<Ctx, ()>,)+
        {
            fn into_configs(self) -> Vec<SystemConfig<Ctx>> {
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
// Schedule（泛型于调度上下文）
// ---------------------------------------------------------------------------

/// 已排序系统集合：按拓扑序存储系统（`C` 为调度上下文类型，单一节奏）。
///
/// 每个世界只有一个节奏：一个 [`Schedule<C>`] 服务一个世界的一种主循环。
/// 每调度刻调用 [`Schedule::run`]，把 `&mut C` 传给各系统。
pub struct Schedule<C> {
    /// 拓扑序执行序列。
    order: Vec<Box<dyn ErasedSystem<C>>>,
    _ctx: PhantomData<fn() -> C>,
}

impl<C> Schedule<C> {
    /// 从系统配置列表构建拓扑排序后的调度。
    pub fn build(configs: Vec<SystemConfig<C>>) -> Result<Self, ScheduleError> {
        let n = configs.len();
        if n == 0 {
            return Ok(Schedule {
                order: Vec::new(),
                _ctx: PhantomData,
            });
        }

        let mut ids: Vec<TypeId> = Vec::with_capacity(n);
        let mut names: Vec<String> = Vec::with_capacity(n);
        for cfg in &configs {
            ids.push(cfg.system.type_id());
            names.push(cfg.system.name().to_string());
        }

        let mut index_of: HashMap<TypeId, usize> = HashMap::with_capacity(n);
        for (i, id) in ids.iter().enumerate() {
            if index_of.insert(*id, i).is_some() {
                return Err(ScheduleError::Cycle(vec![names[i].clone()]));
            }
        }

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

        let mut order: Vec<Box<dyn ErasedSystem<C>>> = Vec::with_capacity(n);
        let mut configs_opt: Vec<Option<SystemConfig<C>>> = configs.into_iter().map(Some).collect();
        for idx in sorted {
            let cfg = configs_opt[idx].take().expect("config taken twice");
            order.push(cfg.system);
        }

        Ok(Schedule {
            order,
            _ctx: PhantomData,
        })
    }

    /// 按拓扑序执行全部系统，把 `ctx` 传给每个系统。
    pub fn run(&mut self, world: &mut World, ctx: &mut C) {
        for sys in self.order.iter_mut() {
            sys.run(world, ctx);
        }
    }

    /// 已排序系统数。
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// 是否为空调度。
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// 测试用调度上下文：帧计数器，验证每刻可变传递并累积。
    struct TestCtx(u32);

    struct Counter {
        id: TypeId,
        name: &'static str,
        log: Arc<Mutex<Vec<String>>>,
    }
    impl ErasedSystem<TestCtx> for Counter {
        fn type_id(&self) -> TypeId {
            self.id
        }
        fn name(&self) -> &'static str {
            self.name
        }
        fn run(&mut self, _world: &mut World, ctx: &mut TestCtx) {
            ctx.0 += 1;
            self.log
                .lock()
                .unwrap()
                .push(format!("{}@{}", self.name, ctx.0));
        }
    }

    fn counter<T: 'static>(
        name: &'static str,
        log: Arc<Mutex<Vec<String>>>,
    ) -> SystemConfig<TestCtx> {
        SystemConfig::new(
            Box::new(Counter {
                id: TypeId::of::<T>(),
                name,
                log,
            }),
            vec![],
            vec![],
        )
    }

    struct S1;
    struct S2;

    #[test]
    fn ctx_passed_each_tick() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let cfg = counter::<S1>("only", log.clone());
        let mut sched = Schedule::<TestCtx>::build(vec![cfg]).unwrap();
        let mut world = World::new();
        let mut ctx = TestCtx(0);
        sched.run(&mut world, &mut ctx);
        sched.run(&mut world, &mut ctx);
        assert_eq!(ctx.0, 2);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["only@1".to_string(), "only@2".to_string()]
        );
    }

    #[test]
    fn empty_schedule_is_safe() {
        let mut sched = Schedule::<TestCtx>::build(vec![]).unwrap();
        assert!(sched.is_empty());
        let mut world = World::new();
        let mut ctx = TestCtx(0);
        sched.run(&mut world, &mut ctx);
        assert_eq!(ctx.0, 0);
    }

    #[test]
    fn cycle_detected() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut cx = counter::<S1>("x", log.clone());
        cx = cx.and_after::<S2>();
        let mut cy = counter::<S2>("y", log.clone());
        cy = cy.and_after::<S1>();
        let _ = (&mut cx, &mut cy);
        match Schedule::<TestCtx>::build(vec![cx, cy]) {
            Err(ScheduleError::Cycle(_)) => {}
            other => panic!("expected cycle, got {:?}", other.map(|_| ())),
        }
    }
}
