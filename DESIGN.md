# DESIGN.md — bootstarp ECS + renet 权威网络架构

> 状态：已与用户对齐全部关键决策（2026-08-01）；同日完成首轮评审修订（区块粒度/体素编辑服务器发起/60Hz 物理/逻辑-物理线程分离/无 NAT 等）；同日**二次转向**：**撤销玩家输入预测模型**，改为**客户端权威移动 + 服务器校验 + 锚定系统**（§4 决策）；**撤销物理线程分离**，物理与逻辑锁步于模拟线程 + rayon 并行（§17）；同日**三次转向**：**融入三世界 ECS 架构**——SimWorld / ClientWorld / RenderWorld 三世界分层（§2）、**通道模型**（§5.0：声明注册通道 + 泛型消息类型 + 三等级 × S2C/C2S）、epoch 权威交接协议（§8.4）、`Replicate` 权威声明与 NetId 映射（§5.5）、Bevy 式 Extract/Prepare/Queue 六阶段渲染管线（§4.1）——本文档为当前最终设计。
> 范围：本文档只负责架构设计，不包含实现代码。

## 1. 设计目标与原则

**铁律一：世界之间只许消息，不许共享内存。** 所有跨世界通信 = channel 消息 + Extract 拷贝，不存在任何 `Arc<Mutex>` 包裹的游戏状态；线程安全由 `Send`/`Sync` 编译期保证。

**铁律二：单机不抄近路。** 单机玩家 = 延迟为 0 的 **loopback 传输**（进程内 mpsc 回环），永远走完整的客户端-服务器代码路径；不为单机开任何"直连后门"——两条代码路径意味着所有 bug 翻倍。

**铁律三：权威归属显式声明。** 每个复制组件的权威方（客户端/服务端）写在类型声明里（`#[replicate(authority = ...)]`，§5.5），复制方向由宏自动生成，游戏代码不可绕过。

- **我的世界式双层**：单人游戏中玩家进程内同时运行一个**服务器**和一个**客户端**（SimWorld / ClientWorld 两个世界），两者经通道（Channel）通信；多人游戏中远端玩家也运行一个客户端，连接到权威服务器。
- **单人与多人同一份协议、组件与代码**，唯一区别是传输实现：单人用 LoopbackEndpoint（进程内 mpsc 回环），多人用 RenetEndpoint（renet + renet_netcode）——统一经**通道模型**（§5.0：声明注册通道 + 泛型消息类型 + 三等级 × S2C/C2S），协议与游戏逻辑零改动。
- **客户端权威移动 + 服务器校验 + 锚定（二次转向，撤销乐观预测）**：角色用 **rapier `KinematicCharacterController` 运动学控制器**（非动力学刚体），客户端权威移动、服务器只做合理性校验（速度上限/穿墙/异常回弹）；角色与载具的搭乘关系用**锚定系统**（`{bodyId, localPos, localRot}` + 坐标空间变换），不靠物理摩擦。体素编辑由权威服务器发起（见 §6.4），客户端只上送请求、以服务器下发的差分/全量结果为准。
- **权威服务器形态可换**：既可内嵌于服主进程（线程），也可 headless 独立进程运行。
- **全栈自研网络**：基于 **renet（renet_netcode，netcode.io 协议）** 自研协议与同步机制——不引入实体复制框架（其逐字段实体复制语义不适配 Chunk 大块数据与物理高频位姿，且增加复杂度）。
- **多线程**：逻辑-物理**锁步于同一模拟线程**（物理 step 与逻辑结算同 tick），系统级并行用 **rayon**（§17）；网络 I/O、体素烘焙/网格化、渲染分别独立线程。

## 2. 架构总览

游戏进程内按职责拆成**三个世界**（SimWorld / ClientWorld / RenderWorld），世界之间只许消息 + Extract 拷贝，不许共享内存（铁律一）：

```mermaid
graph TD
    subgraph 玩家进程（房主/单机）
        SW["SimWorld（内嵌服务器）<br/>权威模拟：逻辑+物理锁步 30tps<br/>AI/物理/伤害结算/世界规则<br/>bootstarp_net"]
        CW["ClientWorld<br/>本地玩家权威 + 表现<br/>逻辑+物理锁步 30tps 模拟 + 每帧表现<br/>角色控制器/锚定/插值/影子物理<br/>bootstarp_ecs + bootstarp_net"]
        RW["RenderWorld<br/>渲染快照（Extract→Prepare→Queue<br/>→PhaseSort→Render 六阶段）<br/>bootstarp_render"]
        SW <-->|"通道（Channel）<br/>S2C/C2S + 三等级<br/>Loopback 延迟=0"| CW
        CW -->|"Extract 每帧同步窗口<br/>（唯一同步点，纯数据拷贝）"| RW
    end
    RC["远端玩家进程<br/>ClientWorld + RenderWorld<br/>同一协议栈"] -->|"多人: renet（UDP）"| DS
    SW -.->|"服主即权威"| DS["权威服务器<br/>内嵌 或 headless 独立进程<br/>SimWorld + renet<br/>无渲染依赖"]
```

**数据流严格单向**：`SimWorld → (通道 S2C) → ClientWorld → (Extract) → RenderWorld`。反向只有两条窄通道：本地玩家的**移动状态上行**（C2S）、**交互请求上行**（C2S）。

| 世界 | 角色 | 数据特征 | 线程/节奏 |
|---|---|---|---|
| **SimWorld** | 服务端权威模拟 | 完整世界状态（AI、物理、规则） | 固定 tick 30Hz 模拟线程 |
| **ClientWorld** | 本地玩家权威 + 表现 | 服务端状态的延迟副本 + 本地玩家权威状态 + 纯客户端状态（音效/动画/UI） | 固定 tick 30Hz 模拟 + 每帧表现 |
| **RenderWorld** | 渲染快照 | ClientWorld 的最小投影 | 显示刷新率（144Hz+），每帧 Extract 同步 |

> 单机/房主：SimWorld 与 ClientWorld 同进程，经 LoopbackEndpoint（§5.0）通信，**延迟为 0 但代码路径与多人完全一致**（铁律二）。dedicated server：只有 SimWorld。

## 3. Crate 布局与依赖铁律

| crate | 职责 | 依赖 |
|---|---|---|
| `bootstarp_render`（现有 `bootstarp` 改名） | 窗口 / wgpu / winit / 输入 / 音频 / egui + **RenderWorld 六阶段渲染管线**（Extract/Prepare/Queue/PhaseSort/Render/Cleanup） | bootstarp_ecs + 现状 |
| **`bootstarp_ecs`**（新） | hecs 封装：`GameApp`（按进程角色持 1~3 个 world）、初始化回调 + `Before`/`After` 拓扑调度（无调度段）、`Resource<T>` 模式、事件桥接、固定 tick 自驱节奏、`Side<S>` 类型级裁剪；**零渲染依赖**（headless 服务器直接用，§12） | hecs 0.11、glam 0.33 |
| **`bootstarp_net`**（新） | renet 网络栈封装：**通道模型**（§5.0：声明注册通道 + 泛型消息类型 + 三等级 ReliableOrdered/ReliableUnordered/Unreliable × S2C/C2S，**通道 ID = bincode-next Schema Fingerprint 映射 renet u8**）、协议与消息（连接握手验证通道）、`Replicate` 权威声明与 NetId 映射、epoch 权威交接、客户端权威移动同步（世界/锚定双坐标模式）、空间实体校验和差分、物理位姿高速率同步、多线程并发、内置通用组件（含锚定） | renet 2.0、renet_netcode 2.0、bincode-next（serde 兼容）、rayon、bootstarp_ecs |
| `voxel_render`（**重构**，§1.2） | **纯体素纯贪婪网格化库**：输入为区块粒度（32³/64³）体素，输出独立区块 mesh；零渲染/ECS/异步依赖，不感知空间实体 | — |
| **`voxelis`**（外部库） | 空间实体体素存储：SVO DAG + 共享 `VoxInterner` 去重 + LOD + 序列化（§6.1） | （外部依赖，发布状态见 §15） |
| **游戏 crate**（如 `isleward`） | 空间实体/双管线/游戏逻辑；voxelis↔voxel_render 适配层；注册游戏组件与消息 | bootstarp_render、bootstarp_ecs、bootstarp_net、voxelis、voxel_render |

**依赖铁律**：
- `voxel_render` 永远零依赖，不感知 hecs / wgpu / serde / renet / **voxelis**。
- `bootstarp_render` 依赖 `bootstarp_ecs`（六阶段渲染管线操作 RenderWorld 的 hecs::World 与调度），**不含 net / 体素存储**。
- `bootstarp_ecs` **零渲染依赖**（核心 headless 可用），不含 net / 体素存储。
- `bootstarp_net` 依赖 `bootstarp_ecs`，直接桥接 `hecs::World`，**不追求 ECS 无关泛型**；客户端权威移动同步、空间实体同步、物理同步、并发胶水集中放在 bootstarp_net。
- **voxelis↔voxel_render 适配层放游戏 crate**（或独立 glue），voxel_render 不感知 voxelis——从 voxelis 读体素适配为 voxel_render 输入的逻辑不侵入 voxel_render。
- 依赖图无环：`bootstarp_render` → bootstarp_ecs + wgpu/winit/音频等；`bootstarp_ecs` → hecs/glam；`bootstarp_net` → renet/renet_netcode/bincode-next/rayon + bootstarp_ecs；游戏 crate → 上述全部 + voxelis。

## 4. bootstarp_ecs 设计

基于 hecs 的轻量封装，替换/补充 bootstarp_render 现有回调式 `EventHandler`。bootstarp_ecs 是三个世界的宿主：`GameApp` 按进程角色持有 1~3 个 world，游戏代码**完全不知道自己在哪种进程里**——系统注册后由框架按进程角色自动分发。

### 4.0 GameApp：三世界容器与注册

```rust
pub struct GameApp { /* 按构建配置持有 1~3 个 world */ }

impl GameApp {
    /// 服务端模拟系统：AI、物理（除玩家自身）、伤害结算、世界规则
    /// dedicated server / 房主注册进 SimWorld；纯客户端不注册
    pub fn add_sim_systems<M>(&mut self, systems: impl IntoSystemConfigs<M>);
    /// 客户端系统：本地玩家移动控制（权威）、动画、音效、相机、乐观反馈
    pub fn add_client_systems<M>(&mut self, systems: impl IntoSystemConfigs<M>);
    /// 渲染系统：extract / prepare / queue / 自定义 pass
    pub fn add_render_systems<M>(&mut self, systems: impl IntoSystemConfigs<M>);
}
```

- **进程角色 → world 组合**：dedicated server = 仅 SimWorld；纯客户端 = ClientWorld + RenderWorld；房主/单机 = 三者全有（SimWorld 与 ClientWorld 同进程，经 LoopbackEndpoint 通信，铁律二）。
- **初始化（无 Startup 段）**：一次性初始化不走调度段，由**专门的初始化回调**承担（各 world 按需注入，如 `GameApp::init(world)` 或注册系统时附带初始化器）——调度段的 `Startup` 没有独立意义。
- **调度（无调度段）**：不划分任何调度段（`Startup`/`FixedTick`/`Update` 等一概取消）——`FixedUpdate`/`Draw` 同样取消，它们是"单线程帧循环里由累积器挤时间跑固定步长"的 Bevy 式模式产物，而本架构 SimWorld/ClientWorld 跑在**独立模拟线程**，固定 tick 就是线程主循环的自驱节奏（sleep 至下一 tick 或 spin，§12），不存在被渲染帧驱动的段；RenderWorld 不走调度，直接由渲染线程驱动六阶段管线（§4.1）。系统顺序一律由 **`Before<T>`/`After<T>` 拓扑排序**声明；需要语义分组/分隔（如"先于物理结算""模拟后广播"）时，编写一个**零内容系统**（具名结构体）作分隔锚点，其余系统 `Before`/`After` 它：

```rust
/// 零内容系统：仅作调度分隔锚点（系统是具名结构体，显式实现 System）
struct BetweenSimulationAndBroadcast;
impl System for BetweenSimulationAndBroadcast {
    fn run(&mut self, world: &mut World) { /* 空实现 */ }
}

app.add_system(BetweenSimulationAndBroadcast);
app.add_system(sim_a.after::<BetweenSimulationAndBroadcast>());
app.add_system(sim_b.before::<BetweenSimulationAndBroadcast>());
```

- **执行节奏（注册元数据，非调度段）**：系统按注册时声明的节奏运行——**tick 节奏**（30Hz 模拟主循环，§8.1，逻辑+物理锁步：SimWorld 的全部、ClientWorld 的模拟系统）与**帧节奏**（ClientWorld 表现系统：动画机、音效、相机、粒子）——节奏随系统注册声明，不是调度的段划分。
- **System（具名结构体，非函数/闭包）**：系统由**具名结构体**显式实现 `System` trait（**闭包不自动实现 System**）；`System` trait 本身**不泛型**（trait 泛型参数不能是类型），**端能力泛型放系统类型上**——`struct Sys<A: Authority>` 编译期单态化（§8.2）；系统身份 = `TypeId`，`Before<T>`/`After<T>` 排序约束用**类型**不用字符串。
- **Side 类型级裁剪（编译期，零运行期开销）**：零尺寸标记类型 + 关联常量，死分支在单态化后被编译器消除；**不在热路径用 `dyn Side`**（trait object 会使裁剪失效），泛型参数在系统注册点定死：

```rust
pub trait Side { const IS_SERVER: bool; }
pub struct Server;  impl Side for Server { const IS_SERVER: bool = true; }
pub struct Client;  impl Side for Client { const IS_SERVER: bool = false; }

/// 系统是具名结构体；端能力泛型放系统类型上（System trait 不泛型）
struct SomeSystem<S: Side> {
    _side: std::marker::PhantomData<S>,
}
impl<S: Side> System for SomeSystem<S> {
    fn run(&mut self, world: &mut World) {
        if S::IS_SERVER { /* S=Client 时整个分支被删除 */ }
    }
}
```

- **Resource<T>**：hecs 无资源概念，用 query 单例实体承载；提供 `Resource<T>` 包装模式。
- **事件桥接**：框架预置 `GameEvent` 双通道（框架事件 + 用户 `Events<T>` 手动 drain）。
- **固定 tick 节奏**：SimWorld/ClientWorld 模拟线程主循环按 `tick_interval` 自驱（sleep 至下一 tick 或 spin，§12），无累积器插入段；时间源与 bootstarp_render 现有 `TimeContext`（纯帧时间，渲染侧）并存，不替换。
- 内置组件：`Transform`（glam）、`Velocity`、`Camera`。

### 4.1 RenderWorld：Extract/Prepare/Queue 六阶段渲染管线

**借鉴 Bevy pipelined rendering（源自 Destiny）**：用一次受控的数据拷贝换掉所有共享状态的锁。RenderWorld 与 ClientWorld 分属不同线程，**Extract 是唯一全局同步窗口**——期间两个 world 都停住，只做纯数据拷贝；结束后客户端逻辑立刻开始下一帧，渲染线程用刚拷走的快照继续工作（双缓冲流水线）。

```
帧 N:   ClientWorld 逻辑 ──────┐
                              ▼
                    ┌─ Extract(N) ─┐   ← 两个 World 都停住，拷数据（极快）
                    └──────┬──────┘
帧 N+1: ClientWorld 逻辑(N+1)  │  Prepare/Queue/Render(N)   ← 两线程并行
                            ▼
                    ┌─ Extract(N+1) ─┐
```

- **节流规则**：Extract 的开始等双方就绪——逻辑慢则渲染等，渲染慢则逻辑等，帧率由较慢侧决定，快的一侧不会跑飞。
- **六阶段与纪律**：

| 阶段 | 职责 | 纪律 |
|---|---|---|
| **Extract** | 把渲染需要的最小数据集从 ClientWorld 拷入 RenderWorld | 只拷贝，不计算；能带变更过滤就只拷脏数据 |
| **Prepare** | 把快照加工成 GPU 数据：写 vertex/uniform buffer、建 bind group、计算实例化数据 | 只碰 RenderWorld |
| **Queue** | 决定每相机画什么：pipeline 特化（shader 变体）、生成 phase item（entity + pipeline id + 排序键 + draw fn id） | 不碰 GPU 命令编码 |
| **PhaseSort** | 排序：不透明近→远（省 overdraw），透明远→近（混合正确性） | |
| **Render** | 遍历 phase item，执行 DrawFunction → wgpu encoder → submit → present | |
| **Cleanup** | 跨帧清理 | 跨帧持久数据（pipeline 缓存、buffer）放 Resource，不随实体清空 |

- **Extract 的三种实现**：
  1. **手写 extract 系统**：`struct ExtractSprite; impl System for ExtractSprite`（`run` 内 `main: &World, render: &mut World` 独占调用一次），用于需要投影转换的数据（如把 `Sprite + Transform` 投影为精简的 `ExtractedSprite`）。
  2. **derive 式声明拷贝**：`#[derive(ExtractComponent)]` / `#[derive(ExtractResource)]`，框架自动生成拷贝系统，可实现 trait 自定义转换；本帧未 extract 的组件自动从渲染世界移除，避免幽灵数据。
  3. **资产通道**：Mesh/Image 等大资产走独立的 `RenderAsset` 抽象（上传成 GPU 纹理/缓冲并由资源管理），不走逐实体 extract。
- **Entity ID 预保留**：RenderWorld 预保留与 ClientWorld 相同的实体 ID 空间，extract 时直接按 ID 插组件，无需每帧 spawn / 重建映射。

> 宿主与铁律：六阶段管线收敛在 **`bootstarp_render`**（RenderWorld 的宿主，依赖 bootstarp_ecs 操作渲染世界与调度）——`bootstarp_render` 提供 acquire_frame/present 原语 + 管线阶段组织；`bootstarp_ecs` 保持**零渲染依赖**（核心 headless 可用），不含任何 wgpu/winit 代码。

## 5. bootstarp_net 设计

bootstarp_net 是基于 **renet（renet_netcode，netcode.io 协议）** 的网络栈封装，直接桥接 `hecs::World`。不引入实体复制框架——空间实体大块体素数据、物理高频位姿、实体快照都走自研通道，统一在此实现。

### 5.0 通道模型（Channel）：单机/联机统一的传输抽象

**单机与多人唯一区别是传输实现**（铁律二）。SimWorld 与 ClientWorld 之间不通过"每个消息一个方法"的 `Transport` trait，而是**声明并注册通道**：

```rust
// 通道三等级（renet 原生）
pub enum Reliability { ReliableOrdered, ReliableUnordered, Unreliable }
// 通道方向（S2C = 服务器 → 客户端，C2S = 客户端 → 服务器）
pub enum Direction { S2C, C2S }

// 通道 ID：bincode-next 的消息类型 Schema Fingerprint
// 注册时映射为 renet 的 u8 ChannelId（方向内唯一），指纹用于握手验证
pub struct ChannelId { renet: u8, fingerprint: bincode::SchemaFingerprint }

// 注册通道：消息类型 M 在编译期绑定到通道，指纹由 M 的 schema 唯一确定
pub fn register_channel<M: NetMessage>(dir: Direction, reliability: Reliability) -> ChannelId;

// 端点 API：按通道收发，消息类型由泛型静态保证
impl Endpoint {
    pub fn send<M: NetMessage>(&mut self, chan: ChannelId, msg: M);
    pub fn recv<M: NetMessage>(&mut self, chan: ChannelId) -> Vec<M>;  // drain 本通道已就绪消息
}
```

- **通道登记**：`ServerChannels` / `ClientChannels` 两个静态注册表（编译期枚举或惰性初始化），框架与游戏代码按需注册；**同一协议定义在两端编译期一致**（§13）。**指纹 → renet u8 映射**：通道注册时把指纹分配到 `renet::ChannelConfig.channel_id`（方向内唯一，S2C 与 C2S 可重复编号，与 renet `client_channels_config` / `server_channels_config` 双向分离天然对应）；**指纹本身用于握手验证**（§13）——类型定义变了，指纹就变，协议漂移在握手期即可捕获。
- **等级 → renet 实现**：`ReliableOrdered` → `renet::SendType::ReliableOrdered { resend_time }`（按序不丢）；`ReliableUnordered` → `renet::SendType::ReliableUnordered { resend_time }`（可靠不保序，通道间独立流避免队头阻塞）；`Unreliable` → `renet::SendType::Unreliable`（允许丢，新到覆盖旧）。
- **典型通道**：`PlayerMove`（C2S · Unreliable）、`Interact`（C2S · ReliableOrdered）、`Snapshot`（S2C · Unreliable）、`SpatialEntity`（S2C · ReliableOrdered，体素校验和差分）、`GameEvent`（S2C · ReliableOrdered）——具体注册由游戏与框架共同声明（§5.1/§6.4）。
- **两端实现**：`LoopbackEndpoint`（单人/房主：进程内 mpsc 回环，按通道分发，可注入延迟/丢包）与 `RenetEndpoint`（多人：renet + renet_netcode），二者实现同一**通道端点**抽象，协议与游戏逻辑零改动；`poll` 语义由 `recv` 按通道 drain 承担。
- **`bootstarp_net` 用 cargo feature 暴露 `local`（LoopbackEndpoint）/ `renet`（RenetEndpoint）**，游戏代码只面对通道声明与 `send`/`recv`，不感知具体传输。

### 5.1 协议与消息分层

- **序列化**：**bincode-next**（serde 兼容的下一代 bincode，既定选型）；消息为强类型 Rust 枚举，编译期协议一致。bincode-next 提供 **Schema Fingerprinting**——消息类型 schema 的稳定指纹，直接作为通道 ID（§5.0），类型定义变更即指纹变更，协议漂移可被握手验证捕获（§13）。
- **可靠性分层**（映射 §5.0 三等级，由 renet 通道层实现）：
  - **ReliableOrdered**（renet `SendType::ReliableOrdered`）：连接生命周期事件、空间实体体素全量快照、体素差分编辑、关键游戏事件——必须按序、不丢。
  - **ReliableUnordered**（renet `SendType::ReliableUnordered`）：可靠不保序，通道间独立流避免队头阻塞（如大快照通道与小消息通道分离，§18 待定项）。
  - **Unreliable**（renet `SendType::Unreliable`）：物理实体高频位姿快照、实体状态快照、插值数据——允许丢，新到覆盖旧。
- **tick 同步**：服务器消息头携带 tick 与序列号（用于快照排序、插值缓冲与丢包检测，§8.1）。

### 5.2 权威循环封装与网络线程职责

**网络 I/O 线程与模拟线程解耦（关键决策：不做 naia 式包处理与 tick 锁步）**。naia 的模型是"五步循环"（receive/process/world_events/tick_events/send 全部与 tick 锁步、串行执行），包处理阻塞模拟。bootstarp_net **不采用**——包的处理在独立网络线程内完成，模拟线程只消费已就绪的消息。renet 为**同步 API**（`server.update(delta)` / `client.update(delta)` + `transport.update(delta, ...)` 轮询驱动），驱动放在网络 I/O 线程（无 tokio）。

- **网络 I/O 线程**（每端一，同步驱动 renet）：
  - **收包方向**：`transport.update()` + `server/client.update()` 收包 → 在**网络线程内完成反序列化**（字节 → 强类型消息）→ 按消息类型分发 → 简单复制的实体快照直接写入**双缓冲快照存储**（§5.5）→ 其余消息入队至模拟线程。
  - **发包方向**：从模拟线程拉取待发数据（简单复制快照 / 复杂复制消息 / 自定义消息）→ 在**网络线程内完成序列化**（消息 → 字节）→ token-bucket 带宽分配（§10）→ `transport.send_packets()` flush。
  - **关键约束**：反序列化/序列化/带宽分配/快照写入都在网络线程，**模拟线程不被包处理阻塞**；模拟线程按自己的 tick 节奏运行，两线程用 channel + 双缓冲解耦。renet 同步 API 天然适合独立线程轮询，无需 async runtime。
- **模拟线程**：每 tick 处理已就绪消息（drain 消息队列 + 读取双缓冲快照）→ 游戏逻辑 / 角色控制 / 插值 → 产出待复制的状态变更 → 交给网络线程组包。bootstarp_net 封装为 `server.tick(world)` / `client.tick(world)`，并桥接 hecs::World。

### 5.3 客户端权威移动同步（自研）

角色同步用**客户端权威移动 + 服务器校验**（MC 模式），不做乐观预测/回滚：

- **双坐标模式**：角色同步包支持两种坐标——
  - **世界坐标**（在地上/自由空间）：客户端发自身 `Transform` + `Velocity`。
  - **锚定坐标**（在载具上，§9.2）：客户端发 `(载具ID, localPos, localRot)`——**站在船上的角色同步是免费的**：船动他自动跟着动，只在走动时发局部坐标增量，且永远不会出现船和乘客不同步的抖动（刚性绑定）。
- **服务器校验（§8.4）**：客户端上报自身位置，服务器做合理性校验（L1 速度上限、穿墙检测、异常回弹；L2 重模拟抽查）；不合法则下发 `ForceMovementPacket`，客户端**硬重置**到权威状态（epoch 协议）。
- **未被操控的实体**：服务器快照 + 插值渲染（§8.3）。
- **标记组件**：bootstarp_net 提供 `ClientControlled` / `Anchored` / `Interpolated` 标记 + 对应 hecs 系统模板。

> 角色用 `KinematicCharacterController` 运动学控制器（§9），客户端权威移动是沙盒品类标准答案（MC/VS2/Aeronautics 同款）；服务器校验兜底，不做严格预测和解。

### 5.4 内置通用组件（开箱即用）

- `Transform`（glam，position + rotation 四元数，字段经量化和差分压缩）
- `Velocity`（linvel + angvel，供插值外推与预测初值）
- `ClientControlled` 标记
- 物理句柄（`RigidBodyHandle` / `ColliderHandle`，**不复制**，纯本地；见 §9.3）

游戏特定组件（血量 / 背包 / 方块交互…）约定放游戏 crate（未来 `isleward_game`），通过协议注册入口追加。

### 5.5 复制机制：权威声明、NetId 映射与简单/复杂复制分层

#### 0. 权威声明（数据级裁剪，铁律三）

**权威与复制策略写进组件声明**，`derive` 宏生成复制代码——复制方向由宏自动生成，游戏代码不可绕过：

```rust
#[derive(Component, Replicate)]
#[replicate(authority = Client, rate = 20Hz)]   // 上行：客户端 → 服务端 → 广播
struct PlayerKinematics { pos: Vec3, vel: Vec3, on_ground: bool }

#[derive(Component, Replicate)]
#[replicate(authority = Server, interpolated)] // 下行：服务端 → 客户端，插值渲染
struct MobTransform(Vec3);

#[derive(Component)]                            // 不离开服务端（天然 server-only）
struct MobAiState { target: Option<NetId> }

#[derive(Component, ClientOnly)]                // 不离开客户端
struct AnimationController { /* ... */ }
```

- 框架按 `authority` 生成两条复制管线：**Client 权威**进上行打包器（`PlayerMovePacket`），**Server 权威**进快照下行器（`SnapshotDelta`）。
- **NetId 映射**：三个世界的 `Entity` 互不通用。SimWorld 给每个可复制实体分配 `NetId(u32)`，ClientWorld 维护 `NetId → Entity` 映射表，RenderWorld 复用 ClientWorld 的实体 ID 空间（§4.1 预保留）；跨世界引用一律用 NetId（含组件字段内引用）。

bootstarp_net 把「需要跨网络复制的状态」分成两类，用**两套不同机制**实现，避免用同一套逐字段 diff 硬套所有数据（这是当初放弃 naia 的根因——naia 只有逐字段复制一条路）。

#### A. 简单复制（通用框架，bootstarp_net 内置）

对**字段少、高频、同构、可逐字段量化差分**的组件，提供一套通用复制框架：

- **适用**：`Transform`、`Velocity`、血量、朝向等标量/小向量组件；物理实体位姿快照；实体状态快照。
- **机制**：字段经量化压缩（§10），按 tick 采集脏字段，量化差分后经**不可靠通道（Unreliable）** 高频下发；客户端**插值**（§8.3）。
- **快照存储（双缓冲）**：网络线程收包后把某实体的最新字段值直接写入**双缓冲快照存储**（front/back 两份，原子交换），模拟线程读 front 侧——**快照不经消息队列**，实现「高频小数据零队列开销、网络线程直写、模拟线程直读」。
- **兴趣管理（两级，参考 naia 的 Room/UserScope）**：粗粒度按分区/维度（Room 等价）+ 细粒度按玩家可见半径（UserScope 等价）决定某实体是否进入某玩家的复制集合（§6.5）。
- **带宽分配（token-bucket，参考 naia）**：发送循环按优先级（per-entity gain）在 `target_bytes_per_sec` 预算内分配（§10）。
- **物理实体位姿——单独同步通道（通用框架内的专用通道）**：载具/刚体/可动空间实体的 `Transform`+`Velocity` **不走普通实体快照，单列一条专用同步通道**——比 tick 率更高的发送频率（默认 60Hz，§9.6）、专用量化差分、睡眠刚体降优先级（§9.7）。这条通道虽属简单复制机制（同构小字段量化差分），但**单独实现同步**（速率、带宽、差分策略独立于 30tps 实体快照），接收端同时驱动**插值渲染**与**影子物理 kinematic 镜像**（§9.4）。

> 设计参考：简单复制的「两级兴趣管理 / token-bucket 带宽 / 量化数值类型」借鉴 naia 的成熟模式，但用 renet Unreliable 通道 + 双缓冲快照实现，不引入 naia 的逐字段 diff 引擎。

#### B. 复杂复制（自研专用同步，bootstarp_net 专用通道）

对**大块、结构化、自带一致性语义、不适合逐字段 diff**的数据，用**专用同步协议**单独实现：

- **适用**：**空间实体体素数据**（§6.4 校验和 + 版本戳 + 全量快照 + 稀疏编辑集 + 版本漂移重发）；**空间实体装饰列表**（低频结构变更）；**锚定关系**（§9.2）；**权威委托**（§7 grant/revoke）。
- **机制**：每种数据一条**专用可靠通道（ReliableOrdered）**（或按实体拆通道，§18 待定项），走自己的一致性协议（校验和/版本戳/差分/全量重发），**不经简单复制的逐字段 diff 与快照存储**。
- **体素数据特例**：voxelis 序列化字节 + zstd，校验和兜底一致性（§6.4）；这是「大块数据自研通道」的典型案例，也是 naia 逐字段模型不适配的核心场景。

> 分层理由：简单复制优化「高频小字段」的带宽与延迟，复杂复制保证「大块结构化数据」的一致性与按需重传——两者数据形态与一致性需求根本不同，强行统一只会两头不讨好。

## 6. 世界模型：空间实体（Spatial Entity）与体素同步

**世界模型重构**：本游戏是**稀疏世界**，没有全局体素地图。世界由一个个**独立渲染、独立存储的空间实体**组成。游戏不区分空间实体大小——空岛、飞船、载具在空间实体这一抽象上**同构**，仅内容多寡不同。

### 6.0 空间实体定义

> **空间实体 = 一个可移动/可旋转的体素容器**：有自身 transform（在世界中的位置/朝向），内部用局部坐标；内容存于容器内，随容器一起存储/移动/同步/渲染。

- 每个空间实体是一个 hecs 实体，持 `Transform`（世界位姿）+ 空间实体内容组件。
- 空间实体内部有**两套管线**（§6.6）：体素管线 + 装饰管线。
- 因为空间实体可移动/旋转且同构，「载具」与「空岛」共用同一套存储/同步/物理挂载逻辑——载具即「会动的空间实体」，与 §9 物理分层天然契合。

### 6.1 体素存储：voxelis + 共享 Interner

**核心决策：空间实体的体素数据用 [voxelis](https://github.com/WildPixelGames/voxelis) 存储**，它是一个 **SVO DAG**（稀疏八叉树 + 有向无环图去重）库。

- **每个空间实体持一个 voxelis `VoxModel` / `VoxTree`**（内部按 IVec3 网格组织多个 `VoxChunk`），体素边长 **0.125m（1/8 m）**。
- **区块粒度（§1.2 决策）**：网格化与体素编辑的最小单位为 **区块 32³（voxelis 深度 5）**；开发期不锁定，可切换 **64³（深度 6）**。区块 = 空间实体内部子网格，空间实体可含多个区块；兴趣/版本/同步仍按空间实体整体（§6.4），区块是存储/编辑/网格化的切分单元。
- **坐标系（自 PLAN.md 迁移，voxel_render 全局约束）**：X 右、Y 前、Z 上；3D 数组 Z 连续存储；位布局 x/y ≤ 127、z ≤ 255（z 半格精度，内部 `<<1`）——32³/64³ 区块天然满足该上限。
- **所有空间实体共享同一个 `VoxInterner`**（`Arc<RwLock<VoxInterner<T>>>`）：voxelis 把 SVO 节点哈希去重成 DAG，相同子树跨 chunk、跨空间实体只存一份 → 大量同构结构（同型飞船、重复建筑）内存极省。共享 Interner 是本设计的关键，把「去重」从单实体提升到全世界。
- **体素粒度映射**：`VoxChunk::chunk_size / voxels_per_axis(lod)` = 体素尺寸。选定 `chunk_world_size` 与 `MaxDepth` 使体素 = 0.125m（具体 chunk 边长/深度参数**实现期按 voxelis 能力定型**）。
- **可序列化**：voxelis `VoxModel` 自带 serialize/deserialize（leaf/branch patterns + varint），可直接作为网络同步与存盘的字节格式。

> 决策记录见 §16：选 voxelis 而非自研 SVO / 平坦数组，因 SVO DAG 天然契合稀疏世界 + 共享 Interner 跨实体去重 + 自带 LOD/序列化。

### 6.2 数据分工

| 数据 | 同步方式 | 通道 |
|---|---|---|
| **玩家角色** | **客户端权威上报**（世界坐标 / 锚定坐标双模式，§5.3） + 服务器校验 | C2S · Unreliable |
| **实体状态**（位置/速度/血量/朝向…） | 自研实体快照 + 量化差分 | S2C · Unreliable（高频） |
| **物理实体位姿** | 高速率快照（§9.6） | S2C · Unreliable |
| **空间实体 transform** | 随实体快照 / 物理位姿（可动空间实体） | S2C · Unreliable |
| **空间实体体素数据** | **校验和 + 差分**（同步单元 = 空间实体） | S2C · ReliableOrdered |
| **空间实体装饰列表** | 校验和 + 差分（结构变更低频） | S2C · ReliableOrdered |
| **空间实体渲染网格** | **不同步**——客户端收到体素数据后本地跑 `voxel_render` 网格化 | — |

> 关键推论：**体素网格永不跨网络**。服务器与客户端都只传体素数据；网格化在各自端用同一份 `voxel_render` 完成，守住 `voxel_render` 零依赖铁律——它不感知 voxelis / 网络 / ECS。

### 6.3 体素网格化：复用 voxel_render

- **从 voxelis 读取体素 → 适配为 `voxel_render` 输入 → GreedyMesher 网格化**。适配层（voxelis 的 SVO 遍历取体素 → voxel_render 的稠密/调色板块输入）放在 `bootstarp_net` 或游戏 crate，**不侵入 voxel_render**。
- **voxel_render 重构（§1.2 决策）**：改造为**纯体素纯贪婪网格化库**——输入区块粒度（32³/64³）体素，输出独立区块 mesh；**网格化按区块进行**（每区块一个 mesh），空间实体 = 区块 mesh 集合，随实体 transform 摆放。这解决了 stb 位布局坐标上限（127×127×255）与"大空间实体单 mesh"的冲突，并为跨区块并行网格化预留结构（每区块一个 `GreedyMesher` 实例）。
- voxelis 自带 `generate_naive_mesh_arrays`（naive 法），**不采用**；沿用 `voxel_render` 的 greedy 网格化（面数更少、已是现有资产）。
- 共享 Interner 让相同子树跨实体去重，但**网格化按区块粒度**进行；相同子树的**体素数据**共享，**网格**按区块各持一份（实现期可加 mesh 级缓存复用）。

### 6.4 空间实体同步机制（校验和 + 差分）

同步单元从「全局 Chunk」改为「空间实体」。每个空间实体以**实体标识**为键，服务器持权威体素数据，客户端持副本：

1. **校验和（版本戳）**：每个空间实体维护 `voxel_version`（单调递增）+ 体素数据校验和。客户端入范围/周期上报自己持有的 `(实体, version)`，版本一致则零传输。
2. **全量快照（入范围 / 版本落后过多 / 校验不符）**：服务器发送该空间实体完整 voxelis 序列化字节。SVO DAG + 共享 Interner 已高度压缩，再叠加 **zstd** 后走可靠通道（ReliableOrdered）。
3. **差分更新（局部编辑，服务器发起）**：**体素编辑一律由权威服务器发起**——客户端不本地改体素，只上送"放置/破坏请求"（走 C2S · ReliableOrdered 通道，§5.1）；服务器校验后应用 voxelis 的 `VoxOpsBatch`（批量编辑）记录**稀疏编辑集**下发，客户端应用到本地副本并自增版本。编辑集远小于整实体快照。客户端对放置/破坏只做本地视觉近似（高亮/裂纹），以服务器下发为准。
4. **版本漂移修复**：客户端应用差分后重算校验和，与服务器不一致（丢包/乱序漏编辑）则请求该实体全量重发——校验和兜底一致性。

### 6.5 兴趣管理（空间实体加载/卸载）

稀疏世界没有连续 Chunk 网格，兴趣管理以**空间实体为粒度**：

- 服务器按玩家位置维护「该玩家可见的空间实体集合」（按空间实体包围体/半径），玩家移动时增量算差集：新入范围的空间实体走 §6.4 全量快照，出范围的客户端本地卸载。
- **实体兴趣管理**与空间实体通道统一：空间实体本身就是「活物 + 地形」的统一载体，其 transform 走实体快照、体素内容走校验和差分，两者用同一兴趣集合，无需两套。
- **带宽优先级**：近处/大体素量/玩家所在的空间实体优先；差分优先于全量。

### 6.6 空间实体的两套管线

每个空间实体内部有两套并存的内容管线，统一存于该实体、随实体移动/同步：

| 管线 | 内容 | 存储 | 网格化 |
|---|---|---|---|
| **体素管线** | 0.125m 体素构成的实体主体 | voxelis VoxModel/VoxTree（共享 Interner） | `voxel_render` greedy 网格化 |
| **装饰管线** | 对齐到 1/8 网格的**任意模型**装饰（家具/零件/细节件） | 子对象列表：`{ 模型引用, 1/8 网格对齐的局部变换 }` | 直接摆模型网格（非体素化） |

- **装饰 = 空间实体内的子对象列表**，随空间实体一起存储/移动/同步；装饰的局部变换对齐到 1/8（0.125m）网格，与体素管线同网格基准，保证体素与装饰在空间上对齐咬合。
- 装饰是「任意模型」（非体素化网格），适合精细/不可体素化的细节件；体素管线承载可破坏/可编辑的主体结构。
- 装饰列表变更低频，走校验和 + 差分（同 §6.4）；渲染时装饰网格随空间实体 transform 摆放。

## 7. 权威与全局状态

- **权威模型（二次转向）**：角色移动**客户端权威 + 服务器校验**（§5.3/§8.4）；物理（载具/刚体）纯服务器权威（§9）；体素编辑服务器发起（§6.4）。对「玩家直接操控的物理实体」（驾驶载具），服务器可把该实体的写权限临时委托给客户端（自研 grant/revoke 协议）；**客户端写回的状态服务器侧仍需校验**。
- **权威交接（epoch）**：客户端权威不是绝对的——服务器强行介入（传送、击退、坠落重生、反作弊纠正）时用 **epoch 状态纪元协议**显式交接（§8.4）：服务器每次介入 +1 epoch 并下发权威状态，客户端**硬重置**为包内值、后续上行带新纪元；服务器对基于旧纪元的落后包**直接丢弃**。
- **全局状态**：服务器侧单例（计分板、世界时间、天气）经 S2C · ReliableOrdered 通道广播给所有客户端，与 bootstarp_ecs 的 `Resource<T>` 模式对接承载「世界元数据」。

## 8. 权威模型与同步节拍

### 8.1 单 tick 流（逻辑-物理锁步）

系统用**单一 tick 流**推进，**逻辑与物理在同一模拟线程内锁步**（二次转向：撤销物理线程分离，§17）：

- **tick 节拍**：**30tps**（`tick_interval ≈ 33.3ms`）。服务器每 tick：逻辑结算 + `rapier pipeline.step()`（`dt = tick_interval`）+ 广播快照；客户端每 tick：本地角色控制（`KinematicCharacterController`）+ 影子物理镜像（§9.4）+ 插值渲染。
- **锁步理由**：物理与逻辑间无跨线程同步开销，系统级并行用 rayon（§17）；物理 step 与逻辑结算同 tick 保证服务器模拟确定性。
- **模拟线程自驱**：SimWorld/ClientWorld 跑在独立模拟线程，固定 tick 是线程主循环的节奏（sleep 至下一 tick 或 spin），**不依赖渲染帧回调、无调度段**（§4.0；与 §12 headless 自驱同构）。
- **tick 编号**：服务器 tick 单调递增，消息头携带 tick 与序列号（用于快照排序、插值缓冲、丢包检测）；客户端据此做插值与外推。
- **物理实体同步速率**：物理实体位姿可**每 tick 多帧发送**（快照速率高于 tick 率，默认 60Hz，见 §9.6），tick 编号 + 帧内序号共同标定快照时序。

### 8.2 权威分层（二次转向，撤销乐观预测）

按对象类型分三类权威：

| 对象 | 权威 | 同步内容 |
|---|---|---|
| **玩家角色** | **客户端权威移动 + 服务器校验**（MC 模式） | 双坐标模式：世界坐标（在地上）/ 锚定坐标（在载具上，`{载具ID, localPos, localRot}`，§5.3/§9.2） |
| **载具/物理实体** | **服务器权威**（驾驶时可临时委托，§7） | `Transform` + `Velocity`，高速率快照（§9.6），兴趣区域内 |
| **交互事件**（放置方块、施加推力、伤害） | **服务器校验后广播** | 离散事件（S2C · ReliableOrdered 通道） |

- **角色客户端权威**是沙盒品类标准答案（MC/VS2/Aeronautics 同款）：角色移动自由度极高（跳/爬/搭方块），严格预测和解成本远大于收益；服务器只做合理性校验（§8.4）。
- **共享 system（具名结构体，§4.0）**：游戏逻辑 system 只写一遍（**具名结构体**，端能力泛型 `struct Sys<A: Authority>`），同时编译进服务器与客户端；端差异用**泛型/trait 编译期注入**（无运行时 `isServer` 分支）——服务器实现提供权威-only 能力（掉落物生成、伤害结算、权威写库、广播），客户端实现提供本地-only 能力（角色控制器驱动、视觉/音效反馈）。

### 8.3 客户端权威移动同步（bootstarp_net 自研）

- **双坐标模式**（§5.3）：角色同步包支持世界坐标与锚定坐标两种模式；站在载具上的角色发锚定坐标（同步成本近零，船动乘客自动跟随）。
- **服务器校验与纠正**（§8.4）：客户端上报位置，服务器校验不合法时下发 `ForceMovementPacket`（epoch 协议）；客户端收到后**硬重置**为包内权威状态（不做回滚重放、不做平滑 snap）。
- **未被操控的实体**：服务器快照 + 插值渲染（插值缓冲按快照速率标定）。

### 8.4 服务器校验与纠正：epoch 协议 + L1/L2 校验（三次转向）

**客户端权威移动 + 服务器一票否决**。服务器**永远不直接积分玩家位置**，只发修正令。修正用 **epoch 状态纪元**使交接显式、有序、可 ack：

```rust
// 客户端 → 服务端（上行，C2S · Unreliable 通道）
struct PlayerMovePacket {
    seq: u32,            // 客户端本地递增
    base_epoch: u32,     // 客户端当前承认的权威纪元
    pos: Vec3, vel: Vec3,
    yaw_pitch: (f32, f32),
    on_ground: bool,
}

// 服务端 → 客户端：强制修正（S2C · ReliableOrdered 通道）
struct ForceMovementPacket {
    epoch: u32,          // 服务端递增：每次强制介入 +1
    pos: Vec3, vel: Vec3, // 击退 = 给一个速度冲量
}
```

**三条规则**：
1. 客户端收到 `ForceMovementPacket`：状态**硬重置**为包内值，`base_epoch` 更新，后续上行包带新纪元。
2. 服务端收到 `PlayerMovePacket`：`base_epoch` 落后 → **直接丢弃**（基于被推翻的旧状态算出）；一致 → 接受并校验。
3. 击退类"只改速度"的介入走同一通道：客户端把 `vel` 叠加进自己的模拟继续跑。

**反作弊校验（三档，L1 第一天就上，结构按 L2 设计）**：
- **L1 合理性检查**（MC 的 "moved too quickly" / "moved wrongly"）：相邻上报位移 ≤ 最大速度 × 间隔 + 容差；垂直方向检查飞行特征；速度上限（移动/跳跃速度包络）、穿墙检测（角色胶囊与权威 collider 碰撞查询）、异常回弹（突变位置检测）。成本极低，挡住最蠢的挂。
- **L2 服务端重模拟校验**：上行包附带输入，服务端用**共享移动库**抽查重算，偏差超阈值则下发 `ForceMovementPacket` 纠正。
- **L3 全服务端权威**：回退到预测/回滚方案（架构留有退路，但明确不走）。

**校验原则**：宁可放过小偏差（手感优先），抓住大异常（作弊/卡死）；校验阈值联调标定。

## 9. 物理：rapier3d 与网络同步

游戏含可组装的物理载具/机械结构。物理引擎用 **Rust 原生 rapier3d 0.34**（features `parallel` + `simd-nightly`），服务器与客户端同进程内直接调用，无跨语言边界。

### 9.1 角色：运动学控制器（非动力学刚体）

角色**不做成动力学刚体**，用 **rapier `KinematicCharacterController` 运动学控制器**——这绕开了动力学刚体在联机下的大量坑（抖动、滑动、被甩飞、穿透）。

- **客户端权威移动**：客户端本地跑角色控制器（碰撞、台阶、斜坡、防穿墙），客户端权威决定角色位置，上报服务器（§5.3/§8.3）。
- **服务器侧**：服务器同样模拟角色的运动学胶囊（同一控制器代码），用于校验客户端上报位置的合理性（§8.4）与权威结算（撞击伤害、拾取判定）。
- **共享移动库（普通函数，非共享系统）**：KCC 封装为**纯函数库**（无全局状态、无 ECS 依赖），客户端控制器与服务端校验器（L2 重模拟）各自调用；两端同参（`dt = tick_interval`），浮点行为一致（避免 `fast-math` 类编译选项）——共享**函数**不需要两边 World 数据布局一致，这是与"共享系统"的本质区别。

### 9.2 锚定系统（Anchoring）：角色与载具的搭乘关系

角色与载具的耦合**用锚定 + 坐标空间变换，不用物理摩擦**（接触求解只留给瞬态交互：撞击、推挤、飞溅碎片）。这是所有载具类游戏（MC Create、VS2、Aeronautics/Sable）的通用做法。

- **锚定建立**：角色脚下射线检测命中载具碰撞体 → 记录锚定关系 `{bodyId, localPos, localRot}`；每帧 `角色世界坐标 = 载具当前 transform × localPos`。
- **锚定中移动**：角色在甲板上走动时，移动输入先**转换到载具局部空间**（减去载具运动分量），更新 `localPos`，再变换回世界坐标渲染。
- **解除锚定**（起跳/走出边缘）：把载具当前速度**继承**到角色世界速度上——从移动的船上起跳带船速飞，物理正确且手感自然。
- **同步**：锚定角色的同步包发 `(载具ID, localPos, localRot)` 而非世界坐标（§5.3）——**船上角色同步免费**，船动他自动跟随，只在走动时发局部增量，永不出现船与乘客不同步的抖动（刚性绑定）。
- **服务器端**同样维护锚定关系，用于校验与广播。
- **空间实体嵌套**（§16）：父子空间实体用 rapier 关节绑定；角色锚定在子实体上时，`bodyId` 指向实际承载的刚体。

### 9.3 角色与物理实体的交互（三个方向）

1. **角色推动小物体**（碰到碎片/箱子）：角色是运动学的，物理引擎不会自动推开动力学刚体，需显式实现——
   - 客户端：角色控制器检测到与刚体接触（`KinematicCharacterController` 返回碰撞信息），**本地立即给刚体施加冲量**（手感即时）；
   - 同时上报服务器（或服务器端运动学胶囊检测到同样接触，施加权威冲量）；
   - 分歧处理：小物体轨迹各端允许有偏差，服务器周期性快照纠正。**低重要性物理用一致性换简单**（推箱子歪 10cm 无人察觉）。
2. **物理实体撞角色**（载具撞人、碎片砸人）：**服务器是唯一裁判**——服务器模拟检测到载具/碎片与角色胶囊碰撞 → 计算伤害和击退 → 下发事件；客户端收到后播放击退动画，可提前视觉预测但以服务器为准。
3. **角色站上载具**：走锚定（§9.2），不走物理摩擦。

### 9.4 客户端影子物理世界

客户端本地维护一个 rapier 世界供角色控制器查询，但它**不是模拟，是镜像**：

- 载具刚体全部设为 **kinematic**，transform 由网络快照插值驱动；
- 地形/空间实体 collider 从本地区块数据生成（与「体素网格永不跨网络」§6.2 同一原则，纯函数天然与服务器一致）；
- 角色在这个世界里做碰撞查询、射线检测、锚定判定；
- **例外**：被玩家推的小物体、驾驶中的载具（若委托 ownership）在客户端是 **dynamic 本地镜像体**（§9.5）。

### 9.5 物理实体：服务器权威 + 快照插值（高速率同步）

- **权威模型**：**纯服务器权威**——物理只在服务器 step（与逻辑锁步，§8.1）；客户端不为载具/刚体跑权威物理（影子物理只是镜像，§9.4）。
- **驾驶委托**：驾驶中的载具可临时把写权限委托给驾驶者（grant/revoke，§7），客户端本地跑 dynamic 镜像体即时响应，服务器校验后接管权威。
- **同步**：载具/刚体 `Transform`+`Velocity` 快照量化差分，以**比 tick 率更高的频率**（§9.6）经不可靠通道（Unreliable）下发，客户端插值渲染。
- **物理组件**（bootstarp_net 内置）：
  - `Transform`（position + rotation 四元数）——复制，玩家与载具都用；
  - `Velocity`（linvel + angvel）——复制，供插值外推；
  - `RigidBodyHandle` / `ColliderHandle`（rapier 句柄，**不复制**，纯本地）——服务器与客户端各自维护 rapier world；
  - `Anchored`（锚定关系，`{bodyId, localPos, localRot}`）——角色在载具上时复制。

### 9.6 高速率同步（载具/可动空间实体）

物理实体（载具/刚体）的位姿用**独立高速率同步**（默认 **60Hz**，可配），经不可靠通道（Unreliable）下发（丢一包不影响，新快照覆盖旧），避免快速运动/旋转下的渲染抖动：

- **载具作为空间实体**：可动空间实体（载具）的**位置与方向**走独立高速率同步（与其物理位姿同步频率一致）；其余实体快照仍按 tick 率（30tps）。
- 快照速率高于 tick 率（30tps）时，**同一 tick 内取多帧物理状态外推/子步发送**（实现期定：物理子步或状态外推），配合量化差分（§10）+ 睡眠刚体零变化（§9.7）控制带宽。
- 客户端插值：快照越密插值区间越短；插值缓冲深度按高速率标定（60Hz 下 500ms 缓冲 ≈ 30 个快照）。
- **客户端双驱动**：同一条物理位姿快照流在客户端驱动两处——渲染插值（位置/朝向平滑）与**影子物理 kinematic 镜像**（§9.4 的载具 kinematic body，transform 由快照插值驱动，供角色控制器碰撞查询/射线检测/锚定判定）。
- **权威不变**：物理只在服务器 step；客户端不预测载具物理，只做快照插值。

### 9.7 体素碰撞与带宽

- **体素碰撞**：空间实体的体素数据（§6）在**体素烘焙侧**烘焙成 rapier collider；**烘焙必须合并 box + 增量更新**——0.125m 粒度直接生成 collider 会产生数十万小 box，须按同质区域合并（convex/box 化），挖/放方块时只更新受影响区块的 collider。**可动空间实体（载具）本身就是刚体**——其体素主体烘焙为该刚体的 collider，空间实体同构 ⇒ 载具与空岛共用存储/碰撞逻辑。**烘焙结果不跨网络**——客户端影子物理 world 用同一份体素数据 + 同一烘焙代码在本地重建。
- **模拟线程不持有体素数据**：模拟线程只持烘焙后的 collider 集合；体素 `VoxModel`（含 Interner）存于体素烘焙模块，编辑经消息驱动、collider 增量回传模拟线程（§17）。
- **带宽**：载具/刚体 `Transform`+`Velocity` 快照走量化差分（§10），高频变化但字段少；睡眠/静止刚体（rapier island sleeping）不产生位姿变化，天然省带宽，可对静止 body 降低同步优先级（§6.5）。

## 10. 性能、带宽与诊断

- **量化属性**：自研紧凑数值表示（固定位宽整型 / 可变长 varint / 量化浮点）替代裸 `f32`（位置 → fixed-point i32，旋转 → 16bit），多轴状态打包同步（一个脏位覆盖全轴，避免部分更新）。典型位置从 128bit/tick 降到几十 bit/tick。
- **快照增量编码**：服务端对组件做 change detection，只序列化脏组件；以客户端 ack 的 tick 为基线做 delta；**按 archetype 批量序列化** + 浮点量化（§5.5 简单复制）。
- **带宽预算**：自研 token-bucket 发送循环，按优先级排序待发数据在预算内分配（默认目标 512kbps 量级，可配）。
- **zstd 压缩（可选）**：对可靠通道（ReliableOrdered）上的大块数据（空间实体体素快照）压缩；voxelis 的 SVO DAG + 共享 Interner 去重（§6.1）是主要收益来源，zstd 叠加在其上。
- **延迟补偿**：服务器侧保留滚动快照缓冲（按 tick 索引的世界状态），客户端交互带上 client tick，服务器 rewind 到该 tick 做命中判定；`max_ticks` 按 tick 率与目标补偿延迟选取（30tps、500ms → 15，取 16 或 64 富余）；可只快照命中判定需要的组件控制内存。
- **连接诊断**：renet 提供 `NetworkInfo`（RTT / 丢包 / 带宽统计）；bootstarp_net 暴露给 egui HUD 做联调观测。
- **重连**：renet 连接断开后重新握手（netcode 令牌重连）；应用层需自行清理上一会话的陈旧本地实体、锚定状态与影子物理世界，并实现退避重连。

## 11. 传输矩阵

| 场景 | 传输 | 说明 |
|---|---|---|
| 单人（内嵌服务器） | **LoopbackEndpoint**（进程内 mpsc 回环，§5.0） | 单人与多人同协议栈，仅换传输实现（铁律二）；可注入延迟/丢包做本地鲁棒性测试 |
| 多人远端（**默认且唯一**） | **RenetEndpoint**（renet + renet_netcode） | renet 通道层覆盖三等级（ReliableOrdered/ReliableUnordered/Unreliable）；renet_netcode 基于 **netcode.io 协议（UDP）**，自带加密与连接管理。**网络拓扑 = 局域网/可直连（v1 不做 NAT 穿透，无 STUN/ICE/TURN/信令），联机方式为玩家输入服务器地址直连** |

`bootstarp_net` 用 cargo feature 暴露 `local`（LoopbackEndpoint）/ `renet`（RenetEndpoint），二者实现同一**通道端点**抽象（§5.0），协议与游戏逻辑零改动。renet 单一实现即覆盖三个可靠性等级，无需多传输并列。

## 12. Headless 独立服务器

- 基于 `bootstarp_net`（RenetEndpoint server）+ SimWorld（`hecs::World` + `bootstarp_ecs` 的固定 tick 模拟主循环），**不依赖 bootstarp_render**（无窗口/wgpu，bootstarp_ecs 零渲染依赖，`--no-default-features --features server` 裁剪构建）。
- **自驱**：无渲染线程时，模拟线程由固定 tick 主循环自驱（sleep 至下一 tick 或 spin），不依赖帧回调（内嵌场景的模拟线程同构，§8.1）。
- 形态：独立 bin（如 `isleward_server`）或 `examples/dedicated_server.rs`，`cargo run` 即可起权威服。
- 与内嵌服务器**共享同一份服务器模拟系统**（游戏逻辑），仅宿主不同。

## 13. 共享 Protocol 约定与组件归属

- 服务器与客户端共用同一协议定义（消息枚举 / 组件类型 / `tick_interval`），**bincode-next** 强类型序列化，编译期一致。
- **连接握手验证通道**：客户端连接后（renet `ServerEvent::ClientConnected`）、正式收发前，双方交换**通道注册表**（每个通道的 `(ChannelId, 消息类型, 方向, 可靠性)` 清单）；服务端逐项比对——**任一通道 ID（schema 指纹）不一致即说明协议版本不匹配，提示并拒绝连接**（§5.0：类型定义变更 → 指纹变更 → 握手即捕获）。
- `bootstarp_net` 提供协议注册入口与内置组件；游戏 crate 追加注册游戏特定组件与消息。

## 14. 实施路线图

按里程碑推进（每级可独立验证；**M3 是风险最高的里程碑**）：

- **M1 单世界 + 共享移动库**：bootstarp_ecs 单 world（ClientWorld 雏形）+ 固定 tick 模拟主循环 + 初始化回调 + `Before`/`After` 拓扑调度（零内容系统作分隔锚点）+ `Side<S>` 类型级裁剪 + 内置组件；**移动物理抽成共享库**（KCC 纯函数封装）；**清理遗留 `bevy_ecs` 依赖**；把现有回调示例迁移到 ECS 驱动。→ 一个能跑的单机 demo。
- **M2 拆 ClientWorld / RenderWorld + Extract 管线**：RenderWorld + 六阶段管线（Extract/Prepare/Queue/PhaseSort/Render/Cleanup）+ Entity ID 预保留 + `ExtractComponent` derive。并行推进 **voxel_render 重构**（区块粒度网格化 32³/64³ + 边界 halo）。→ 渲染 144Hz、模拟 30Hz 互不阻塞（Extract 同步窗口）。
- **M3 SimWorld + LoopbackEndpoint + 角色同步（风险最高）**：拆 SimWorld + **通道模型**（§5.0：声明注册 S2C/C2S 通道 + 三等级）+ LoopbackEndpoint；玩家移动走完整"上行 → epoch 过滤 → 校验 → 下行转发"回路；**`KinematicCharacterController` 角色控制器 + 锚定系统（`{bodyId, localPos, localRot}`）+ 双坐标模式同步（世界/锚定）+ epoch 协议（ForceMovementPacket 硬重置 + 落后包丢弃）+ L1 校验**；**loopback 注入 100ms 延迟 + 5% 丢包**，联机工况从单机阶段起天天被测试。→ 单机无回归；自己给自己发包。重点观测：①epoch 纠正是否收敛（不应出现位置抖动循环）②击退冲量在丢包下的表现。
- **M4 renet 远端 + 空间实体体素同步 + 物理集成**：RenetEndpoint（局域网直连）；空间实体结构 + 区块粒度 voxelis 存储（共享 Interner）+ voxelis↔voxel_render 适配网格化（按区块）+ 校验和/版本戳 + voxelis 序列化 + zstd 全量快照 + 稀疏差分编辑（服务器发起）+ 版本漂移重发；**逻辑-物理锁步模拟线程** + rapier 权威 world（SimWorld）+ **影子物理世界（客户端 kinematic 镜像）** + 体素 collider 烘焙（合并 box + 增量更新）+ 60Hz 高速率快照插值。→ 两进程联机；100ms 人工延迟下手感可接受。
- **M5 兴趣管理 + Headless + 裁剪与打磨**：实体兴趣管理（分区 + 可见半径，与空间实体兴趣集合统一）+ dedicated server 裁剪构建（无头，`--features server`）+ L2 重模拟校验 + 并发打磨（网络 I/O 线程 / 锁步模拟线程 + rayon / 体素烘焙 worker / 渲染分离按 §17 落地）+ 性能打磨（量化属性 / zstd / 延迟补偿快照 / 带宽优先级按实测引入）。→ 无头服务器运行；带宽随实体数受控。

## 15. 风险与验证策略

- **自研工作量**：renet 提供通道/可靠层/连接管理；tick 同步、角色同步（双坐标/锚定）、服务器校验、插值、**简单复制框架（双缓冲快照/两级兴趣/token-bucket 带宽）**、**复杂复制专用通道（体素校验和差分/装饰/锚定/委托）**、延迟补偿全部自研——这是用「去掉不适配抽象」换「完全掌控」的代价，工作量集中在 bootstarp_net。
- **实现期复核**：
  - hecs 0.11 的 `Entity` 确为 `Copy`（hecs 0.11 满足，以 cargo 编译确认为准）。
  - renet 2.0 确切版本与 API（`ConnectionConfig` 通道配置、`RenetServer`/`RenetClient`、`renet_netcode` 的 `NetcodeServerTransport`/`NetcodeClientTransport`）以 crates.io 为准；netcode 协议加密与令牌机制实现期验证。
  - **bincode-next** 的 Schema Fingerprinting API（指纹类型/计算方式、serde 兼容性）以 crates.io 为准；通道 ID 指纹的稳定性与碰撞风险实现期验证。
- **voxel_render 重构风险**：区块粒度网格化（32³/64³）须验证 greedy 在**区块边界**的正确性——跨区块邻接面剔除与 AO 采样需要 halo 数据，适配层须保证输入覆盖边界外 1 体素。
- **体素编辑延迟**：放置/破坏为"请求-权威-推送"模式，客户端真实生效有 RTT 级延迟；以本地视觉近似（高亮/裂纹）+ 确定性动画掩盖，联调实测可接受度。
- **锁步物理**：逻辑-物理锁步于模拟线程，物理 step 与逻辑结算同 tick；`dt` 必须严格一致（两端同参），否则服务器校验与客户端角色控制系统性漂移。客户端影子物理与服务器 world 的体素 collider 烘焙须用同一份代码与体素数据。
- **锚定正确性**：锚定建立/解除的边界情况（载具被摧毁、乘客走出边缘瞬间、起跳速度继承）须联调验证；`bodyId` 失效（载具消失）时须安全解除锚定。
- **tick 调参**：插值缓冲深度与快照速率需联调实测标定。
- **服务器校验正确性**：角色位置校验的阈值（速度上限/穿墙容差）须实测标定——过严误回弹伤手感，过松放作弊；注入延迟/丢包压测校验与纠正路径。
- **空间实体同步正确性**：差分编辑须严格有序可靠（版本漂移须能被校验和检测并触发全量重发）；voxelis 序列化格式 + zstd 与版本戳语义须服务器/客户端完全一致；全量快照分片与重组需测大包；共享 Interner 的序列化/反序列化须保证跨端去重结果一致（相同体素内容 → 相同 DAG 结构）。
- **voxelis 依赖风险**：voxelis 为较新外部库，**crates.io 发布状态/版本号/API 稳定性实现期须以官方为准**（调研基于 master 分支）；`vtm` feature（VoxModel）是否默认启用、体素粒度参数（`chunk_world_size`/`MaxDepth` → 0.125m 映射）须实现期实测定型。
- **并发正确性**：多线程（§17）下，模拟/网络/体素烘焙/渲染间的 channel 传递须无数据竞争；体素数据归 worker 独占（编辑经消息驱动），跨线程一律不可变快照 + 消息传递，避免共享可变状态。
- **物理一致性**：rapier 非完全确定，但**客户端不预测载具物理**（只做快照插值），角色为运动学控制器（客户端权威 + 服务器校验）——确定性需求仅落在服务器单端模拟与 collider 烘焙代码两端一致上；`dt` 必须严格等于 `tick_interval`（两端同参），否则服务器校验与客户端角色控制系统性漂移。

## 16. 决策记录

| 项 | 拍板 |
|---|---|
| 范围 | 仅输出 DESIGN.md，不写实现 |
| 网络库 | **renet 2.0 + renet_netcode（netcode.io 协议）全自研协议与同步**；**不引入 naia（方案 C）**——naia 的复制/兴趣/带宽设计成熟但：①逐字段复制不适配体素大块数据②只给插值/预测原语不给框架。**借鉴 naia 设计模式（两级兴趣/token-bucket 带宽/量化类型/Historian 延迟补偿/状况注入），用 renet 通道层 + 自研实现**（§5.5/§10） |
| 网络线程（三次决策） | **网络 I/O 线程独立，不做 naia 式包处理与 tick 锁步**：反序列化/序列化/带宽分配/快照写入都在网络线程；简单复制快照经**双缓冲存储直写直读**（不进消息队列），模拟线程只消费已就绪消息、按自身 tick 节奏运行（§5.2/§17） |
| 复制机制（三次决策） | **分简单复制与复杂复制两套机制**（§5.5）：简单复制=通用框架（Transform/Velocity 等高频小字段，量化差分+Unreliable 通道+双缓冲快照+插值）；复杂复制=自研专用通道（体素大块/装饰/锚定/委托，校验和+版本戳+差分+全量重发，ReliableOrdered 通道）——不用同一套逐字段 diff 硬套所有数据 |
| 物理实体同步（四次决策） | **物理实体位姿单独同步**（§5.5 A 专用通道 / §9.5/§9.6）：载具/刚体/可动空间实体的 `Transform`+`Velocity` 不走 30tps 实体快照，单列专用通道——60Hz 高速率快照 + 量化差分 + Unreliable 通道 + token-bucket，接收端双驱动**插值渲染**与**影子物理 kinematic 镜像**（§9.4）；驾驶委托走 grant/revoke（§7）；睡眠刚体降优先级（§9.7） |
| 序列化 | **bincode-next**（serde 兼容，既定选型）；**Schema Fingerprinting 映射 renet u8 通道 ID**（§5.0），类型定义变更即指纹变更；**客户端连接时交换通道注册表验证通道与通道 ID，不一致提示并拒绝连接**（§13）；可靠有序走 renet ReliableOrdered 通道，快照/高频走 Unreliable 通道 |
| 模拟模型（二次转向） | **撤销玩家输入预测**；**客户端权威移动 + 服务器校验 + 锚定**（MC 模式）；**单 tick 流**（30tps，逻辑-物理锁步）+ 快照插值；体素编辑服务器发起 |
| 角色物理（二次转向） | **`KinematicCharacterController` 运动学控制器**（非动力学刚体）；客户端权威移动，服务器校验（速度上限/穿墙/异常回弹） |
| 角色与载具耦合（二次转向） | **锚定系统（`{bodyId, localPos, localRot}` + 坐标空间变换）**，不用物理摩擦；锚定角色同步免费（发局部坐标）；解除锚定继承载具速度 |
| 客户端物理（二次转向） | **影子物理世界**：kinematic 镜像（快照插值驱动）+ 本地 collider + 少量 dynamic 本地镜像体（被推小物体/驾驶载具） |
| crate | `bootstarp` **改名 `bootstarp_render`**（依赖 bootstarp_ecs，承载六阶段渲染管线）；新增 `bootstarp_ecs`（零渲染依赖）+ `bootstarp_net`，net 依赖 ecs 并直接桥接 hecs::World |
| 单人传输 | 进程内 mpsc channel 回环（单人多人为同一协议栈，仅换传输实现） |
| 多人传输 | **renet_netcode（netcode.io 协议，UDP）** 唯一远端传输（renet 通道层覆盖三等级，自带加密与连接管理） |
| 多线程（二次转向） | **逻辑-物理锁步于同一模拟线程 + rayon 系统级并行**（撤销物理线程分离）；网络 I/O 线程**同步驱动 renet**（无 tokio）；体素烘焙 worker；渲染分离（§17） |
| headless 服务器 | 需要，独立 `cargo run`，不依赖 bootstarp_render 渲染 |
| 通用组件 | `bootstarp_net` 内置 `Transform` / `Velocity` / `Anchored` / `ClientControlled` / `Interpolated` |
| 共享 system | 同一份游戏逻辑（**具名结构体** + 端能力泛型 `struct Sys<A: Authority>`）编译进服务器与客户端，泛型/trait **编译期**注入端差异（无运行时 isServer 分支）；服务器权威-only 副作用（掉落/伤害/写库）不经客户端 |
| 系统形式 | **系统 = 具名结构体**（显式实现 `System` trait，**闭包不自动实现 System**）；`System` trait 本身不泛型，端能力泛型放系统类型上（`struct Sys<A: Authority>`，§4.0）；系统身份 = `TypeId`，排序约束 `Before<T>`/`After<T>` 用类型不用字符串；无调度段，语义分隔用零内容系统作锚点 |
| 世界模型 | **稀疏空间实体**：无全局体素地图；世界由独立存储/渲染的空间实体组成，大小同构（空岛/载具不区分）；每实体两套管线 = 0.125m 体素管线 + 对齐 1/8 网格的任意模型装饰管线 |
| 体素存储 | 空间实体体素数据用 **voxelis（SVO DAG）** 存储，所有空间实体共享同一个 `VoxInterner` 跨实体去重；每空间实体一个 VoxModel/VoxTree，体素 0.125m；体素网格化复用 `voxel_render`（不采 voxelis 自带 naive mesh） |
| 空间实体体素数据 | 校验和 + 差分（voxelis 序列化 + zstd 全量快照 + 稀疏编辑集 + 版本漂移全量重发，S2C · ReliableOrdered 通道）；体素网格永不跨网络，两端各自用 voxel_render 本地网格化；同步单元 = 空间实体 |
| 实体兴趣管理 | 自研分区（维度）+ 可见半径；空间实体与实体快照共用同一兴趣集合（§6.5），由自研通道统一实现 |
| 物理 | rapier3d 0.34（Rust 原生，`parallel`+`simd-nightly`）；**服务器权威物理 + 快照插值**；**`dt = tick_interval`（锁步）**；体素 collider 两端各自烘焙不跨网络（合并 box + 增量更新）；**载具/可动空间实体用独立更高速率（默认 60Hz）同步位姿** |
| 文档落盘 | 新建 DESIGN.md；PLAN.md 已完成内容**归档删除**（坐标系约定已迁入 §6.1） |
| ECS 选型 | **确定 hecs**；仓库 `bevy_ecs` 依赖为**遗留问题**，实现期清理 |
| voxel_render | **重构为纯体素纯贪婪网格化库**；网格化与体素编辑最小单位 = **区块 32³（voxelis 深度 5）**，开发期可切 64³（深度 6）；**网格化按区块进行**，空间实体 = 区块 mesh 集合 |
| 体素编辑 | **由权威服务器发起**：客户端不本地改体素，只上送放置/破坏请求；服务器校验后经差分/区块全量推送客户端 |
| NAT | **不做** NAT 穿透 / STUN / ICE / 信令；多人 = 局域网/可直连，玩家直连服务器地址 |
| 体素数据归属 | **模拟线程不持有体素数据**，只持烘焙后的 collider 集合；VoxModel（含 Interner）存于体素烘焙模块，编辑经消息驱动 |
| collider 烘焙 | **合并 box（同质区域合并）+ 增量更新**（编辑只更新受影响区块） |
| 装饰资产 | v1 = **客户端本地资产 id 约定**（两端已加载同一模型文件）；资产传输列为后续 |
| 空间实体嵌套 | **支持**；父子空间实体用 **rapier 关节绑定**（物理传播运动）；子实体独立存储/同步，随父实体同进同出兴趣集合 |
| 反作弊 | v1 信任模型 = **可信玩家**；客户端权威移动由服务器校验兜底（§8.4），不做专门反作弊 |
| 待定项 | 可靠通道队头阻塞 / 单人拓扑细节 → 见 §18 |
| TODO | 断线重连服务器侧 / 网格化积压合并 / 存档持久化 → 见 §18 |
| 世界分层（三次转向） | **SimWorld / ClientWorld / RenderWorld 三世界**：SimWorld 服务端权威模拟、ClientWorld 本地玩家权威 + 表现、RenderWorld 渲染快照；数据流严格单向 `SimWorld→(S2C 通道)→ClientWorld→(Extract)→RenderWorld`，反向仅移动上行/交互上行两窄通道（C2S） |
| 三铁律（三次转向） | **①世界之间只许消息不许共享内存**（channel + Extract 拷贝，无 `Arc<Mutex>` 游戏状态）**②单机不抄近路**（loopback 走完整 C/S 代码路径，不为单机开后门）**③权威归属显式声明**（`#[replicate(authority = ...)]`，复制方向宏生成、游戏代码不可绕过） |
| 传输抽象（三次转向） | **通道模型**：声明并注册通道（`register_channel::<M>(dir, reliability)`），消息类型经泛型编译期约束；三等级 **ReliableOrdered / ReliableUnordered / Unreliable**（renet 原生）× 方向 **S2C / C2S**；端点 API = `send::<M>`/`recv::<M>`；`LoopbackEndpoint`（mpsc 回环，单人/房主）+ `RenetEndpoint`（renet，多人），cargo feature `local`/`renet` 切换；**bincode-next 指纹 → renet u8 通道 ID** |
| 渲染管线（三次转向） | **RenderWorld 六阶段管线**（Extract/Prepare/Queue/PhaseSort/Render/Cleanup，借鉴 Bevy pipelined rendering）；**Extract 每帧同步窗口**（逻辑/渲染两 world 停住交接，帧率由较慢侧决定，双缓冲流水线）；Entity ID 预保留；宿主 = **bootstarp_render**（依赖 bootstarp_ecs） |
| 权威交接（三次转向） | **epoch 状态纪元协议**：`PlayerMovePacket{seq, base_epoch, ...}` / `ForceMovementPacket{epoch, pos, vel}`；收到修正**硬重置** + 更新 base_epoch；服务器对落后 epoch 包直接丢弃；击退 = vel 冲量走同通道（**撤销平滑 snap 纠正**） |
| 反作弊校验（三次转向） | **L1 合理性检查**（位移 ≤ 最大速度×间隔 + 容差、飞行特征、穿墙、突变）第一天就上；**L2 服务端重模拟抽查**（共享移动库，偏差超阈则 ForceMovement 纠正）结构按 L2 设计；L3 全服务端权威留退路但明确不走 |
| 实体 ID 映射（三次转向） | **NetId(u32)**：SimWorld 分配，ClientWorld 维护 `NetId → Entity` 映射表，RenderWorld 复用 ClientWorld ID 空间（预保留）；跨世界引用一律 NetId |
| 共享移动库（三次转向） | 移动物理 = **共享纯函数库**（KCC 封装，无全局状态无 ECS 依赖），客户端控制器与服务端 L2 校验器各自调用；两端同参 `dt = tick_interval`，浮点行为一致（避免 fast-math 类编译选项） |

## 17. 并发模型（多线程）

游戏强调多线程，各职责分离到独立线程，用 channel 解耦，避免共享可变状态。**逻辑与物理锁步于同一模拟线程**（二次转向：撤销物理线程分离），系统级并行用 **rayon**。

```mermaid
graph TD
    subgraph 玩家进程
        RW["RenderWorld 线程<br/>bootstarp_render wgpu/winit<br/>六阶段管线 + 输入收集"]
        CW["ClientWorld 模拟线程<br/>逻辑+物理锁步 30tps<br/>角色控制器/锚定/插值<br/>影子物理 world（只持 collider）"]
        CN["客户端网络 I/O 线程<br/>同步驱动 renet"]
        MW["体素烘焙/网格化 worker<br/>持有 VoxModel + Interner<br/>rayon 池"]
        SW["SimWorld 模拟线程<br/>逻辑+物理锁步 30tps<br/>权威模拟 + rapier step<br/>（只持 collider）"]
        SN["服务器网络 I/O 线程<br/>同步驱动 renet"]
        CW <-->|"通道（Channel）<br/>S2C/C2S + 三等级"| SW
        CW -->|"Extract 每帧同步窗口<br/>（唯一同步点）"| RW
        CW <-->|mpsc| CN
        CW -->|体素编辑请求| MW
        MW -->|网格| RW
        MW -->|collider 增量| CW
        MW -->|差分/全量字节| CN
        CN -.->|多人: renet| SN
    end
```

### 17.1 线程职责

| 线程 | 职责 | 关键约束 |
|---|---|---|
| **RenderWorld 线程** | bootstarp_render 帧循环、wgpu 渲染、egui、**winit 输入收集**；每帧与 ClientWorld 做 **Extract 同步窗口**（§4.1）后独立跑 Prepare/Queue/PhaseSort/Render | 只读 Extract 拷入的 RenderWorld；输入事件转发至客户端模拟线程；Extract 期间与 ClientWorld 停住交接，其余时间不阻塞模拟 |
| **模拟线程（客户端/服务器各一）** | hecs ECS、**单 tick 流**（§8.1）驱动固定 tick 模拟主循环：**逻辑结算 + rapier `pipeline.step()` 锁步**（`dt = tick_interval`）；客户端侧跑角色控制器/锚定/插值/影子物理 world，服务器侧跑权威模拟；产出供 Extract 拷贝的最小数据集 | 每 tick 确定性推进；系统级并行用 **rayon**（`par_iter` 网格化/查询）；与网络/体素烘焙用 channel 解耦；**不持有体素数据**，只持烘焙后的 collider |
| **网络 I/O 线程（每端一）** | 同步驱动 renet（`server/client.update` + `transport.update` + `transport.send_packets`）；**收包反序列化 + 发包序列化 + 带宽分配 + 简单复制快照写入双缓冲**（§5.2） | 不跑游戏逻辑；与模拟线程用 mpsc channel + 双缓冲快照存储解耦（§5.5） |
| **体素烘焙/网格化 worker（rayon 池）** | **持有 VoxModel + 共享 Interner**；应用权威/客户端差分编辑、区块网格化（voxel_render）、collider 烘焙（合并 box + 增量更新） | 拉取式并行；结果回传：网格 → RenderWorld 线程，collider 增量 → 模拟线程，差分/全量字节 → 网络线程 |

### 17.2 跨线程通信原则

- **模拟 ↔ 网络**：消息经 mpsc channel 双向传（收包队列 / 发包队列），网络 I/O 线程把字节**反序列化为消息**后按需分发——**简单复制快照直写双缓冲存储**（§5.5，模拟线程直读，不进消息队列），其余消息入队由模拟线程 drain；反向组包由网络线程**序列化**后经 token-bucket 分配 flush。**renet 同步 API 在独立网络线程驱动，包处理不阻塞模拟**（§5.2）。
- **ClientWorld → RenderWorld（Extract）**：每渲染帧执行一次 **Extract 同步窗口**（§4.1）——两 world 停住，ClientWorld 把渲染需要的最小数据集**纯拷贝**进 RenderWorld（Entity ID 预保留，按 ID 插组件），结束后渲染线程继续 Prepare/Queue/PhaseSort/Render，客户端逻辑立刻开始下一帧（双缓冲流水线，帧率由较慢侧决定）。**这是唯一的跨世界数据拷贝点，渲染侧不再直接读模拟线程状态**（铁律一）。
- **渲染 → 模拟（输入）**：winit 输入事件由 RenderWorld 线程（§17.1）转发至客户端模拟线程消息队列，在 tick 中驱动角色控制器（客户端权威移动，§9.1）。
- **模拟 ↔ 体素烘焙**：体素编辑请求（服务器：权威编辑校验后提交；客户端：应用到达的差分/全量）经 channel 送 worker；worker 回传 网格（→RenderWorld 线程）、collider 增量（→模拟线程）、差分/全量字节（→网络线程）。**体素数据归 worker 侧独占持有，编辑经消息驱动**（模拟线程永远只拿 collider）。
- **锁步物理（二次转向）**：物理 step 与逻辑结算在同一模拟线程的同一 tick 内顺序执行（先逻辑后物理或反之，固定顺序），无跨线程同步；系统级并行（多区块网格化、多实体查询）在模拟线程内用 rayon `par_iter`。
- **服务器/客户端分离**：内嵌服务器独立模拟线程（单人与多人同构）；单人 mpsc 回环时客户端模拟线程直接与服务器模拟线程互通（无 renet 网络 I/O）；远端多人时经各自网络 I/O 线程以 renet 通信。
- **无共享可变状态**：跨线程一律用不可变快照 + 消息传递；rapier world、hecs world、VoxModel 各归其线程/worker 独占。

## 18. Open Questions 与 TODO（2026-08-01 标注）

### 待定

- **可靠通道队头阻塞**：大空间实体全量快照（MB 级）会阻塞同一条 ReliableOrdered 通道上的小消息（编辑差分晚到）。**renet 的 ReliableUnordered 通道天然化解**——大快照走独立 ReliableUnordered 通道（可靠不保序），小消息走 ReliableOrdered 通道；或按空间实体拆通道（编辑/快照同实体串行）。实现期在 local 回环注入延迟实测后定型。
- **单人拓扑细节**：单人 mpsc 回环下 SimWorld 与 ClientWorld 模拟线程的互通管线形态、headless 自驱细节。
- **Extract 流水线细节**：30Hz 模拟与 144Hz 渲染的节流关系（逻辑慢则渲染等、渲染慢则逻辑等）与双缓冲深度按实现实测定型（§4.1）；ClientWorld 的帧节奏表现系统与 Extract 同步窗口的执行时机关系（每渲染帧唤醒时先表现后 Extract，或反之）实现期定型。
- **RenderWorld 实体 ID 预保留实现**：按 ClientWorld ID 空间预保留的 spawn 策略与 extract 按 ID 插组件的具体形态（§4.1）。

### TODO（实现期定）

- **断线重连**：服务器侧会话保留策略（断线玩家的实体保留时长、身份恢复方式、重连后按新玩家还是恢复身份）。
- **网格化积压/合并**：连续编辑时同区块合并为一次网格化（取最新体素态）+ worker 队列上限。
- **存档/持久化**：空间实体集合的存档格式、写入时机、崩溃安全（原子性）。

### 已排定但需联调实测

- **服务器校验阈值**：角色位置校验的速度上限/穿墙容差，过严误回弹伤手感、过松放作弊，联调标定（§8.4）。
- **锚定边界情况**：载具被摧毁、乘客走出边缘瞬间、起跳速度继承的联调验证（§9.2）。
