# Isleward 文档

从[原生游戏内核与玩家创造](GAME_CORE.md)开始：游戏构建时确定机制和类型，配置改变时编译玩家的结构、网络与控制图，模拟时按实际工况和输入结算。再读[游戏设计总纲](DESIGN.md)中的[四域与两个运行世界](DESIGN.md#logic-domains)、[权威刻](DESIGN.md#logic-tick)和[模块边界](DESIGN.md#modules)。实现现状与设计目标分开记录，见[项目状态](../STATUS.md)和[原生化路线](../STATUS.md#native-roadmap)。

## 世界与玩法

- [世界观与叙事](LORE.md)：空间域、[术、式与灵构](LORE.md#linggou)、母域四纪元、[共鸣与公共算力](LORE.md#resonance)、[灵饰](LORE.md#charms)、跃迁和[灾后开局](LORE.md#first-repair)。
- [灵能场、供能网络与灵晶采运](ENERGY.md)：[汲取与交接](ENERGY.md#field)、[个人灵势与补能](ENERGY.md#personal-energy)、[高低压场态](ENERGY.md#pressure)、[发生器与中继](ENERGY.md#network)、[整矿开采](ENERGY.md#extraction)、[定着场](ENERGY.md#anchoring)和[牵引阵列自动码垛](ENERGY.md#stacking)。
- [玩家术式、锁定与造物](SPELLS.md)：[逐术构筑与解锁](SPELLS.md#personal-work)、[强化灵构拼装](SPELLS.md#linggou-layout)、[开局复运与修复](SPELLS.md#restart)、[纳物佩与护身佩](SPELLS.md#field-gear)、[破盾与紧急脱离](SPELLS.md#player-shield)、[载体与通道](SPELLS.md#carriers)、[控制图编译与实例执行](SPELLS.md#program-plan)、[空间与目标锁定](SPELLS.md#locks)、[灵能形成与物质构造](SPELLS.md#constructs)、[蓝图部署和锁定交接](SPELLS.md#deployment)。
- [工业生产与自动化](INDUSTRY.md)：工况加工、序列装配、[原料储罐与制品库存](INDUSTRY.md#storage)、[纳物佩与工位](INDUSTRY.md#portable-storage)、图形化控制与生产蓝图。
- [工业科研与科技树](TECHNOLOGY.md)：制造工艺、科研包、探索、工程挑战和[开局可达性验收](TECHNOLOGY.md#reachability)。

## 数据与模拟

- [游戏内核](GAME_CORE.md#layers)：[三个计算时机与增量失效](GAME_CORE.md#incremental)、[原生能力契约](GAME_CORE.md#contracts)、[稀疏调度](GAME_CORE.md#execution)、[请求与事实](GAME_CORE.md#messages)、[徒手与机载解构](GAME_CORE.md#work)、[六种能力对照](GAME_CORE.md#contract-cases)。
- [定义、实体与能力](CONTENT.md)：[只读规格](CONTENT.md#definitions)、[公开能力与内部身份](CONTENT.md#component-identity)、[专用存储](CONTENT.md#part-ecs)、[Status 与 Modifier](CONTENT.md#status)、[存档与联机](CONTENT.md#compatibility)。
- 贯穿示例：[剑气斩杀](CONTENT.md#attack) · [砍树与恢复](CONTENT.md#tree-lifecycle) · [物流交接](INDUSTRY.md#transfer-request) · [箱子 UI 与光标库存](INDUSTRY.md#cursor) · [火蛇与导弹共用追踪程序](SPELLS.md#guidance)。
- [专用物理目标](PHYSICS.md#physics-goals) · [实施顺序与当前基线](../STATUS.md#physics-roadmap) · [对象与运动归属](PHYSICS.md#motion-ownership) · [重力舱与参考系](PHYSICS.md#spaces) · [整船载荷与补偿](PHYSICS.md#load) · [稳定与休眠](PHYSICS.md#stability) · [多人权威边界](DESIGN.md#physics-replication)。
- [工坊断梁回放 P4](../STATUS.md#physics-p4) · [结构拆分](PHYSICS.md#structure-split) · [玩家与支撑](PHYSICS.md#character) · [双箱落船](PHYSICS.md#two-boxes) · [机构反作用](PHYSICS.md#root-feedback) · [碰撞组与即时响应](PHYSICS.md#contact-routing) · [并行边界](PHYSICS.md#parallel) · [玩法验收](PHYSICS.md#verification) · [待验证的设计选择](PHYSICS.md#open-questions)。
- [物理正确性测试套件开发计划](PHYSICS_VALIDATION.md)：[新会话起点](PHYSICS_VALIDATION.md#start)、[长接触链与远碰隔离反例](PHYSICS_VALIDATION.md#repro)、[判据与预算](PHYSICS_VALIDATION.md#checks)、[PVS0–PVS8](PHYSICS_VALIDATION.md#roadmap)和[分档验收](PHYSICS_VALIDATION.md#execution)。
- [分层相对运动宽相](BROAD_PHASE.md)：[局部双树](BROAD_PHASE.md#bp1)、[世界运动索引与场景查询](BROAD_PHASE.md#bp2)、[共同时间窗](BROAD_PHASE.md#later)、[负载与验收](BROAD_PHASE.md#validation)。
- [体素存储架构](VOXEL.md)：32³ 区块、不可变快照与模型层；另见 [voxel 模块入口](../crates/voxel/README.md)。

## 渲染与测量

- [渲染架构与验收](RENDERING.md)：[渲染域与原生表现绑定](RENDERING.md#render-domain)、画面目标、正确性和性能指标。
- [GPU Scene](GPU_SCENE.md)：场景表示、增量编译与 GS0–GS6 验证路线。
- [Tracy 采集](TRACY.md)：CPU 与 GPU 性能采集方法。
- [复测入口](../STATUS.md#workshop)：工坊交互回归与独立离屏基准；另见[拟增的无图形逻辑基准](../STATUS.md#logic-bench)和 [voxel_render 计划](../crates/voxel_render/PLAN.md)。

## 历史方案

[内容 DSL](DSL.md)与[类型及绑定判例](DSL_TYPES.md)保留作[首树原型](../STATUS.md#first-tree)的迁移参考，不再是开发路线。**玩家图形化术式仍是正式玩法**，使用固定节点和经授权的载体端口，不依赖这门内容语言。
