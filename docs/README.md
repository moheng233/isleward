# Isleward 文档

从[游戏设计总纲](DESIGN.md)了解[四域与两个运行世界](DESIGN.md#logic-domains)和[权威刻](DESIGN.md#logic-tick)。要判断一条规则应写在引擎、内容包还是玩家程序里，先看[游戏内核、内容 DSL 与玩家术式](GAME_CORE.md)。已实现的功能与下一步工作见[项目状态](../STATUS.md)。

## 世界与玩法

- [世界观与叙事](LORE.md)：空间域、灵能、跃迁与文明背景。
- [工业生产与自动化](INDUSTRY.md)：工况加工、序列装配、[原料储罐与制品库存](INDUSTRY.md#storage)、图形化控制与生产蓝图。
- [工业科研与科技树](TECHNOLOGY.md)：制造工艺、科研包、探索与工程挑战。

## 数据与模拟

- [游戏内核与内容层](GAME_CORE.md#layers)：[原生能力契约](GAME_CORE.md#contracts)、[施术设备与玩家程序](GAME_CORE.md#spells)、[六种能力对照](GAME_CORE.md#contract-cases)。
- [内容包、实体与能力契约](CONTENT.md)：[文件作用域与导入](CONTENT.md#modules)、[行为组合](CONTENT.md#composition)、[公开能力与内部身份](CONTENT.md#component-identity)、[树的生命周期](CONTENT.md#tree-lifecycle)。
- [内容 DSL 与执行模型](DSL.md)：[实体分侧](DSL.md#sides)、[属性修饰](DSL.md#attributes)、[模式](DSL.md#patterns)、[类型化答复](DSL.md#messages)、[结算边界](DSL.md#host)、[编译产物](DSL.md#compile)与[分期路线](DSL.md#roadmap)。
- [类型与绑定草案](DSL_TYPES.md)：[实体引用与行为签名](DSL_TYPES.md#identities)、[调用前提](DSL_TYPES.md#proofs)、[跨段读数](DSL_TYPES.md#lifetime)及[类型判例](DSL_TYPES.md#cases)。
- 贯穿示例：[剑气斩杀](DSL.md#attack) · [橡树组合与回血](DSL.md#time) · [物流交接](INDUSTRY.md#transfer-request) · [箱子 UI 与光标库存](DSL.md#cursor) · [联动验收](DSL.md#joint-design)。
- [专用物理](PHYSICS.md)：重力基座、机械传动、[碰撞组与即时响应](PHYSICS.md#contact-routing)、并行求解。
- [体素存储架构](VOXEL.md)：32³ 区块、不可变快照与模型层；另见 [voxel 模块入口](../crates/voxel/README.md)。

## 渲染与测量

- [渲染架构与验收](RENDERING.md)：[渲染域与表现计划](RENDERING.md#render-domain)、画面目标、正确性和性能指标。
- [GPU Scene](GPU_SCENE.md)：场景表示、增量编译与 GS0–GS6 验证路线。
- [Tracy 采集](TRACY.md)：CPU 与 GPU 性能采集方法。

计划和状态文件保留在工作位置：[项目状态与路线图](../STATUS.md) · [voxel_render 计划](../crates/voxel_render/PLAN.md)。
