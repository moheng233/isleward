# Isleward 文档

从[游戏设计总纲](DESIGN.md)了解世界、配置域与模拟域、权威结算和模块边界。已实现的功能与下一步工作见[项目状态](../STATUS.md)。

## 世界与玩法

- [世界观与叙事](LORE.md)：空间域、灵能、跃迁与文明背景。
- [工业生产与自动化](INDUSTRY.md)：工况加工、序列装配、图形化控制与生产蓝图。
- [工业科研与科技树](TECHNOLOGY.md)：制造工艺、科研包、探索与工程挑战。

## 数据与模拟

- [内容包、部件与 ECS](CONTENT.md)：内容身份、组合式能力及定义、实体与表现的分工。
- [专用物理](PHYSICS.md)：重力基座、机械传动、实时碰撞与并行求解。
- [体素存储架构](VOXEL.md)：32³ 区块、不可变快照与模型层；另见 [voxel 模块入口](../crates/voxel/README.md)。

## 渲染与测量

- [渲染架构与验收](RENDERING.md)：画面目标、正确性和性能指标。
- [GPU Scene](GPU_SCENE.md)：场景表示、增量编译与 GS0–GS6 验证路线。
- [Tracy 采集](TRACY.md)：CPU 与 GPU 性能采集方法。

计划和状态文件保留在工作位置：[项目状态与路线图](../STATUS.md) · [voxel_render 计划](../crates/voxel_render/PLAN.md)。
