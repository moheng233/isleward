# STATUS — 项目状态与后续计划

> **更新：2026-12-12。** [正式渲染架构与验收目标](<RENDERING.md>) · [游戏架构、逻辑权威与渲染边界](<DESIGN.md>)。

## 下一步：GPU Scene（2026-12-12 计划，尚未实施）

[架构、数据契约与验收顺序](GPU_SCENE.md) · 当前工作区使用 wgpu/Naga 31.0.1，默认渲染为 MeshCell。旧实验程序与数据已移除，不能据此视为通过产品验收。下表为研发计划，不代表完成。

| 顺序 | 下一项交付 |
|---|---|
| **GS0 先做** | 冻结资产/实例/页与输出契约；对照空场 0/1/100 次派发及绑定、混色面积、簇和在途峰值。 |
| GS1–GS2 | 全局表面池、共享实例与稀疏混色页；精确失效、持久簇、复用 scratch，验证同代发布和整笔回滚。 |
| GS3 | 全局单次 Resolve、融合着色、紧凑属性三臂等价对照，按完整联合成本判定。 |
| GS4–GS5 | 多视图剔除与实绘三级阴影，误差 LOD、细杆与接缝、多岛流式压力。 |
| GS6 | 双目标卡完整游戏负载与人工视觉验收。 |

## M2 与 GS 共用基础件

已从清理前代码中分离[页池、材质摘要、增量脏区和同级切分](GPU_SCENE.md#m2-可复用边界)，并保留 [GPU 邻域装配与 Chunk8 网格编译](GPU_SCENE.md#gpu-网格编译的复用方式)。编译器可独立生成几何，尚未接到全局页表、场景发布和默认 MeshCell 路径。GS0 仍是下一步，M2 整组根表切换与时域仍未验收。

## 当前入口

- [演示宿主](src/demo_host.rs)与[运行入口](examples/d1_demo.rs)：`cargo run --release --example d1_demo`。
- [体素存储](crates/voxel/README.md)：32³ 区块与不可变版本。
- [渲染模块](crates/voxel_render/src/gpu/scene.rs)：网格驻留、上传和回收。
- 质量检查：`cargo fmt --all --check`、`cargo clippy --locked --workspace --all-targets --all-features -- -D warnings`。
