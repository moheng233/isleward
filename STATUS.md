# STATUS — 项目状态与后续计划

> **更新：2026-12-13。** [正式渲染架构与验收目标](<RENDERING.md>) · [游戏架构、逻辑权威与渲染边界](<DESIGN.md>)。

[空间域与工业家园](DESIGN.md#domain-rules)、[工程设计与自动化](DESIGN.md#industrial-play)为玩法设计，尚未实现。星图边是高维通路；GS 跨岛飞行是域内负载。跃迁另验「源域 → 空的独立跃迁域 → 目标域」两次切换、随船资产复用、船内活动与历史失效，不构造域间连续地图。跨域遥测、控制及视频按需订阅，不改变玩家角色的实际归属。

## 下一步：GPU Scene（2026-12-12 计划，尚未实施）

[架构、数据契约与验收顺序](GPU_SCENE.md) · 当前工作区使用 wgpu/Naga 31.0.1，默认渲染为 MeshCell。旧实验程序与数据已移除，不能据此视为通过产品验收。下表为研发计划，不代表完成。

| 顺序 | 下一项交付 |
|---|---|
| **GS0 先做** | 冻结资产/实例/页与输出契约，验证[材料与装饰的命名空间 ID、局部调色板和满表升级](GPU_SCENE.md#palette-contract)；按[实际玩法](GPU_SCENE.md#玩法驱动的验收场景)测真实 UV 材质、透明界面、共享率降至零及打印完工切换；对照空场 0/1/100 次派发及绑定、簇和在途峰值。 |
| GS1–GS2 | 单一 GPU 网格编译器、全局表面池和可选共享；按材质合并与混色页对照，精确失效、持久簇、复用 scratch，验证同代发布和整笔回滚。 |
| GS3 | 全局单次 Resolve、融合着色、紧凑属性三臂等价对照，按完整联合成本判定。 |
| GS4–GS5 | 多视图剔除与实绘三级阴影，误差 LOD、细杆与接缝、多岛流式压力。 |
| GS6 | 双目标卡完整游戏负载与人工视觉验收。 |

## M2 与 GS 共用基础件

已从清理前代码中分离[页池、材质摘要、增量脏区和同级切分](GPU_SCENE.md#m2-可复用边界)，并保留 [GPU 邻域装配与 Chunk8 网格编译](GPU_SCENE.md#gpu-网格编译的复用方式)。编译器可独立生成几何，尚未接到全局页表、场景发布和默认 MeshCell 路径。GS0 仍是下一步，M2 整组根表切换与时域仍未验收。

### GS 复用索引：已提取到当前库

以下路径相对于 `crates/voxel_render/src/gpu/scene_shared/`。优先用现有实现，不从历史重复移植。

| 提交 | 阶段 | 文件与入口 |
|---|---|---|
| `339274e` | GS1 / GS3 | `pages.rs`（`PagePool` 预留、回滚、完成票据与历史窗口）；`material.rs`、`material.wgsl`（均质摘要、混色失效） |
| `339274e` | GS2 | `dirty.rs`（`diff_bricks`、`affected`）；`edges/topology.rs`、`edges/geometry.rs`（`replace_chunks`、同级剖分及仅掩码变化的邻块） |
| `44e4eb6` | GS2 | `halo.rs`、`halo.wgsl`（CPU/GPU 装配）；`mesh/mod.rs`、`mesh/mesh.wgsl`（`MeshCompiler::encode`）；`decode.rs`、`mesh_tests.rs`（拓扑解码与真实 GPU 对照） |

### GS 复用索引：仅在 Git 历史中，按需提取

下表路径从仓库根目录起算。提交为该文件在清理前的最后修改版本；行号以清理前统一快照 `d9af72e` 为准。需要同时查看调用方、测试或 wgpu 31 接口时，使用统一快照。**这些不是当前构建入口。**

| 优先级 / 阶段 | 提交 | 历史路径与定位 | 可复用部分与边界 |
|---|---|---|---|
| P0 · GS1 | `c7fbf9e` | `crates/voxel_render/src/gpu/e2_m1/store.wgsl:81–251` · `reserve` | 消费编译目录前校验总数、逐块前缀、范围和前驱；全批通过才动空闲栈。区别于编译器的批内偏移计算。 |
| P0 · GS1 | `c3bd879` | `crates/voxel_render/src/gpu/e2_resolve/r5/protocol.rs:593–721` · `Roster`、`Staged`、`publish`、`accept` | 资产、几何和拓扑世代，单调 epoch、匹配回执。仍须关联真实 GPU 票据；先测双实例共享后单独写时复制，以及拒绝过期回执、失败保旧。不要恢复逐实体像素分类。 |
| P1 · GS2 | `c7fbf9e` | `crates/voxel_render/src/gpu/e2_m1/store.wgsl:253–354` · `quad_bound`、`write_slots` | 按 Chunk8 分方向打包矩形和模板子流；不沿用 Node16 全八块重编和固定链式 MicroBlock。 |
| P1 · GS2 / GS4 | `61a03a9` | `crates/voxel_render/src/gpu/e2_resolve/compact.wgsl:139–248`、`crates/voxel_render/src/gpu/e2_resolve/sparse.wgsl:45–127` | `count → prefix → emit` 保序压紧、溢出时阻止绘制。迁移到可见簇；三角索引编辑时持久化，不复刻逐帧窄条和双实体编号。 |
| P2 · 查询域 | `1b51fae` | `crates/voxel_render/src/gpu/tree64_pool/query.wgsl:18–79` · `rank`、`node16_at`、`symbol_from_node16` | 双 `u32` 掩码、秩查询、均质内联；不复制旧绑定布局，缺页不能视为空气。 |
| P2 · 增量上传 | `1b51fae` | `crates/voxel_render/src/gpu/tree64_pool/scatter.wgsl:41–72` · `fits`、`scatter` | 复用派生数据的离散搬运与边界检查；待银行布局确定后接入，不承担场景发布。 |

在仓库根目录查看历史代码，无需切换分支或恢复旧文件：

```sh
git show d9af72e:crates/voxel_render/src/gpu/e2_m1/store.wgsl
git grep -n 'fn publish' d9af72e -- crates/voxel_render/src/gpu/e2_resolve/r5/
git show d9af72e:STATUS.md
```

**对照与反例**：GS0 / GS3 查 `d9af72e:STATUS.md:33–57` 的胜者加权混色普查、同棱与掠射反例、R3 取格回归及 R5 空负载；以 `d9af72e:examples/e2_resolve/r5/perf.rs` 为计时参考，重建 0/1/100 派发对照。GS3 参考 `59b84dc:crates/voxel_render/src/gpu/e2_resolve/r4/resolve_lookup.wgsl` 的摘要判定，但应在均质命中后直接返回，只有混色才重建面内格。

**当前行为对照**（可用 `44e4eb6` 定位）：GS1 查 [整组发布](crates/voxel_render/src/scene/publication.rs#L264)和 [GPU 驻留回归](crates/voxel_render/src/gpu/scene/tests.rs#L276)（另见 [容量不足与复用](crates/voxel_render/src/gpu/scene/tests.rs#L453)）；GS4 / GS5 查 [剔除](crates/voxel_render/src/gpu/cull.rs)和 [距离迟滞](crates/voxel_render/src/gpu/lod.rs)，仅作基线，不代表多视图或误差 LOD 已完成。

## 当前入口

- [演示宿主](src/demo_host.rs)与[运行入口](examples/d1_demo.rs)：`cargo run --release --example d1_demo`。
- [体素存储](crates/voxel/README.md)：32³ 区块与不可变版本。
- [渲染模块](crates/voxel_render/src/gpu/scene.rs)：网格驻留、上传和回收。
- 质量检查：`cargo fmt --all --check`、`cargo clippy --locked --workspace --all-targets --all-features -- -D warnings`。
