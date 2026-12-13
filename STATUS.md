# STATUS — 项目状态与后续计划

> **更新：2026-12-13。** [正式渲染架构与验收目标](<RENDERING.md>) · [游戏架构、逻辑权威与渲染边界](<DESIGN.md>)。

[空间域与工业家园](DESIGN.md#domain-rules)、[工程设计与自动化](DESIGN.md#industrial-play)为玩法设计，尚未实现。星图边是高维通路；GS 跨岛飞行是域内负载。跃迁另验「源域 → 空的独立跃迁域 → 目标域」两次切换、随船资产复用、船内活动与历史失效，不构造域间连续地图。跨域遥测、控制及视频按需订阅，不改变玩家角色的实际归属。

## 下一步：GS0 虚空工业船坞（2026-12-13）

> **把复杂度用在玩家能够创造的世界规模上，而不是用在玩家根本不会注意到的光学/物理细节上。**

[正式渲染规范](RENDERING.md)已改为规模优先的工业卡通路线；[GS0–GS6 实施与验收](GPU_SCENE.md#gs-roadmap)是后续唯一研发顺序。当前 wgpu/Naga 31.0.1，默认仍为 MeshCell。以下是计划，不是已完成的产品能力。旧实验退役不代表通过验收。

**后续设计评审模板（全项目）**：① 哪个玩家操作或可建造规模受益？② 必须保持哪些可观察结果，最简单的对照是什么？③ 在相同内容、画质和玩法规则下，如何验证收益与代价（帧时/逻辑刻尾延迟、峰值内存、维护成本）？④ 哪种结果会让我们撤回方案？例如，省去逐齿碰撞可以评估，但不能让过载的机械无条件运转；取消玻璃折射可以接受，但不能让驾驶员看不清航标。

| 阶段 | 交付与判定 |
|---|---|
| **GS0 先做** | 从 D1 建立可长期复跑的虚空工业船坞；冻结镜头、输出和成本基线，普查真实资产、[局部调色板](GPU_SCENE.md#palette-contract)、合并率与端点稀疏度。 |
| GS1 | 全局资源池、按域隔离的实例和运动组；验证共享率降至零及单体分叉。 |
| GS2 | GPU-only 增量编译、持久几何与[统一整数坐标 + 相机局部重定位](RENDERING.md#integer-projection)（暂不做 T 接点切分）；利用[多帧编辑窗口](DESIGN.md#edit-transition)并行准备体素、装饰与破坏结果，GPU Gate 整组切换、异步确认和安全回收。 |
| GS3 | 层级可见性、绘制包和真实 UV；优先紧凑 G-Buffer，按同终点比较 A/B/C/D。 |
| GS4 | 可读性基础光、方向阴影、低分辨率白色照明、彩色自发光、无色玻璃、灵能虚空与后处理。 |
| GS5 | 装饰、打印、工程与远程视图、流体和特效、LOD、流式与跃迁。 |
| GS6 | 完整工业负载双卡验收；增强效果按可见收益与规模成本决定，不以实现技术清单为目标。 |

## M2 与 GS 共用基础件

已从清理前代码中分离[页池、材质摘要、增量脏区和同级切分](GPU_SCENE.md#m2-可复用边界)，并保留 [GPU 邻域装配与 Chunk8 网格编译](GPU_SCENE.md#gpu-网格编译的复用方式)。同级切分仅作 CPU 参考，实景确认 T 接缝明显影响视觉后再评估。编译器可独立生成几何，尚未接到全局页表、场景发布和默认 MeshCell 路径。GS0 仍是下一步，旧 M2 的整组发布与时域要求转入 GS，尚未验收。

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
| P1 · GS2 / GS3 | `61a03a9` | `crates/voxel_render/src/gpu/e2_resolve/compact.wgsl:139–248`、`crates/voxel_render/src/gpu/e2_resolve/sparse.wgsl:45–127` | `count → prefix → emit` 保序压紧、溢出时阻止绘制。迁移到可见簇；当前不生成切分例外，不复刻逐帧窄条和双实体编号。 |
| P2 · 查询域 | `1b51fae` | `crates/voxel_render/src/gpu/tree64_pool/query.wgsl:18–79` · `rank`、`node16_at`、`symbol_from_node16` | 双 `u32` 掩码、秩查询、均质内联；不复制旧绑定布局，缺页不能视为空气。 |
| P2 · 增量上传 | `1b51fae` | `crates/voxel_render/src/gpu/tree64_pool/scatter.wgsl:41–72` · `fits`、`scatter` | 复用派生数据的离散搬运与边界检查；待银行布局确定后接入，不承担场景发布。 |

在仓库根目录查看历史代码，无需切换分支或恢复旧文件：

```sh
git show d9af72e:crates/voxel_render/src/gpu/e2_m1/store.wgsl
git grep -n 'fn publish' d9af72e -- crates/voxel_render/src/gpu/e2_resolve/r5/
git show d9af72e:STATUS.md
```

**对照与反例**：GS0 / GS3 查 `d9af72e:STATUS.md:33–57` 的胜者加权混色普查、同棱与掠射反例、R3 取格回归及 R5 空负载；以 `d9af72e:examples/e2_resolve/r5/perf.rs` 为计时参考，重建 0/1/100 派发对照。GS3 参考 `59b84dc:crates/voxel_render/src/gpu/e2_resolve/r4/resolve_lookup.wgsl` 的摘要判定，但应在均质命中后直接返回，只有混色才重建面内格。

**当前行为对照**（可用 `44e4eb6` 定位）：GS1 查 [整组发布](crates/voxel_render/src/scene/publication.rs#L264)和 [GPU 驻留回归](crates/voxel_render/src/gpu/scene/tests.rs#L276)（另见 [容量不足与复用](crates/voxel_render/src/gpu/scene/tests.rs#L453)）；GS3 / GS5 查 [剔除](crates/voxel_render/src/gpu/cull.rs)和 [距离迟滞](crates/voxel_render/src/gpu/lod.rs)，仅作基线，不代表多视图或误差 LOD 已完成。

## 当前入口

- [演示宿主](src/demo_host.rs)与[运行入口](examples/d1_demo.rs)：`cargo run --release --example d1_demo`。
- [体素存储](crates/voxel/README.md)：32³ 区块与不可变版本。
- [渲染模块](crates/voxel_render/src/gpu/scene.rs)：网格驻留、上传和回收。
- 质量检查：`cargo fmt --all --check`、`cargo clippy --locked --workspace --all-targets --all-features -- -D warnings`。
