# Isleward 体素渲染引擎 — 实施计划

> 本文档是项目级持久计划，记录各阶段目标、已拍板决策与实施步骤。
> 触发重构的背景：stb_voxel_render.h（2015 C）受单头文件/零依赖限制，自带大量 `@OPTIMIZE`/`@TODO` 已知缺陷；用 Rust 重写时顺手做掉一批优化。本项目**不受**原版"单头文件、零依赖"约束——能提性能/内存效率的依赖可引入。
> 坐标系沿用 stb：X 右、Y 前、Z 上，Z 轴连续存储。

---

## 总目标

从 stb_voxel_render.h（v0.89）迁移核心网格化算法到纯 Rust 库 `voxel_render`：逐面剔除（非贪心）、32bit 顶点 + 32bit 面数据打包（stb mode 0，32B/quad）、半兰伯特环境光 + AO、双纹理层 + 调色板、crossed_pair 植物。渲染后端 **wgpu + WGSL**；ECS 选型 `hecs`；异步 tokio；序列化 serde + bincode v2。
**明确不含 vheight 顶点高度地形**（Geom 仅保留编号占位）。

---

## Phase 1 — voxel_render v0.1 纯库（✅ 已完成）

保真移植 + 全绿测试基线。`cargo test -p voxel_render` 13 测试通过、`cargo clippy --all-targets -D warnings` 零告警。

- `tables.rs` 全部 C 静态表 const 化移植；`geom.rs`/`encode.rs` 位打包 newtype；`input.rs` 全 Option `VoxelInput`；`mesher.rs` `MeshMaker` 列扫描/剔除/AO/BufferFull 续传；`shader.rs` WGSL 顶点/片元/alpha-only + `combine_fragment` 占位符拼接；`uniforms.rs` BINDINGS 绑定布局 + 默认值访问器。
- 验证：位打包字面展开、共享面剔除、3×3×3 外壳快筛、transp 互遮、slab/slope/crossed_pair、AO `(total+2)>>4` 量化、BufferFull 分段==一次、multi-mesh 分流、WGSL 6 组合 naga 校验。
- v0.1 特性裁剪：solid/transp/slab/slope/crossed_pair/force/knockout + 双纹理 + 调色板 + texlerp + AO；不含 vheight、overlay/ecolor/color2/3、20B/quad 紧凑模式。
- 与 stb 有意偏差（保真清单）：side_texrot 加 `&3` 掩码；block_side_texrot 按 C 原样以 v_off 索引；selector/block_selector 均 `&15`。

---

## Phase 1.5 — voxel_render 窗口期架构重构（✅ 已完成，v0.2）

> 进度：步骤 1-7 全部完成。
> `MeshMaker<C: InputConfig>` 拉取式状态机：`next_quad`/`for_each_quad` 产出值类型
> `Quad`（mesh 索引 + `[u32; 8]`）；推式 `set_buffer`/`make_mesh`/`BufferFull`/
> `alloc_quad`/`cursors` 全套废弃；`bounds()` 改为已生成内容真实 `Aabb`（随 yield 累积）。
> edge clamp 修复（#7）落定片元侧等价方案：两个片元着色器统一 `fract` + 向面中心
> 收缩 `EDGE_CLAMP_EPSILON`(=1/512) + `textureSampleGrad` 显式导数（stb 的顶点侧偏移
> 仅是 @TODO 提议从未实现，位布局已满无法承载）；消边界检查（#12）以安全手法落地
> （列扫描 `windows(3)`、邻居/AO/调色板迭代器化，配套 tex1/tex2 调色板 `& 127` 截断
> 对齐着色器 texscale 查表口径）。
> 18 测试全绿（含分次拉取逐字==一次、bounds 累积、特化端到端、edge clamp 锁定、
> WGSL 6 组合 naga 校验、类型互斥静态断言）、clippy 零告警；非法组合编译期拒绝已反证
> （`BF: Tex2Kind` E0277），trybuild 未引入（类型层互斥已由无 impl 天然保证）。

趁重写窗口期（API 可任意破坏），做窗口期专属优化。

### 范围（已拍板）

- **做**：#1+#2 编译期特化+输入 ADT、#3 拉取式输出、#7 已知缺陷修复、#12/#13后半 消边界检查（安全手法）。
- **排除**：#4 vheight、#5 贪心合并、#6 分层跳过、#8 调色板存储、#9 AoS、#11 压缩（均划给 Phase 2 chunk 数据层，本轮不建 voxel_core）。

### 已拍板决策

| 决策点 | 选择 | 影响 |
|---|---|---|
| 特化机制 | 泛型 trait 配置 `MeshMaker<C: InputConfig>` 单态化 | 每属性组合一份特化码，零运行时分支；API 泛型化 |
| 拉取式输出 | 仅拉取式，废弃推式 set_buffer/make_mesh | 重写 BufferFull/续传测试 |
| 消边界检查 | 安全手法优先，不用 unsafe | 迭代器/chunks_exact/局部重切片；消检不彻底可接受 |
| 验证 | 迁移+扩展现有 13 测试 | 逐字对照断言原样保留 |

### 架构设计

**A. 输入 ADT（#2）+ 编译期特化（#1）**
- 22 个 `Option<&[u8]>` 字段 → 每属性一个枚举：`TexSource`/`GeoSource`/`ColorSource`/`TexlerpSource`/`SideTexrotSource`/`SelectorSource`/`LightingSource`。互斥关系（geometry vs block_geometry 等 7 对）类型层互斥，编译期禁止非法组合。
- `InputConfig` trait 聚合为类型级配置，ZST 标记"启用哪些属性 + 来源粒度"；`MeshMaker<C: InputConfig>` 单态化，未启用属性分支编译期消失。
- 优先级链（per-voxel > per-blocktype统一 > per-blocktype×6面 > 默认）从 if/else 串变为各枚举 `resolve(v_off, bt, face) -> u32` 内联方法。
- 数据载荷（枚举持 `&[u8]`）与配置（ZST）分离；同数据可配不同特化，切片生命周期独立于泛型参数。

**B. 拉取式输出（#3）**
- `next_quad(&mut self) -> Option<Quad>` / `for_each_quad(&mut self, f: impl FnMut(Quad))`，逐面 yield `[u32; 8]`（交错顶点/面字）。
- 废弃 `set_buffer`/`make_mesh`/`alloc_quad`/`ensure_quad_capacity`/`cursors`/BufferFull 续传；游标改为内部迭代状态（cur_x/y/z + 当前块待生成面队列），天然支持续传式拉取。
- multi-mesh：`Quad` 附带 mesh 索引（selector 链结果），调用方分桶，或 `next_quad_for(mesh)` 过滤。
- 收益：消除峰值内存与"整块生成完再拷贝"延迟尖刺；`alloc_quad` 借用冲突随之消失。

**C. 已知缺陷修复（#7）**
- bounds 跨 append 累积：`generated_bounds: Option<Aabb>` 随 yield 增长，`bounds()` 返回已生成内容真实 AABB（修复 stb"只记最后 range"）。
- edge clamp 1.0 边界绕回：顶点着色器 UV 向面中心偏移再取模，片元 texgen 段同步。
- 斜坡光照/AO 按实际顶点采集：vheight 路径，范围外不做。

**D. 消边界检查（#12/#13后半，安全手法）**
- 热循环（列扫描邻居、AO 16 次采集、调色板索引）改迭代器/定长窗口/chunks_exact，让编译器消检；查表索引用编译期已知维度访问。
- 不用 unsafe / get_unchecked；SIMD（u64 位图批测 / std::simd）本轮不做（依赖 chunk 层位图 #8，无 profile 依据）。

### Steps（含依赖）

1. ✅ input.rs 重构：7 属性枚举 + `InputConfig` trait + ZST 标记；提供 `DefaultConfig`（全 Absent 仅 blocktype）与常用组合。*后续全依赖此*
   - 落地形态：粒度 ZST `V`/`B`/`F`/`N` + 组合标记 `VB`/`VF`/`BF`/`VBF`；`InputConfig` 以元组 impl；`DefaultConfig = (V, F, VF, VBF, VBF, V, V, V)`。
   - 语义定版：**配置决定编译期存在的合法粒度集合，数据决定运行时走哪条**；数据缺省按 stb 优先级链回退（v0.1「字段 Option」语义的延续），不报错。类型层真正禁止的是**非法组合**（geometry vs block_geometry、tex1 per-voxel、BF/BF 互斥对同存等）。
2. ✅ mesher.rs 泛型化+拉取重写：`MeshMaker<C: InputConfig>`，`next_quad`/`for_each_quad`；删推式全套；属性读取走 `C::resolve_*`；bounds 累积。*依赖 1*
   - 落地形态：列游标 `(cur_x, cur_y)` 恒为"下一个待扫描列"单一不变量；块内面经 `make_mesh_for_face` 填入 `pending` 小队列（≤10），`next_quad` 先清空队列再推进列游标。
   - `Quad` 值类型产出（`mesh: u8` + `words: [u32; 8]`），消费方零拷贝解包；multi-mesh 由 `Quad::mesh` 分桶，无需预绑定多缓冲。
   - bounds：顶点打包坐标（z>>1 还原 + 全局偏移）随 yield 累积，`bounds() -> Option<Aabb>`。
3. ✅ shader.rs edge clamp 修复：片元侧等价方案（fract+中心收缩 ε+textureSampleGrad
   显式导数），两个片元着色器 texgen 段同步；位布局/顶点着色器不变。*依赖 2*
4. ✅ 消边界检查：列扫描 `windows(3)` 批量邻居检测、块邻居 zip 采集、AO 迭代器 sum、
   vmesh 二维迭代器、tex1/tex2 调色板迭代器 + `& 127` 截断口径。*依赖 2*
5. ✅ uniforms.rs 联动核查：BINDINGS 槽位无变化（edge clamp 仅着色器内 const），已注释记录。
6. ✅ 测试迁移+扩展：13 测试迁到泛型+拉取 API；BufferFull/续传改"分次拉取逐字==一次"；
   保留全部逐字对照；类型互斥静态断言；新增 edge clamp 修复锁定测试。
7. ✅ lib.rs 文档更新：泛型配置/拉取协议/edge clamp/消检口径/缺陷修复清单。

### 关键文件

- `crates/voxel_render/src/input.rs` — 全重写（#1/#2 核心）
- `crates/voxel_render/src/mesher.rs` — 泛型化+拉取重写；bounds 累积；消边界检查
- `crates/voxel_render/src/shader.rs` — edge clamp 修复
- `crates/voxel_render/src/uniforms.rs` — BINDINGS 联动核查
- `crates/voxel_render/src/lib.rs` — 测试迁移+文档；`encode.rs`/`tables.rs`/`geom.rs` 基本不动
- `crates/voxel_render/Cargo.toml` — 评估 `trybuild` dev-dep；运行时仍零依赖

### 验证

1. ✅ `cargo test -p voxel_render` 全绿（18 测试：迁移 13 + 分次拉取逐字==一次 + WGSL 6 组合 naga 校验 + edge clamp 锁定）
2. ✅ `cargo clippy -p voxel_render --all-targets -- -D warnings` 零告警
3. ✅ 逐字回归锁：单块 6 quad 顶点四元组、crossed_pair 法线序列、AO `(total+2)>>4`、位打包字面展开式——原样通过
4. ✅ 非法属性组合编译期拒绝：类型层无 impl 天然 E0277（已反证），trybuild 裁掉
5. ⏳ edge clamp 正确性留待 Phase 2 wgpu 实机渲染验证

### 遗留设计风险

1. **`InputConfig` 形状**：若每属性独立泛型参数会组合爆炸；建议单 trait 聚合 + 关联常量 + 预定义常用 ZST 组合（牺牲一点组合自由度换可用性）。步骤 1 需先定 trait 形状，是最真实的返工风险点。
2. **拉取式与未来并行**：拉取器是单 maker 状态机，跨 chunk 并行 = 每线程一个实例（#15 结构分离已具备），本轮不实现并行但不阻碍。
3. **"分次拉取==一次"**的"分段"含义：不再是换缓冲，而是"拉到一半停下再继续"，产出序列须逐字一致（拉取模型天然保证，测试仅锁定）。

---

## Phase 2 — voxel_core + wgpu demo（后续里程碑，仅记录方向）

> **网格化器融合（已完成，v0.3）**：`MeshMaker` 已删除，功能全部并入
> `GreedyMesher`（greedy 合并为唯一通道）。Solid/Transp/Force 轴对齐面
> 2D 贪心矩形合并；rot=0 斜坡斜面逐条带合并（rot≠0 按全可见实心近似）；
> CrossedPair 逐块产出（不合并）；Knockout 不生面但参与遮挡查表。
> texlerp 属性链已补入 FaceKey（全等才合并）。`Geom::SlabUpper/SlabLower`
> 已删除（编号 4/5 输入按 Empty）。`Quad`/`Aabb`/`MeshError`/`MAX_MESHES`
> 移至 `mesh_types.rs`，crate 根重导出不变。29 测试全绿、clippy 零告警。

1. `voxel_core`：`Chunk<const N>`（SoA 列）、`BlockPalette`、**chunk 数据层优化**（#6 分层跳过/非空计数、#8 调色板存储+实心位图、#9 AoS 热数据、#11 zstd 压缩）；serde derive + bincode v2 编解码单测；hecs 组件 `ChunkPos`/`ChunkData`/`DirtyMesh` 与系统函数原型。
2. `voxel_render_wgpu`：winit 窗口 + wgpu 设备初始化（tokio runtime）、shader module 从 `shader::*_WGSL` 创建、vertex buffer（`&[u32]` bytemuck cast）+ 共享 index buffer 上传、bind group 按 `uniforms::BINDINGS` 建立、texture array 从 `image` 解码 PNG 图集上传、render pass（先单 chunk 后多 chunk frustum culling）、飞行相机。消费 Phase 1.5 的拉取式输出做 staging belt 流式上传。
3. tokio 集成：`tokio::fs` + bincode 异步 chunk 读写；rayon spawn 网格化 → channel 回传（每线程一个 `MeshMaker<C>` 实例）；纹理异步加载。

### 后续依赖建议（v0.2+，现在不引入）

| 用途 | 推荐 crate |
|---|---|
| 渲染 | `wgpu = "24"`（Windows 默认 DX12 后端） |
| 窗口 | `winit = "0.30"` |
| ECS | `hecs = "0.10"` |
| 异步 | `tokio = { version = "1", features = ["fs","rt-multi-thread","sync","net"] }`（设备一次性初始化可备选 `pollster`） |
| 序列化 | `serde = { version="1", features=["derive"] }` + `bincode = "2"`（用 `serde` feature + `bincode::serde::encode_to_vec` + `config::standard()` 定版） |
| 数学 | `glam = "0.29"` |
| 并行网格化 | `rayon = "1"` |
| 纹理图集解码 | `image = "0.25"` |
| 切片 cast | `bytemuck`（`&[u32]→&[u8]` 供 `queue.write_buffer`） |
| 噪声地形 | `noise = "0.9"`（v0.3） |
| chunk 压缩 | `lz4_flex` 或 `zstd` |
| 日志 | `tracing` + `tracing-subscriber` |

**明确不需要**：`raylib-rs`（已弃后端）、`nalgebra`（glam 足够）、`bevy_ecs`（已选 hecs）。

---

## 全局约束

- **voxel_render 分层铁律**：不依赖 hecs/tokio/wgpu/serde——纯数据输入、拉取式产出；WGSL 仅以字符串常量导出，crate 不编译不使用。上层 `voxel_render_wgpu` 负责 pipeline/上传/绑定。
- **naga 仅 dev-dependency**（`features = ["wgsl-in"]`），运行时零依赖承诺不变。
- **位布局/查表/WGSL 解包常数是 shader 与 Rust 的硬契约**，任何改动需同步两侧。
- 坐标系：X 右、Y 前、Z 上；3D 数组 Z 连续存储；x/y ≤ 127，z ≤ 255（z 半格精度，内部 <<1）。
- AGENTS.md 铁律：中文输出；每步行动前先声明；不静默简化/掩盖问题；外部依赖三方验证。
