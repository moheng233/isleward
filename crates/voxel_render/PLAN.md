# voxel_render — 正式渲染目标的迁移计划

> **2026-12-10。** 渲染规范以 [RENDERING](<../../RENDERING.md>) 为准；[DESIGN](<../../DESIGN.md>) 定义游戏与逻辑权威边界，[STATUS](<../../STATUS.md>) 记录项目进度及实测。本文说明本模块先交付什么，以及旧网格路径如何作为对照。

<a id="m1-slice"></a>

## M1 首个切片：用 64-Tree 绘出单实体，与 MeshCell 逐像素核对

**状态：首绘已实现，树对独立几何通过；原三方严格门禁未通过。** [GPU 诊断切片](src/gpu/tree64/mod.rs)从有界 Node/Brick Arena 读取数据；代理盒只界定待求交区间，输出实表面深度。本机 M4 / MoltenVK 两次独立冻结回放中，9 视角、33,557 像素的 B/R 均零差；原网格 A0 与 B、R 各有 144 个不同像素，其中有无法同时满足两侧深度阈值的实测反例。[门槛、退出码、原始坐标与原因](../../reports/storage16-tree-m1-20261209/REPORT.md)。以下是原验收要求，并未放宽。

1. **锁定比较输入。** A（CPU MeshCell 参考）和 B（GPU 树前端）使用同一实体的同一份不可变体素快照与材质表版本、同一刚体位姿、相机、Reverse-Z 投影和采样中心。A、B 分开渲染，以独立解析求交结果核对两者。
2. **让 B 独立产生命中。** 建立实体局部 Sector 根，将 64-Tree 节点与 Brick 载荷写入各自有容量上限的 Arena；先用 `4³` 叶覆盖空、均质、混合内容。光栅化 Brick-Proxy，沿盒内有界射线做 DDA，并对非完整方块做解析求交。输出可读回的命中／未命中、命中点 Reverse-Z 深度、实体局部面、MaterialID 及同一坐标系的表面法线。溢出、漏画或不支持的输入须显式报告，不静默换回 A。
3. **逐像素验收。** 对照方块、斜面、内外转角、负坐标和跨 Brick 边界的固定视角，包含近平面切盒、相机在盒内。记录快照标识、设备／后端和视口；先约定平深度与共享边的归属、深度和法线角容差。覆盖、命中面或材质不一致，或命中深度、法线超差，均记为失败，保存差异计数和像素位置。分别记录静态与编辑时的 Node/Brick 字节高水位，不用已有几何页容量代替树的占用。

切片可用单队列、不透明、单实体隔离正确性，但不替代[完整 M1](<../../RENDERING.md#m1>) 的轻量 RDG（瞬态别名及 `--force-single-queue`）、常驻线程与双遍 HZB、保守深度、远景 64-bit `atomicMax`、统一 64-bit V-Buffer 与 Tile 分桶。[M2](<../../RENDERING.md#m2>) 仅有网格整组编辑／驻留机制可复用，尚无树根切换与装饰合流验收；[M3](<../../RENDERING.md#m3>) 尚无主路径验收。两张桌面目标卡的性能均待实测。

**下一轮研发只做[实体内首交 HDDA 的四视图对照](HDDA_EXPERIMENT.md)。** 在同一动态回放上分离遍历方式与逐视图剔除，优先核对已知覆盖差异，再决定是否继续投入无网格主前端。MeshCell 仍为产品默认；此实验不取消上面的 M1 原验收。

## 历史归档：网格基线与 v2 计划

从此至文末保留 D 系列与 v2（Phase A–I）的设计、原始实测和失败记录。**D3 GPU 驻留不是正式 M3；旧 CPU Greedy、G-Buffer、Forward+ 与手工 Pass 是当时实现或设想，均非与正式架构并列的产品路线。** [网格编辑基线](<../../reports/foreground-edit-vulkan-20261208/REPORT.md>) 的 `N+2` 观测和版本／像素校验可用于后续延迟对照，无需先定位该延迟才开始 M1 首切片。

## D3 首步：GPU 驻留与本机 Vulkan（2026-12-08）

当前 [SceneRenderer](src/gpu/scene.rs) 使用[共享几何页](src/gpu/arena.rs)、[预算分片上传](src/gpu/scene/upload.rs)与[按真实完成切换和回收](src/gpu/scene/residency.rs)。17,684 个几何 Cell 在 Apple M4 / MoltenVK 下全部驻留，GPU 改色经过版本和像素双重核验。主路仍是 LOD0、不透明、逐 Cell draw；跨实体拆合事务、整机 VRAM 预算和桌面独显认证不在本轮范围。[本机结果与复跑协议](<../../reports/gpu-residency-vulkan-20261208/REPORT.md>)。

## 第二轮独立最终复验（2026-10-21）

本轮唯一测试/benchmark/docs写者冻结新compiled源码/config与新binary后严格串行复验：Clippy及指定release runtime24/sceneCPU107（scheduler32/kernel8）/public9/root54/GPU1全部通过；GPU1实际Apple M4/Metal64×64，固定build=debug文案以Cargo --release为准。新产物SHA-256 `497e35be38019b94d03273bb97e6435bdda5f8ee2dc9985a1f3f9c446b591235`，不是首轮binary。见 [第二轮自包含报告](<../../reports/acceptance-20261021-recheck/REPORT.md>)。

首轮在Scene512MiB容量阻断的 [失败报告](<../../reports/acceptance-20261021-final/REPORT.md>) 及整目录原样保留。owner随后只在 [input_view](<src/scene/input_view.rs>) 用Arc<ActiveBoundary>代替MeshArtifact持有，page共享且不重复计payload；[staging](<src/scene/publication/staging.rs>) 原artifact循环累计boundary bytes供O(1)预付；[artifact](<src/scene/artifact.rs>) 仅cfgtest辅助。25mesh测试geometry26,259,614B/boundary21,744B/retained69,536B且最后0，不能当大岛估计。本轮未改生产、budget、fixture或Git、未workspacefmt。

真实fixture仍4096×3072×120vox/512×384×15m、岛20,742+4×24=20,838非空block；宿主cell/page/empty既有65,536，通用Scene defaultempty4096。Scene512MiB、scheduler snapshot16MiB/scratch4MiB/result64MiB未变。stationary120ticks smoke exit0但未收敛；stationary/moving/far-origin moving各在41.309197/41.142145/41.186300s首次CPU收敛并稳定2.001049/2.002355/2.011912s，全部exit0；附加unpaced首次28.189930s+稳定2.000218s通过。最终geometry17,684cells不是20,838blocks，发布groups20,838；完整运行终态scheduler/host/runtime工作均0，无周期预算阻断观测，不证明采样间从无backpressure。

五阶段loading/stable/overall p50/p95/p99/max、main wall/worker累计、quota/highwater/blocked/taskterminal、stdout/stderr/time与RSS/footprint分列表见 [新报告](<../../reports/acceptance-20261021-recheck/REPORT.md>)；全系统ps核验受限、1Hz RSS unavailable，未手动重试绕过。normal COUNT1/epochCOUNT8/Model bytesNone不等于RSS。camera源码/单测证据与runtime not_runtime_verified分开，moving通过不是逐priority轨迹证明。CPU atomic≠D3 GPU upload/active；Metal≠Vulkan，不宣称GPU大岛性能。

## 首轮统一验收历史（2026-10-21，失败原样保留）

以下为边界轻量化前首轮历史结果，不覆盖上方新源码复验。

冻结源码、严格串行 release 复验：runtime24、scene CPU105（scheduler32/kernel8）、public publication_integrity9、完整根 lib54（Demo46+host6+island/root2），均通过；严格库级 no-deps clippy、release 示例构建、diff check exit0。GPU场景1项真跑 Apple M4/Metal，未 skip，不代表 Vulkan 或 GPU 性能。

真实 fixture4096×3072×120vox / 512×384×15m +4载具，runtime 确认岛20742非空block、总20838。120ticks smoke exit0但未收敛；完整 stationary/60Hz/timeout120/stable2 在 Scene 原512MiB CPU请求容量下 `ResultBytes required537208188 > limit536870912`，120秒仍未收敛、exit1，**最终统一验收不通过**。Scene默认empty4096，但冻结大岛宿主既有cell/page/empty覆盖均65536；本轮全部hard limits未改，未缩小fixture。moving/far-origin/unpaced按语义阻断未执行。

完整五阶段loading/stable/overall表、main wall vs worker累计、首次CPU可见、真peak RSS及最小复现见 [统一验收报告](../../reports/acceptance-20261021-final/REPORT.md)；保留首个 [失败stdout](../../reports/acceptance-20261021-final/converge-stationary.stdout.log) / [time与错误](../../reports/acceptance-20261021-final/converge-stationary.time-stderr.log)。input view owner保守重计属于Scene requested capacity，不是RSS；源ModelVersion normal COUNT1/epoch COUNT8 bytes=None不是字节硬界。`extract`是blocking compatibility，正常runtime `extract_with_camera`走BG；同config旧frozen revision单调发布合同不变。moving排序仅源码/单测证据，未获runtime验收；headless无GPU，tick不是GPU帧，D3 upload/active协议未完成。

[本轮逐处机械lint修正](../../reports/acceptance-20261021-final/MECHANICAL_CHANGES.md)与[冻结指纹](../../reports/acceptance-20261021-final/source-freeze.json)完整记录；没有语义重写、自动扩额或依赖新增。

## 历史重构快照（2026-10-20，未运行集成验收）

以下“本轮”“当前”“待测”均指2026-10-20的历史文档快照，不覆盖上方2026-10-21结果。

本轮只修正文档，不构建、不测试、不修改代码或 Git 提交。基于 `fix/voxel-demo-scheduling` / `c120cc7` 的多个成员仍在并行实现；下列源码接口是实现中状态，不是发布或测量结论。

- 当前 [岛屿生成器](../../src/demo/island.rs) 是 **4096×3072×120 格 / 512×384×15 m、4 载具**；旧 512×384×120 格 / 64×48×15 m 场景及 360 Cell、builds=13、120 帧 494 任务完成、首次允许阻塞均只属于旧小岛夹具。用户 20,742 非空 block 仍待独立大岛运行确认，不能写成实测。
- [输入模块](src/scene/input.rs) 已有七 slot 冻结及 slot/Chunk 保守持有计量；[调度器](src/scene/scheduler.rs) 已有后台 prepare/localize/plan 和完成通知推进。旧主线程固定数组复制、同步计划或必须逐帧续派发描述是历史快照，当前行为和开销待集成后测量。
- [产物模块](src/scene/artifact.rs) 已出现 Uniform/Runs/dense 精确中心/halo 平面；目标是保留反事实接触响应，不是只存哈希或双侧当前 output。Full/Full 与 Air/Air 当前双侧输出同为空，换 Air 邻居后响应不同，不能以 output 相同丢掉中心信息。
- [场景层](src/scene.rs) 当前默认 Cell、页水位、empty Cell 数量限额均为 4096，`LoadingMode` 包含 `Progressive` 和 strict `ClosedGroups`，CPU 请求容量默认 512 MiB；[大岛宿主](../../src/demo.rs) 将 Cell/页水位覆盖为 65,536。新增 empty/模式字段与宿主接入仍需统一核对，不凭旧限额或当前接口存在宣称通过；请求容量不是 allocator/RSS。
- [CPU 发布层](src/scene/publication.rs)、[CellStore](src/scene/publication/store.rs) 和 [配置 staging](src/scene/publication/staging.rs) 正在重构。目标按根 DESIGN §4.3.1：同 config 冻结批次保证完成、总等待从建批计量并分层、新 config 独立 epoch 分批暂存后完整原子切换，双份预算不足旧代不动。strict 超大原子组显式阻塞，不能静默拆分；Progressive 未知邻居策略与 strict 保证必须分开报告。
- **D2.5 不是完全未做**：已有 CPU 冻结组/接收发布双校验和历史局部回归；本轮新存储/压缩/加载模式/staging 待集成。**D3 仍未完成**：CPU publication 不等于整组 GPU 分批上传完成、上传后重验、GPU active 原子切换或真实完成回收。
- [窗口宿主](../../src/demo_host.rs) 初始和逐帧均 Deferred；新 [options](../../src/demo_host/options.rs)、[metrics](../../src/demo_host/metrics.rs)、[headless](../../src/demo_host/headless.rs) 已新增 wall-time 收敛/稳定观察与可选 pacing，仍待集成运行。旧固定 tick 加 yield_now 没有 wall pacing/收敛判据，不是大岛收敛或帧率证据；headless 无 GPU，tick 不是 GPU 帧，RSS 是采样值。
- 当前大岛 **收敛、帧耗时、内存验收尚未完成**。后续稳定代码后统一串行 release 实测，字段与已存在参数的待执行命令见根 STATUS §3.1；不编造参数或数字。Darwin 27/arm64、历史 M4/Metal 仅开发验证，最终产品仅桌面 Vulkan，Vulkan 尚未验收。

以下 D1–D2.5 小节保留各次交付历史，其中“尚未完成”均是当时快照；当前范围以上文和根 STATUS 为准。§1 起的 v2 阶段、GBuffer/自适应跨 Cell 合并/实体 buffer 等只作旧原型材料，不覆盖根 DESIGN 的新契约。

## 旧 v2 背景（历史目标，非当前实现状态）

> 版本：v2（2026-08-09），替代 v1（GPU G0-G6 平面展开/合并路线）。
>
> 目标：把当前“CPU 在 render tile 内直接二维贪婪、GPU 按 tile 直接绘制”的实现，重构为“**CPU 直接矩形生成 + 自适应实体合并 + 全局调度**”的架构：编辑时直接从体素生成矩形 IR，模板实例 CPU 预展开为三角形，GPU 只做 Vertex Pulling 矩形绘制、预展开模板三角形绘制、compute 剔除 + indirect、GBuffer 输出。
>
> 本文保留旧原型的数据结构与迁移背景，不再约束新运行时；本文旧阶段编号不等于根 STATUS 的 D1–D5。

## D1 历史入口（2026-10-19）

- `bootstarp_render::scene` 管理通用场景身份、generation、刚体位姿和边界，不反向依赖 voxel。
- `voxel_render::scene` 提供 `CellCoord`、`GridVertex`、不可变 `ContentRequest`、Cell-local 边界和 CPU 几何仓库，初期 Profile32 与 Brick 一一对应；内容更新暂按实体完整构建，不宣称已实现 D2 有界调度。
- `gpu::scene::SceneRenderer` 按几何句柄持有上传适配和逐 Cell uniform，使用 CPU 实体/Cell 两级剔除、普通 draw。该缓存与所属 RenderWorld 配对，句柄不是跨世界身份。
- 矩形/模板共享实际 144 字节 `DrawUniform`：列主序 view_proj、camera_pos、local_to_world；旧未使用的 `EntityTransformUniform` 已删除。模板顶点的 material 字段为完整 u16 键索引，GPU 零扩展为 u32 查表。
- 游戏层 `isleward::demo` 持有模型与绝对模拟时间脚本，`demo_host` 手动提取、构建、绘制。运行 `cargo run -p isleward --example d1_demo`；重放与设备实测记录见根 STATUS §2.4。
- 仍未完成 D2 调度/几何语义、D3 共享页/预算上传/真实完成回收、D4 LOD 和 D5 透明/端到端验收，不将旧阶段原型标为这些阶段完成。

## D2.1 一致输入（2026-10-20）

以下保留 D2.1 原始交付状态；当前 Cell 产物、部分发布和 Demo 接入见 D2.2 节。

- `scene::CellInputBatch::capture` 在受控提取边界只读取 `&VoxelModel`，持有一次捕获的 `Arc<ModelVersion>`；`inputs()` 返回纯 CPU、`Send + Sync` 的只读 `CellBuildInput`，worker 不访问可变模型或 World。
- Cell 类型独立于 Brick，当前边长从 `voxel::BLOCK_SIZE` 派生。LOD0/no-AO 依赖中心与六个面邻居，包括空气邻居；每项内容戳保守使用同一模型 revision，不冒充独立 Brick revision。当前形状/界面数据为编译期不可变表，配置携带形状、几何材质、界面、构建版本、LOD 与合并模式；非 LOD0/非 CanonicalGreedy 明确拒绝。
- 相邻版本按 `ChangeJournal` 的块内 AABB/whole_block 投影完整 Cell；跨多版本仅有块历史时，保守失效中心及六面邻居。历史缺失返回 `Full(HistoryMissing)`，并枚举当前非空 Cell 与调用方传入的全部旧 Cell，包含已经删除的 Cell。不消费旧扩大 merge-region 或全局键重编码路径。
- `VoxelScene::cell_input_batch` 基于已发布 D1 几何捕获输入；没有 active 时全量，同 revision 配置变更仍全量。D2.2 后的调度器应自行维护每 Cell active/期望基线，直接使用 `capture`，不要把 D1 整实体基线当作完整调度协议。
- 游戏提取使用 `content_request_from_model`。`ContentRequest.cells` 仍为 D1 全量构建列表，`ContentRequest.inputs.cells()` 才是 D2 失效子集；`build_content` 仍整实体同步构建/发布。后续必须定义完整 Cell 产物及空产物后，才能切换部分发布，不能直接用失效子集替换整实体几何。
- D2.4 计量入口：`owned_metadata_bytes()` 只计输入结构与 Vec 请求分配，不含 allocator 开销；`retention()` 用共享快照指针身份去重，真实持有的是整个模型，而非七个 Cell。`measured_retained_bytes=None` 明确表示尚无完整存储分配测量；`estimated_dense_payload_bytes` 仅为非空 Brick 稠密符号负载估算，不含空槽容量、日志、调色板、掩码和 Arc/allocator 开销，也不是上界。不得用它声称硬字节预算；D2.4 须补真实保守计量或有界快照提取，并处理跨版本共享 Chunk 的计量。
- 回归覆盖正负跨界、内部/角点/整块失效、多版本与历史缺失、旧空 Cell 枚举、同版本 halo、捕获后模型变化、generation 和各配置依赖；场景入口校验旧配置与失效 generation。D2.2–D2.5 尚未实施，不宣称边界提交组、持续编辑进展或硬内存有界已通过。

## D2.2 完整产物协议（2026-10-20）

- `scene::MeshArtifact` 为只读纯 CPU 完整 Cell 结果，携带 `ArtifactIdentity`、`CellDependencies`、LOD0、Cell-local 米制边界、矩形/展开模板三角形、规范 Cell 局部键表、`MaterialGroup` 与 `GeometryCluster`。稳定身份是完整 `MergeKey` 值，不是局部 u16 索引；新键只能重编码当前 Cell，不能重编码无关 Cell。完整轴面合并不跨 Cell，D1 的模板完整 u16 索引继续保留。
- Worker 入口 `build_mesh_artifact(&CellBuildInput)`；D2.3 用 `MeshArtifact::from_mesh(input, CellMesh)` 替换旧内核输出，不能修改/裁剪输入身份或省略空产物。入口检查 Cell、规范键表、矩形/索引/属性有效性、局部边界和材质分类；几何差集、绕序/覆盖的独立参考仍由 D2.3 实现。当前每个非空属性组只有一个保守 Cell-bounded 簇；具体空间细分/簇大小尚无实测冻结。
- `BuildConfig.materials: MaterialBuildRules` 按值捕获 `[RenderClass; 256]` 与 `InterfaceRule`；分类或规则改变即使版本标签未变也使输入失效。旧内核只接受全 Opaque + OpaqueShapeCoverage；MaterialBoundaries 与其它类别明确返回 UnsupportedMaterialInterface。D2.3 必须定义接触差集/材质界面的所有权规则后再接入，不把此保留选项当作已实现语义。CPU 产物可完整表达 Opaque/Masked/Blend 分组；旧 GPU 适配只消费 Opaque，其余明确拒绝，不能按不透明绘制。
- `CellArtifactBatch::from_artifacts` 校验恰好覆盖有序失效集合及完整依赖；`build_cell_artifacts` 是同步 worker 便利适配。结果/batch 不保留模型快照；`build_cells`/`accept_cells`/`publish_cells` 接收/发布检查 generation、配置、目标 revision 与提取基线，保留未失效 Cell 的同一 Arc，空产物删除旧 Cell。严格同步适配不等于 D2.5 的兼容旧版本或边界协调器。
- `ContentRequest.cells`、`build_content`、`publish` 保留 D1 全量语义；后者验证产物身份/版本、Cell 唯一性与聚合边界。不得将失效子集走全量发布，否则丢失未变 Cell。Demo 改用 Cell batch 路径，实例身份不随几何替换改变；通用 render 无 voxel 依赖。GPU 仍按实体几何句柄完整上传，不能宣称 D3 局部页/预算完成。
- `ArtifactMemory` 的 payload 根据数组真实长度计算；owned capacity 计结构大小与 Vec 实际容量，结果/batch 可按 Arc 身份去重。它不含 Arc 头、allocator rounding/元数据、瞬态 scratch 或输入快照；measured_allocator_bytes=None，不是物理内存上界。D2.4 仍须补硬预算可用的保守计量，不能把 D2.1 estimate 或 None 当成预算证明。
- 验证：6 项 artifact 回归、18 项 scene/GPU 回归通过；157/2 项库测试、4 项集成测试及所有目标通过。GPU Apple M4/Metal 64×64 debug 验证空产物删除旧像素、矩形/模板覆盖和法线、非 Opaque 上传拒绝。headless 远原点120帧通过。库级严格 no-deps clippy、新文件 rustfmt、diff check 通过；全目标严格 lint 只剩未修改的 bake:665 / gpu::scene:225 测试告警。完整命令/限制见根 STATUS 的 D2.2 记录。

## D2.3 Cell 内核与独立参考（2026-10-20）

本节取代 D2.2 交付记录中的旧内核/CPU 材质拒绝限制，不改写其历史；D2.4–D2.5、D3–D5 仍未完成。

- 新入口 `scene::CellMesher::build(&mut self, &CellBuildInput) -> Result<MeshArtifact, VoxelSceneError>`；`build_mesh_artifact` 为一次性便利入口，`build_cell_artifacts` 在批次内复用一个 mesher。worker 独占 scratch，没有 TLS、可变全局表或可变 World/GPU 访问。产物经 `MeshArtifact::from_mesh` 分组/建簇，与 scratch/输入快照均无借用关系。
- 中心与六面 halo 共读取 38,912 个 Symbol，只来自同一输入快照；34³ 提取空间的棱/角不读取。稠密局部键与 32 行 u32 可见位图驱动 CanonicalGreedy；6 方向各 32 层、192 个唯一有向平面遍历，不再枚举每个 Brick 的重复平面任务。仅完整轴向面参与 Cell 内矩形合并，部分面不跨格/Cell 合并。
- 精确几何消费现有 `SHAPE_FACES` / `SHAPE_TEMPLATES` 派生表；它们由固定形状的解析角点模板在 LazyLock 中构建，不是仓库外离线资产。现有 26 形状的轴面边界只在方形边缘及两条对角线上；以二倍整数角点 `(0,0),(2,0),(2,2),(0,2)` 和中心 `(1,1)` 建立四个互不重叠三角形的精确平面 arrangement。轴面多边形并集用四位集合表示，`A & !B` 是该 arrangement 上的真正多边形差集，直接三角化可见分片，能表达交叉对角半面产生的 1/4 面，不是整格遮挡/boxify/采样近似。三维输出只需精确可表示的 0、1/2、1 坐标。非轴面复用原模板三角形、外向法线和切向 UV；未来形状若引入其它顶点/边界，必须扩展 arrangement 并重跑独立参考，不能直接沿用四位表示。
- `OpaqueShapeCoverage`：Opaque/Opaque 覆盖相消，不因材质不同保留界面。`MaterialBoundaries`：不同 Opaque 材质接触的重叠区域由材质 ID 较小方单侧拥有，同材质相消。两种规则下，Opaque 遮挡 Masked/Blend 重叠，Opaque 自身不被它们无条件遮挡；Masked/Masked、Masked/Blend 因无 alpha 覆盖证明保留双向表面；同材质 Blend 重叠相消，不同 Blend 由较小材质 ID 单侧拥有。未覆盖部分总是保留。分类和规则均取自按值快照；CPU 不再拒绝 Masked/Blend，GPU 在 D5 前仍明确拒绝它们，双向 Masked 表面的绘制/深度策略尚属 D5。
- 稳定完整 `MergeKey` 与 Cell 局部 u16 保持分离；非轴模板的形状变体进入 key，不截断高位。既有 301 键产物测试、未改 Cell 同 Arc/字节、空删除、分组/簇/边界及 GPU 路径全部保留并通过。当前存储单 Brick 最多 32 种 Symbol，因此不能由正常 `ModelEdit` 合法创建 512 种不同 Symbol 的单 Cell；测试保留原 512 种输入并断言第 33 种在存储层 TableFull，另用 512 实例/32 种 Symbol 检查内核复用。没有修改存储、掩盖此限制或声称实测过不可表示的高基数 Cell。
- 独立参考不使用生产掩码计算期望值：按形状编号解析高度场，以测试专用凸多边形半平面裁剪、容斥计算面积，非对角采样点检查覆盖数量，逐三角形求交检查非重叠，几何叉积检查绕序/单位法线；25 个孤立形状另验解析体积与法线内外占据。26×26 形状对穷举六方向及接触双方，并穷举同样形状对的正/负 Cell 跨界；材质三类别、同/异身份、两规则和六方向正/负跨界均覆盖（几何夹具 Full、Ramp、InnerCorner）。邻接表只作额外回归，不是差集权威。
- D2.4 接入：每个 worker 保留一个 `CellMesher`，`stats()` 是最近一次构建的确定性计数；`scratch_memory()` 报结构内联大小及 samples/dense_keys/keys 的实际 Vec capacity × 元素布局。512 实例夹具结果为 samples=38,912、planes=192、contacts=196,608、full_faces=1,024、difference_triangles=2,048、non_axis_triangles=1,024、rectangles=1,024；scratch=222,224 B（inline=2,304、samples=78,608、dense_keys=131,072、keys=10,240）。这是该夹具的真实请求容量，不是峰值/RSS/allocator 上界；输出 Vec、artifact 组装中的三角形排序临时分配、共享 LazyLock 表、Arc 头和整个输入快照另计。`measured_allocator_bytes=None`；尚无硬字节准入、取消或调度队列，不能把该数字当 D2.4 硬预算证明。
- 验证：内核新增 7 项、最终 scene/GPU 25 项通过；四 crate 全目标：bootstarp_render 4、isleward 2、voxel 176（原有 3 项性能测试 ignored）、voxel_render 164，确定性集成 4 项、所有基准测试模式/示例目标通过。GPU 为 Apple M4/Metal、64×64、debug、POLYGON_MODE_LINE。远原点 120 帧 headless 通过，5 实体各 builds=1/pose_updates=120，gpu=not_run。库级严格 no-deps clippy 通过；严格 all-targets 仅剩旧 bake:665、gpu::scene:225 测试 lint；包含依赖的库级严格检查另被旧 slots:60 和通用渲染 wgpu Send 递归深度诊断阻断，均未屏蔽或修改。实际命令见根 STATUS；未测 Vulkan、窗口、性能/物理峰值内存和连续编辑有界调度。

## D2.4 有界调度与真实宿主（2026-10-20）

本节保留 D2.4 原始交付记录；其中 D2.5 未实现、无 desired 总量上限及整批同步宿主的描述已由下方 D2.5 当前入口取代。D3–D5 仍未完成，不改变旧原型或 GPU 缓存所有权。

- `scene::MeshScheduler` 保存按generation/Cell/LOD合并的 `CellDemand` 元数据，不持全模型快照；排队键、在途、固定局部输入、scratch、结果字节和结果槽分别准入。队满保留脏，`BudgetBlocked` 区分单任务绝对超限和临时占用，释放/调预算可恢复。宿主负责撤销不再存在的需求，元数据规模随活Cell，不随编辑次数增长。
- 局部输入 `capture_local/into_local/symbol_at` 是固定34³数组（有效中心/六面38,912 Symbol、棱角不读），同一源版本；78,624 B含Arc计数。先准入才捕获，旧模型快照输入明确不能派入scheduler。保留D2.1旧同步快照入口仅作兼容，局部输入不可调用旧 `snapshot()`。
- `CellBuildPlan` 无堆预扫描给出保守未合并完整面、差集/非轴三角形、原始键计数。scratch和输出reserve一次，worker取消点包含复核预扫描每行、采样行、稠密键处理行、平面、几何验证/分组及无堆heapsort；宿主首次局部捕获/预扫描同步且不可中断，是固定每Cell规模而非毫秒tick预算。内核精确差集、材质规则和独立参考未弱化。worker每任务创建独占mesher，退出释放scratch；不是常驻scratch池。固定共享形状表在scheduler创建时初始化，另属共享运行时成本。
- `SchedulerLimits::default`：8排队、2在途、2份局部输入、4MiB scratch、64MiB结果、4结果槽；每worker另2MiB请求线程栈。预算是请求分配布局，包含输出Vec/组/簇及结果Arc计数，不含allocator/RSS、OS线程开销、共享表、控制元数据和宿主固定提取栈副本。调低limit仅约束新准入，既有所有权自然归还；`measured_allocator_bytes=None`不改。
- 精确默认字节为snapshot157,248、scratch4,194,304、result67,108,864，另每worker请求栈2,097,152；Demo building另67,108,864。queue/inflight按槽而非独立字节准入；desired元数据只有每活Cell合并、没有总Cell数/字节上限，须由宿主撤销生命周期。保守应用几何预算不等于总进程/RSS上界。
- priority是年龄tick加可见奖励32和紧迫度最多31，再按完整稳定键；可控完成测试持续注入可见负载，不可见任务至迟第65次派发完成。连续编辑保留同配置旧在途版本，ack旧结果单调推进，最新目标继续脏，停止后达到最新。取消仅用于撤销/配置不兼容等，不硬编码“必须严格最新”。
- 独立收尾补齐失败重试公平性：先用单槽队列回归复现InvalidInput垄断，再修复捕获/计划/创建失败和worker失败后的年龄重置；保留dirty与failure，失败需求仍可重试。panic/断开测试使用真实线程并验证poll/join后输入/scratch/结果字节及槽均归零。原1字节超限参数保留，另补零queue/inflight/result_slots且准入前不捕获、恢复limit后完成的断言。
- `CompletedCell::artifact`只借用；结果租约跨完成队列/消费侧持有，drop归还，`transfer`明确交接到接收侧预算，不等于物理释放。每任务附 `TaskBuildMetrics` 等待/耗时/三类预留及实际结果容量。完成通道每任务1槽且派发先预留结果，不等待外部容量；panic/断开清理在途和额度，脏需求可重试。dev仅为voxel_render包使用LLVM以支持真实panic展开；Cranelift/LLVM对照用原注入测试证实，不忽略测试，进程abort/OOM不可恢复。
- `CellBatchTarget/from_target` 是不持快照的完整身份/中心+halo依赖描述符，供接收/提交校验。Demo显式schedule/tick，building仓库另64MiB、transfer前按真实容量准入，收齐后沿旧同步整批接收/发布；初始/有限帧排空可重复。结果槽为1仍完成33Cell且额度归零，首次发布前删除也无悬挂需求。通用render与GPU预算不在本节修改范围。
- D2.5接入点：取 `CompletedCell` 后校验生命周期/配置、依赖兼容与版本单调，明确接收预算后ack/transfer；正式发布（包括D3上传后）再次校验，建立冻结批次和最小边界提交组，不把scheduler的元数据合并等同于兼容证明。Demo当前严格同步batch校验仅为适配，不是持续编辑可见进展的最终策略；scheduler已经允许滞后交付，D2.5无需重写派发算法。
- `CellBatchTarget`仅保存entity/revision/config/baseline/有序Cell集合；`from_target`由target revision推导中心+六面依赖并要求完全相等，不能表达兼容的混合revision。`take_ready/acknowledge`不是兼容性证明；`accept_cells/publish_cells`仍严格最新revision及baseline双校验。D2.5须扩展接收描述符与每Cell active/building状态，并在Demo pending/接收/发布处组建受影响共享边界的最小提交组；不能将旧结果重包装为新revision，或超时后强行分组发布。D2.5仍未完成。
- 本轮实际重跑：调度13项通过，后续零槽扩展窄测试通过；最终`cargo test -p voxel_render -p isleward --all-targets`库178/4、确定性集成4项、所有基准测试模式和示例通过。D2.3独立精确几何/材质及Apple M4/Metal参考保持通过。headless远原点120帧33/33且所有构建额度归零；库级严格no-deps clippy通过，全目标严格仅旧bake:665/gpu::scene:225阻断。四新增模块rustfmt与编辑器诊断通过；完整命令/首次复现记录见session交接。无新依赖/agent/commit，未测物理峰值/优化性能/Vulkan/窗口交互/提交组。

## D2.5 CPU 交付入口与背压修复（历史快照，2026-10-20）

- `CellCommitGroup::from_frozen`、`validate_frozen_result` 和 `accept_commit_group/publish_commit_group` 已接真实宿主：同组输入冻结，边界输出与材质所有权决定有向依赖和强连通原子组；接收/发布重验 generation、配置与版本水位。超时只提权，保留旧组。CPU 发布不等于 GPU active，实际上传后重验交接仍待 D3。
- `VoxelScene::cell_input_page` 使用续页游标，每页扫描最多 32 个初始坐标，并扩展必要的跨页邻居；最多同时冻结 512 Cell。页不是提交边界。持续编辑不重启扫描，页面同版本，整轮完成只推进扫描开始时的保守水位，之后再追赶新编辑。配置迁移期间保留旧整轮基线；完成页以轻量水位释放空产物墓碑，逐 Cell 水位继续拒绝旧结果。
- 该交付快照的硬容量：scheduler 默认 desired=4096、queue=8、inflight=2、result_slots=4，几何字节沿 D2.4；宿主 frozen/building 各 64 MiB，页完成水位全局 4096 项，每实体 active 非空 Cell 4096，瞬时空墓碑全局 512。单闭包/原子组超过硬容量要明确阻塞，不拆组或自动提高上限。全模型快照只在受控提取侧短暂持有，worker 仍只拿局部冻结输入；布局计量不是 RSS。
- `MeshScheduler::park_oversized` 将绝对超限但无在途/held 结果的需求交回宿主 pending，保留脏状态和原组等待起点，使有限 desired 槽让给可构建 Cell；硬预算恢复后重试。宿主不再把可恢复预算阻塞当正常帧失败。
- `Demo::update_builds(requests, camera, BuildDeadline)` 是帧入口。ThisFrame 将传入 Cell 的冻结批次提交全局 `Render` 任务组，等待本组后发布，不排空背景；`Demo::apply_edit(entity, source_revision)` 投影局部编辑及必要边界闭包，历史缺失显式返回 `EditHistoryMissing`。前台几何预算独立于背景额度，硬超限不自动转为 Deferred。`Demo::build` 仅为显式离线排空工具。运行时持有共享 `bootstarp_tasks::TaskScheduler`，逻辑/渲染/后台共用 Rayon 池；MeshScheduler 只接收执行句柄，不拥有 worker。全局任务完成会自主续派发，但 Deferred 的领域准入仍每帧最多 2 任务、发布 2 原子组，几何额度释放后自主准入、摄像机距离优先及增量发布尚未完成；D3 上传预算与实际 GPU active 仍待接入。这不是毫秒时限承诺。
- 新增宿主回归：300,000 B scratch/单 desired 槽的大任务不阻塞小任务；零帧配额与本帧必须就绪；513 Cell 固定页/单槽完整构建及删除；34 Cell 跨页接触链及配置切换；65 Cell 连续编辑/历史淘汰期间后续页进展。完整命令与当前限制以根 STATUS 为准，旧小节结果只作历史记录。

## 1. 目标与已冻结决策

### 1.1 目标管线

```text
每个空间实体（hecs Entity，含动态空岛/载具/门）
  ├─ Transform（世界位姿，每帧从 hecs World 查询）
  ├─ VoxelModel（voxel crate，Slab/RegionTable）
  │     └─ ModelVersion + ChangeJournal
  └─ 体素渲染组件（本计划新增）
        ├─ MergeProfile（按实体 AABB 自适应选择 32³/64³/128³/256³）
        ├─ CpuRectCache（区块/平面级矩形缓存，由编辑增量驱动）
        ├─ CpuTemplateMesh（CPU 预展开三角形，随实体变化更新）
        └─ GpuEntityBuffers（矩形/三角形/key 表 buffer，双缓冲 active/building）

全局调度层（本计划新增，手写管理器 + 手动调度）
  ├─ MeshScheduler：接收实体编辑/注册 → 任务队列（优先级/去重/预算）
  │   → 并行工作池执行矩形/模板/LOD 生成 → 产出 CpuRectCache/CpuTemplateMesh
  └─ RenderScheduler：接收 MeshScheduler 产出 → 实体剔除/排序/LOD 选择
      → GPU 缓冲调度/批次合并 → 提交 indirect draw

渲染管线（全局）
  1. RenderScheduler 实体级视锥剔除 → 可见实体列表
  2. 双向反馈：RenderScheduler 把可见性/LOD 需求反馈给 MeshScheduler，指导优先重建
  3. 每实体：区块级 LOD 选择（按相机距离/屏幕面积）
  4. 矩形：Vertex Pulling 解码 → GBuffer
  5. 模板三角形：预展开 VBO/IBO → GBuffer
  6. 延迟光照/后处理
```

### 1.2 决策

以下决策在本轮已经确定，后续实现不得重新引入相反的所有权模型：

1. **跳过 GPU 平面展开/合并**。GPU 不再执行 G0-G6 compute 网格化；合并逻辑全部留在 CPU。
2. **去掉条带中间层与 PlaneGrid 展开**。CPU 编辑时直接从体素生成矩形 IR，不再生成 `CpuStripeCache` 行级条带，不再 `expand_plane` 到 256×256 PlaneGrid。
3. **模板实例 CPU 预展开**。不再上传 `SHAPE_TEMPLATES` 到 GPU 做解析重建；CPU 侧把 `TemplateInstance` 展开为三角形顶点/索引，GPU 直接绘制。
4. **合并 profile 按空间实体大小自适应**。小实体 32³、中型 64³/128³、巨型 256³+多区域，不再全局固定 256³；Profile 上限 256，SurfaceRecord 64 位 ABI 保持不变。
5. **区块级 LOD**。每实体按距离选择 LOD0/LOD1/LOD2，首期实现 LOD0 + LOD1（降采样矩形）。
6. **矩形/模板输出到 GBuffer**。采用延迟渲染；透明材质（Blend）保留前向 pass 或 OIT 扩展。
7. **每空间实体一个渲染单元**。实体级视锥剔除、距离排序、LOD 选择、buffer 提交。
8. **新增全局调度器**。`MeshScheduler`（网格化）与 `RenderScheduler`（渲染）双向反馈，异步网格化；游戏层通过实体注册/注销/编辑通知交互。
9. **调度器为手写管理器，手动调度**。游戏不直接使用 ECS 调度；hecs World 仅作实体/组件存储。`MeshScheduler`/`RenderScheduler` 是普通管理器结构体，由游戏层手动调用其 `tick`/`begin_frame`/`end_frame` 等方法驱动；每实体渲染状态用 hecs 组件承载。bootstarp_ecs 后续重构时调度器不受影响。
10. **继续使用工作区 `voxel` crate**。废弃 voxelis 迁移计划；渲染层接口保持与 `voxel::ModelVersion`/`ChangeJournal` 对齐。
11. **空岛动态性**。空岛不是静态的，也是可移动/旋转的空间实体；渲染管线与载具同构处理。
12. **旧代优先可见**。已有区域重建时继续绘制旧 active generation；首次流入区域先绘制占位 LOD，数据就绪后异步升级。
13. **网络同步边界**。游戏层完成体素数据同步/差分应用后调用 `register_entity`/`notify_edit`；渲染管线不直接感知网络。
14. **装饰管线预留**。在 `entity_renderer` 中预留装饰组件字段与渲染钩子，当前版本只渲染体素。
15. **超小型实体实例化**。仅数个体素的实体合并到全局小实体池，用实例化渲染共享矩形数据，减少独立 buffer 开销。

### 1.3 不属于本计划的内容

- 网络协议、体素差分格式和空间实体兴趣管理（`bootstarp_net` 负责）。
- 碰撞求解器本身。碰撞可读取 `voxel` 中的 CPU 表面 IR。
- 装饰管线的具体实现（仅预留接口）。
- 完整 OIT、复杂透明排序算法和级联阴影算法。
- 整个 `bootstarp_render` ECS 六阶段框架的重写。调度器为手写管理器，不依赖 bootstarp_ecs 的 system 调度（bootstarp_ecs 后续也会重构）。

## 2. 当前实现与重构边界

当前控制路径位于：

- [`src/bake.rs`](src/bake.rs)：`bake_tile`、`scan_layer` 在 CPU 的 `128³` tile 窗口内完成二维贪婪。
- [`src/cache.rs`](src/cache.rs)：`MeshCache` 按 tile 保存 `TileMesh`。
- [`src/mesh_types.rs`](src/mesh_types.rs)：`FaceRect` 是旧 CPU 增量索引。
- [`examples/bootstarp_demo.rs`](examples/bootstarp_demo.rs)：每个 tile 建立顶点/索引 buffer，然后调用 `draw_indexed`。
- [`src/shaders/voxel.wgsl`](src/shaders/voxel.wgsl)：从顶点属性读取 CPU 已展开的顶点字。

已完成 Phase 0-3（v1）的 CPU 侧基础设施：

- `voxel::surface_ir`：64 位 `SurfaceRecord`、`MergeKey`/`KeyTable`、`PlaneGrid`/`merge_plane`、`CpuRegionSurface`、14 族 `SurfaceFamily`。
- `voxel_render::cpu`：`RenderDirtyJournal`/`BuildToken`、`CpuStripeCache`（行级条带）、`StripeSourceArena`、`build_region_surface`/`expand_plane`（全量 oracle）。

重构后的所有权变化：

| 数据 | 新权威方 | 生命周期 | 允许的消费者 |
|---|---|---|---|
| 体素快照 | `voxel::ModelVersion` | 版本快照 | 网络、碰撞、CPU 渲染任务 |
| CPU 矩形记录 | `voxel_render::cpu::rect_cache` | 区块/区域缓存 | GPU 上传、CPU oracle、碰撞适配 |
| CPU 模板网格 | `voxel_render::cpu::template_mesh` | 实体缓存 | GPU 模板 VBO/IBO、CPU 几何回退 |
| CPU 区域面片 IR | `voxel::surface_ir::region` | 任务或 oracle 生命周期 | 碰撞适配、全量对照 |
| GPU 矩形/模板缓冲 | `voxel_render::gpu` | build/active generation | 剔除、Vertex Pulling、GBuffer |
| 间接参数 | `voxel_render::gpu` | 当前帧或 active generation | Graphics indirect draw |

核心规则：**最终矩形不保存来源区块所有权**。CPU 矩形可以保存来源区块和版本依赖；GPU 展开到实体级缓冲后，区块边界必须消失。

## 3. 目标模块布局

### 3.1 `voxel` 共享逻辑层

```text
crates/voxel/src/
├── consts.rs              # RegionProfile 泛型化（Profile32/64/128/256）
├── model/                 # ModelVersion、Revision、ChangeJournal（不变）
├── shape/
│   ├── mod.rs
│   ├── adjacency.rs
│   └── template.rs        # 补充三角形法线/UV/簇位标注
└── surface_ir/
    ├── mod.rs
    ├── codec.rs           # SurfaceRecord 按 profile 参数化（≤256）
    ├── family.rs
    ├── template.rs        # TemplateInstance（position 域按 profile）
    └── merge.rs           # PlaneGrid/merge_plane 保留为全量 oracle
```

### 3.2 `voxel_render` 客户端层

```text
crates/voxel_render/src/
├── lib.rs
├── cpu/
│   ├── mod.rs
│   ├── journal.rs          # RenderDirtyJournal（保留，消费方式改）
│   ├── rect_builder.rs     # 【新增】编辑 AABB → 四态遮挡 → 直接矩形生成
│   ├── rect_cache.rs       # 【新增】平面级矩形缓存，增量重建
│   ├── template_mesh.rs    # 【新增】TemplateInstance → CpuTemplateMesh
│   ├── lod.rs              # 【新增】降采样体素、LOD 矩形生成
│   ├── oracle.rs           # 保留为全量对照
│   └── source_arena.rs     # 保留 SubmissionId，用于 GPU buffer 回收
├── gpu/
│   ├── mod.rs
│   ├── abi.rs              # 【新增】POD ABI（RecordWords 复用 voxel::surface_ir、GpuTemplateVertex、EntityTransformUniform、DrawIndirectArgs）
│   ├── entity_buffers.rs   # 【新增】每实体矩形/模板/key 表 buffer 管理
│   ├── merge_profile.rs    # 【新增】按实体 AABB 选择 profile，计算区域划分
│   ├── gbuffer.rs          # 【新增】GBuffer 创建/绑定/清除
│   ├── draw_rect.rs        # 【新增】矩形 Vertex Pulling 管线
│   ├── draw_template.rs    # 【新增】模板三角形管线
│   ├── cull.rs             # 【新增】compute 剔除 + indirect
│   └── lod.rs              # 【新增】LOD 选择执行
├── scheduler/
│   ├── mod.rs              # 【新增】调度器模块导出
│   ├── mesh.rs             # 【新增】MeshScheduler（手写管理器）
│   ├── render.rs           # 【新增】RenderScheduler（手写管理器）
│   └── feedback.rs         # 【新增】双向反馈通道
├── entity_renderer.rs      # 【新增】实体注册/注销/编辑通知 API，装饰管线钩子
├── shaders/
│   ├── rect_pull.wgsl      # 【新增】矩形解码 → GBuffer
│   ├── template_mesh.wgsl  # 【新增】预展开三角形 → GBuffer
│   ├── cull.wgsl           # 【新增】剔除 compute
│   └── voxel.wgsl          # 片元逻辑保留，顶点阶段被替代
└── ...

旧的 `bake.rs`、`cache.rs`（旧 MeshCache）、`encode.rs`、`mesh_types.rs`、`cpu/strips.rs`、`cpu/cache.rs` 条带路径在迁移完成后删除。
```

### 3.3 调度器与 EC 存储集成

游戏架构为「ECS 仅作存储（EC）+ 手写管理器 + 手动调度」：hecs World 仅承载实体与组件，不存在 Resource 概念，system 不由框架调度。

- `MeshScheduler`：普通管理器结构体（自有状态 `MeshSchedulerState`），由游戏层在客户端 tick（如 30Hz）中手动按序调用 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`。
- `RenderScheduler`：普通管理器结构体（自有状态 `RenderSchedulerState`），由游戏层在主线程渲染帧中手动按序调用 `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()`。
- 每实体渲染状态组件（hecs 仅作存储）：
  - 逻辑侧：`VoxelEntity { model: Arc<VoxelModel>, profile: MergeProfile, dirty: bool, last_synced_revision: u64 }` + `DecorationList`（预留）。
  - 渲染侧：`RenderVoxelEntity { transform: Mat4, profile: MergeProfile, active_buffers: Option<GpuEntityBuffers>, building_buffers: Option<GpuEntityBuffers>, lod_level: LodLevel, visible: bool }`。
- 逻辑→渲染同步：由游戏层在固定同步点手动把 `VoxelEntity` + `Transform` 拷贝/派生为 `RenderVoxelEntity`（同步窗口由游戏层管理器决定，不依赖 Extract 框架机制）。

### 3.4 Cargo 依赖边界

最终 `crates/voxel_render/Cargo.toml` 的方向：

```toml
[dependencies]
voxel = { path = "../voxel" }
rayon.workspace = true
wgpu.workspace = true
bytemuck = { version = "1", features = ["derive"] }
smallvec = { version = "1", features = ["union", "const_generics"] }
bootstarp_ecs = { path = "../bootstarp_ecs" }
hecs.workspace = true

[dev-dependencies]
naga = { version = "30", features = ["wgsl-in"] }
criterion = "0.8"
bootstarp_render = { path = "../bootstarp_render", default-features = false, features = ["egui"] }
glam.workspace = true
```

`bootstarp_render` 只提供通用的 `Device`、`Queue`、surface 和帧生命周期，不反向依赖体素语义。示例依赖 `bootstarp_render`，正式的 GPU 资源和 pass 编排必须位于 `voxel_render::gpu`。

## 4. 空间与坐标契约

### 4.1 自适应合并 profile

存储区块固定为 `32³`。合并区域通过 `MergeProfile` 按空间实体大小选择：

```rust
pub const BLOCK_SIZE: usize = 32;

pub trait RegionProfile {
    const BLOCKS_AXIS: usize;
    const VOXELS_AXIS: usize;
    const BLOCK_SHIFT: u32;
    const REGION_SHIFT: u32;
}

pub enum Profile1 {}   // 32³
pub enum Profile2 {}   // 64³
pub enum Profile4 {}   // 128³
pub enum Profile8 {}   // 256³

pub type DefaultRegionProfile = Profile8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MergeProfile {
    Profile32,
    Profile64,
    Profile128,
    Profile256,
}

impl MergeProfile {
    pub fn voxels_axis(self) -> u16 { ... }
    pub fn blocks_axis(self) -> u16 { ... }
    pub fn from_aabb(aabb: Aabb, storage_kind: StorageKind) -> Self { ... }
}
```

实现注意：

- 不能把 `>> 3`、`* 32`、`255` 散落到渲染代码中。
- `SurfaceRecord`/`TemplateInstance` 坐标域按 profile 参数化；Profile≤256 时 64 位 ABI 不变。
- 巨型实体用多个 256³ 区域拆分；渲染 profile 不再与存储层 `RegionKey` 恒等，渲染代码使用 `MergeProfile`，不得借用存储层 `I3Ops::region()`。
- 记录编码最多支持 256 格/轴。

### 4.2 表面族

14 个族表示平面方向，不表示形状数量。定义与 v1 相同，见 [`voxel/src/surface_ir/family.rs`](../voxel/src/surface_ir/family.rs)。

每个族提供固定坐标映射 `PlaneMapping`；斜面层使用族相关有符号编码。任何将斜面方程常数直接转换为 `u16` 的代码都应在 code review 中拒绝。

## 5. 共享 IR 契约

### 5.1 合并键

`MergeKey` 与 v1 相同：决定两条面能否并入同一矩形。`KeyTable::canonicalize` 必须排序后去重再分配 ID，禁止 `HashMap` 迭代顺序。

### 5.2 64 位表面记录

条带和矩形逻辑上都使用 64 位记录，GPU 只读取两个 32 位字。位段与 v1 相同：

| 位段 | 宽度 | 含义 |
|---|---:|---|
| `family` | 4 | 0..13 |
| `layer_code` | 10 | 族相关偏置后的层常数 |
| `row` | 8 | 平面内行坐标 |
| `start` | 8 | 平面内起点 |
| `width_minus_one` | 8 | 宽度减一，支持 1..256 |
| `height_minus_one` | 8 | 高度减一；条带固定为 0 |
| `key_id` | 16 | 当前批次的合并键 ID |
| 保留 | 2 | 必须为 0 |

坐标域按 `MergeProfile` 参数化：`start + width <= profile.voxels_axis()`、`row + height <= profile.voxels_axis()`。

### 5.3 模板实例

`TemplateInstance` 定义与 v1 相同，但 `position` 的域按 `MergeProfile` 确定（`0..profile.voxels_axis()`）。

### 5.4 CPU 区域面片 IR

`CpuRegionSurface` 保留为全量对照 oracle 输出格式，与 v1 相同。

## 6. 版本、脏日志与过期规则

### 6.1 voxel 版本变更记录

`ModelVersion`/`ChangeJournal`/`BlockChange` 与 v1 相同。**分层纪律不变**：`voxel::ModelVersion` 只存「体素粒度变更」，渲染侧派生「面粒度变更」。

### 6.2 RenderDirtyJournal

`voxel_render::cpu::journal` 与 v1 相同，负责把 `ChangeJournal` 变成渲染任务。`affected_planes` 供 `rect_builder` 直接消费。

### 6.3 过期检查

所有 CPU job、GPU task 和提交结果都带 `BuildToken`。提交前必须检查 `source_id`、`target_revision`、`dependency_revision`、`build_epoch` 全匹配，否则作废。

## 7. CPU 直接矩形生成

### 7.1 任务边界

```rust
pub struct RectBuildTask {
    pub snapshot: Arc<ModelVersion>,
    pub token: BuildToken,
    pub profile: MergeProfile,
    pub block: I3,
    pub local_aabb: Aabb,
    pub affected_planes: Vec<PlaneKey>,
}
```

任务只持有不可变快照，不接受 `&mut VoxelModel`。

**读取层**：`RectBuilder` 不使用 `TileReader` 的 `HashMap` 逐体素查找，改用**平面预取数组**（`PlaneReader`）：

```rust
struct PlaneReader<'a> {
    /// 切向区块槽数组（SmallVec 栈上存储，依 MergeProfile 定长：
    /// Profile32=1×1、Profile64=3×3、Profile128=5×5、Profile256=9×9，含 halo。
    /// 栈上容量取最大 9×9=81，小 profile 不触发堆分配）。
    slots: SmallVec<[Option<&'a Slot>; 81]>,
    /// 区块坐标原点（切向 u/v 轴的区块起点）。
    block_origin: I3,
    /// 切向区块数（u/v 轴各 blocks_axis + halo）。
    blocks_uv: usize,
}

impl<'a> PlaneReader<'a> {
    /// 预取受影响平面涉及的全部区块：一次性调用 `ModelVersion::block_slot`
    /// 填充 `slots`（O(区块数)，而非 O(w×h) 次哈希查找）。
    fn prefetch(
        version: &'a ModelVersion,
        profile: MergeProfile,
        region: MergeRegionKey,
        family: SurfaceFamily,
        layer: i16,
    ) -> Self;

    /// 读单个体素（区域局部坐标）：`u >> BLOCK_SHIFT` 直接索引 `slots`，
    /// 零哈希、零分支（数组连续内存，CPU 预取器友好）。
    #[inline]
    fn read(&self, u: i32, v: i32, n: i32) -> Symbol;

    /// 预取整行 + halo（左 1 + blocks_axis*32 + 右 1），供行扫描批量处理。
    /// 返回行切片与左右端点，邻居查询零成本（数组偏移，不重复查找区块）。
    fn read_row_with_halo(&self, v: i32, n: i32) -> RowWithHalo<'a>;
}
```

### 7.2 直接矩形生成流程

算法以现有 `bake.rs::scan_layer` 的**二维贪婪网格合并**为参考实现（键矩阵 + 行扩展 + 列扩展 + 已用标记），差异仅在于：扫描窗口从 tile 内窗口改为 `MergeProfile` 区域，键从旧 `FaceRect` 材质号改为 `MergeKey`，输出从 `FaceRect` 改为 `SurfaceRecord`，并叠加四态遮挡与半格分流。

1. **平面枚举**：对 `affected_planes` 中每个 `(family, layer)` 平面，在 `MergeProfile` 区域内建立 `voxels_axis × voxels_axis` 的平面窗口（内存临时结构，不持久化 256×256 网格）。**空段跳过**：`PlaneReader::prefetch` 时查询各区块 `Slot::plane_summary`，全空气/全遮挡的 `(family, layer)` 平面直接跳过，不构建键矩阵、不进入合并循环。
2. **键矩阵构建**：按 `PlaneMapping` 把平面格 `(row, start)` 映射回体素坐标，逐格计算面键：
   - 从 `PlaneReader::read_row_with_halo` 一次取一行（含左右 halo），邻居查询零成本。
   - 从 `Slot`/稀疏掩码判断空气；`Uniform` 走壳层快路径，`Chunk` 优先使用 `plane_summary`、`nonempty_rows` 和行掩码跳过空行/空段。
   - 使用有方向的覆盖查询（`occlusion_four_state`/`occlusion_four_state_neg`）判定面是否发射。
   - 完整格面键 = `MergeKey`（材质/渲染类/纹理/采样/几何标志）；半格面写入模板候选，键置空。
   - **键压缩**：键矩阵用 `u16`（`MergeKey` 哈希或 `KeyTable` 临时 ID ≤ 65535）而非 `u32`，内存减半（256×256×2B = 128KiB → 64KiB），缓存行利用率翻倍。
3. **二维贪婪合并**（与 `scan_layer` 同构）：
   - **行 RLE 预压缩**：对每行键矩阵先做 Run-Length Encoding（同键连续段），合并时以「段」为单位而非「格」为单位；行扩展直接跳到段尾，列扩展用位掩码批量比较（`u64` AND）。
   - 按 `row → start` 扫描顺序找首个未覆盖且键非空的段为锚点。
   - **行扩展**（宽度方向）：沿 `start` 轴延伸，直到遇到已用段、空键或不同 `MergeKey`。
   - **列扩展**（高度方向）：沿 `row` 轴延伸，整行内所有段必须键相同且未用，否则停止。
   - 标记矩形覆盖的所有格为已用，生成一个 `SurfaceRecord`（`width_minus_one`/`height_minus_one` 记录宽高）。
   - 重复直到平面扫描完。
4. **跨区块合并**：键矩阵在 `MergeProfile` 区域整域构建，区块边界不硬分割；只有 `MergeProfile` 区域边界是合并硬边界。
5. **半格与斜面**：互补半格同区块升整格参与合并；不可升面与斜面写入模板候选列表，进入 §8 的 CPU 预展开流程。
6. **covered 矩形列表**（增量重建时）：保留矩形用 `SmallVec<[(u0, u1, v0, v1); N]>` 矩形列表表示（而非 w×h 位图），合并时检查锚点是否在任一矩形内；稀疏增量编辑避免位图分配与填充。
7. **平面级并行**：不同 `(family, layer)` 平面独立，用 rayon `par_iter` 并行构建键矩阵和合并；行 RLE 阶段也可行内并行（列扩展需顺序）。

`PlaneGrid`/`merge_plane` 保留为全量对照 oracle（`CanonicalGreedy`），`RectBuilder` 的增量结果必须与其逐矩形一致。

### 7.3 CPU 矩形缓存

```rust
pub struct RectPlaneKey {
    pub merge_region: MergeRegionKey,
    pub family: SurfaceFamily,
    pub layer: i16,
}

pub struct CachedRectPlane {
    pub rects: Vec<SurfaceRecord>,
    pub source_revision: u64,
    pub merge_mode: MergeMode,
}

pub struct CpuRectCache {
    pub planes: BTreeMap<RectPlaneKey, CachedRectPlane>,
    pub target_revision: u64,
}
```

更新规则：

- 脏编辑只重建受影响 `(family, layer)` 平面的矩形，未受影响平面复用。
- 同一版本内多次编辑先合并到最新目标 revision；尚未提交的中间 CPU 结果可以取消。
- 结算时按确定顺序生成实体级完整矩形描述。

### 7.4 不可变源段与延迟回收

`StripeSourceArena` 保留，用于管理 CPU 矩形段的不可变引用与 `SubmissionId` 延迟回收。

## 8. 模板实例 CPU 预展开

### 8.1 展开流程

每个 `TemplateInstance` 按 `SHAPE_TEMPLATES[shape]` 展开为三角形列表：

- 顶点坐标 = 区域局部 `position` + 模板三角形单位立方体顶点。
- 顶点包含位置、法线、UV、材质索引。
- 按 `visible_face_mask` 过滤三角形（需 `shape/template.rs` 补充三角形→簇位标注）。

### 8.2 输出

```rust
pub struct TemplateVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub material: u8,
}

pub struct CpuTemplateMesh {
    pub vertices: Vec<TemplateVertex>,
    pub indices: Vec<u32>,
}
```

GPU 每实体一个模板 VBO/IBO，直接 `draw_indexed` 或并入 GBuffer 管线。

## 9. GPU ABI 与资源所有权

### 9.1 GPU POD

GPU ABI 只使用标量和 `[u32; N]`/`[f32; N]`，避免 `vec3` 对齐差异：

```rust
// 矩形记录 64 位位段：直接复用 voxel::surface_ir::RecordWords（已派生
// bytemuck::Pod/Zeroable），渲染侧不再定义 GpuRecordWords 薄包装。
pub struct RecordWords { pub lo: u32, pub hi: u32 } // voxel::surface_ir，已派生 Pod

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTemplateVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub material: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EntityTransformUniform {
    pub transform: [[f32; 4]; 4],
    pub profile_scale: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}
```

### 9.2 缓冲区清单

| 缓冲 | Usage | 生命周期 | 所有者 |
|---|---|---|---|
| 矩形缓冲 | `STORAGE + COPY_DST` | 每实体 active/building | `GpuEntityBuffers` |
| 模板 VBO/IBO | `VERTEX + INDEX + COPY_DST` | 每实体 active/building | `GpuEntityBuffers` |
| key 表 | `STORAGE + COPY_DST` | 每实体构建批次 | `GpuEntityBuffers` |
| GBuffer A/B/C | `RENDER_ATTACHMENT` | 每帧 | `GBuffer` |
| 可见 ID | `STORAGE` | 当前帧 | `Cull` |
| indirect 参数 | `STORAGE + INDIRECT` | 当前帧/代 | `Draw` |
| 状态/溢出 | `STORAGE + COPY_SRC` | 低频诊断 | `RenderScheduler` |

### 9.3 渲染 pass 契约

| Pass | 输入 | 输出 | 必须保证 |
|---|---|---|---|
| Cull Compute | 矩形缓冲、key 表、相机 uniform、区域变换表 | visible_rect_ids、DrawIndirectArgs | 只读矩形源数据；剔除不修改内容 |
| Rect GBuffer | 矩形缓冲、visible 列表、族参数表 | GBuffer A/B/C | Vertex Pulling 解码；无顶点属性 |
| Template GBuffer | 模板 VBO/IBO、实体变换 | GBuffer A/B/C | 预展开三角形直接绘制 |
| Deferred Lighting | GBuffer | 最终颜色 | 统一光照/阴影/后处理 |

## 10. 区块级 LOD

### 10.1 LOD 层级

- LOD0：全分辨率矩形 + 模板三角形。
- LOD1：降采样体素（如 2×2×2 合并为单一体素）后重新矩形化，或直接用更粗 `MergeProfile` 生成。
- LOD2：实体包围盒/公告牌（后续）。

### 10.2 LOD 选择与切换

- 每区域/区块计算屏幕空间误差或相机距离。
- `RenderScheduler` 按距离/屏幕面积选择当前帧 LOD；切换用 hysteresis 避免抖动。
- 每区域维护多个 LOD 的 `CpuRectCache` 版本；`MeshScheduler` 调度 LOD 生成。

## 11. 多空间实体渲染组织

### 11.1 实体渲染单元

- 实体级视锥剔除（用实体 AABB + Transform）。
- 可见实体按距离排序（近→远，透明远→近）。
- 每实体提交其 LOD 后的矩形 buffer + 模板 VBO。
- 变换：每实体一个 256B 动态偏移 uniform（`entity_transform` + `profile_scale`）。

### 11.2 超小型实体实例化

- 识别仅数个体素的实体，合并到全局小实体池。
- 用实例化渲染共享矩形数据，减少独立 buffer 开销。

### 11.3 流式加载

- 实体注册后立即可渲染，初始 LOD 为占位（包围盒/空）。
- 体素数据就绪后由 `MeshScheduler` 异步升级为完整 LOD。

## 12. 全局调度器

### 12.1 MeshScheduler（网格化调度器）

- **职责**：任务队列（优先级/去重/预算）、并行工作池、增量合并、LOD 生成调度、内存/缓存压力控制。
- **异步模型**：后台线程执行，渲染帧继续绘制旧数据；完成后双缓冲原子交换。
- **API**：`register_entity(entity, voxel_model)` / `unregister_entity(entity)` / `notify_edit(entity, journal)` / `request_lod(entity, lod_level)`。
- **EC 集成**：`MeshScheduler` 为手写管理器结构体，由游戏层在客户端 tick 中手动按序调用 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`；状态为自有字段，不存 Resource。

### 12.2 RenderScheduler（渲染调度器）

- **职责**：实体剔除与排序、GPU 缓冲/资源调度、渲染批次与 indirect 合并、LOD 选择执行、帧 pacing 与预算。
- **双向反馈**：把可见性/LOD 需求实时反馈给 MeshScheduler。
- **Transform 获取**：每帧直接查询 hecs World 获取注册实体的 Transform 组件。
- **API**：`begin_frame(camera)` / `submit_entity(entity, buffers)` / `end_frame(encoder)` / `get_visibility_feedback()`。
- **EC 集成**：`RenderScheduler` 为手写管理器结构体，由游戏层在主线程渲染帧中手动按序调用 `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()`；状态为自有字段，不存 Resource。

### 12.3 调度器协作流程

```text
游戏层：register_entity / notify_edit（网络同步完成后调用）
    ↓
MeshScheduler：合并/去重/排队 → 后台线程生成矩形/模板
    ↓ 完成通知 + 双缓冲交换
RenderScheduler：可见性反馈 → 指导 MeshScheduler 优先级
    ↓
RenderScheduler：剔除/排序/LOD 选择 → GPU 上传/绘制
```

## 13. 构建代与区域生命周期

### 13.1 状态机

```text
Absent
  -> Placeholder（流式加载，占位 LOD）
  -> CpuBuilding（MeshScheduler 后台生成矩形/模板）
  -> GpuUploading（RenderScheduler 上传 buffer）
  -> Active
  -> StaleRebuilding（编辑触发重建）
  -> Active（新代原子交换）
```

### 13.2 generation 数据结构

```rust
pub struct GpuEntityBuffers {
    pub rect_buffer: wgpu::Buffer,
    pub template_vbo: wgpu::Buffer,
    pub template_ibo: wgpu::Buffer,
    pub key_table_buffer: wgpu::Buffer,
    pub rect_count: u32,
    pub template_index_count: u32,
    pub token: BuildToken,
}

pub struct EntityRenderState {
    pub active: Option<GpuEntityBuffers>,
    pub building: Option<GpuEntityBuffers>,
    pub state: EntityRenderStateKind,
    pub lod_level: LodLevel,
}
```

### 13.3 提交规则

Compute/上传只能写 `building`。提交 pass 只在以下条件全部成立时交换 active：

- 矩形/模板构建完成且无溢出/冲突。
- 所有源段已上传。
- `BuildToken` 仍匹配当前 source。
- 旧 active 进入 retired 队列，按真实 GPU submission 完成序号回收。

## 14. 调度、预算与提交顺序

### 14.1 单帧阶段

`RenderScheduler::begin_frame` → `entity_cull()` → `lod_select()` → `gpu_upload()` → `draw_submit()` → `end_frame`，全部由游戏层在主线程手动按序调用。

`MeshScheduler` 在客户端 tick 中由游戏层手动运行 `mesh_intake()` → `mesh_dispatch()` → `mesh_finalize()`；后台 rayon 任务异步完成矩形/模板构建，完成后通过双缓冲交换提交给 RenderScheduler。

### 14.2 预算

`MeshScheduler` 维护：CPU 脏平面数、上传字节、矩形发射数、并发任务数上限。

`RenderScheduler` 维护：每帧 GPU 上传字节、绘制实体数、矩形/三角形数、indirect draw call 数上限。

任务优先级按以下因素组合：首次可见、屏幕面积、相机距离、旧 active 版本年龄、当前编辑交互性、实体类型（载具 > 静态岛）。

## 15. 分阶段实施清单

以下阶段严格按顺序推进。每阶段都必须先通过“退出条件”，再进入下一阶段。

### 15.0 迁移策略：骨架前置（skeleton-first）

为避免 C/D/E/F 五个 GPU 阶段在无可视化验证的情况下憋到 Phase H 一次性重写，本计划采用**骨架前置**路线：从 Phase C 起，把 demo 的 CPU 数据生产与 GPU 渲染逐步切到新链路，让每一步都有可渲染的对照物，尽早暴露 ABI/解码错误。最终 Phase H 的 `spatial_entities_demo` 是这条骨架线的收官与扩写，而非另起炉灶。

```text
Phase C 完成时：demo 骨架先把 CPU 数据生产从 MeshCache::bake 切到
  journal → rect_cache → region_surface（矩形 dump 断言验证，尚无 GPU 管线）
Phase D 完成时：接 rect_pull.wgsl Vertex Pulling →【最小矩形 demo】（单实体、
  仅矩形、无模板/剔除/调度），与旧 bootstarp_demo 同场景对照画面正确性
Phase E 完成时：补模板三角形 → 视觉 parity（斜坡/半格/斜面可显示）
Phase F 完成时：补 compute 剔除 + indirect → 目标渲染形态
Phase H：骨架扩写为 spatial_entities_demo（多实体 + 调度器），删除旧代码
```

约束：

- 骨架 demo 复用 `bootstarp_render` 宿主（窗口/帧循环/输入），v1 的 `BucketGpu`/`BlockGpu` 每瓦片 buffer 管理不进骨架，直接以 Phase C 的 `GpuEntityBuffers` 为准。
- 骨架 demo 只消费新 `cpu`/`gpu` 公共 API，不回退调用 v1 的 `bake`/`cache`/`encode`/`mesh_types`。
- 每个骨架阶段都必须能通过对应阶段的退出条件测试；可视化对照为附加冒烟，不替代 headless 断言（§16.3）。

### Phase A：自适应 MergeProfile 与 CPU 直接矩形

**目的**：泛型化 RegionProfile，实现编辑驱动直接矩形生成与增量缓存。

**修改落点**：

- `crates/voxel/src/consts.rs`
- `crates/voxel/src/surface_ir/codec.rs`
- `crates/voxel_render/src/cpu/rect_builder.rs`【新增】
- `crates/voxel_render/src/cpu/rect_cache.rs`【新增】
- `crates/voxel_render/src/cpu/mod.rs`

**具体工作**：

1. `RegionProfile` 泛型化，新增 `Profile1`/`Profile2`/`Profile4`/`Profile8`。
2. `SurfaceRecord` 坐标域按 profile 参数化，保留 64 位 ABI（≤256）。
3. `rect_builder`：编辑 AABB → 四态遮挡 → 直接矩形生成（以 `bake.rs::scan_layer` 二维贪婪合并为参考：键矩阵 + 行扩展 + 列扩展 + 已用标记，跨区块在 `MergeProfile` 区域整域合并）。**读取层用 `PlaneReader` 替代 `TileReader`**：平面预取区块槽数组（`SmallVec<[Option<&Slot>; 81]>` 栈上存储，一次性 `block_slot`，数组索引零哈希），行内 halo 预取（邻居查询零成本），`Slot::plane_summary`/`nonempty_rows` 跳过空段。**合并优化**：键矩阵 `u16` 压缩（内存减半）、行 RLE 预压缩（段为单位合并，均匀大平面 O(w×h) → O(h)）、covered 矩形列表（替代位图，稀疏增量无分配）、平面级 rayon 并行。
4. `rect_cache`：按 `(MergeRegionKey, family, layer)` 缓存矩形，增量重建。
5. 删除 `cpu/strips.rs`、`cpu/cache.rs` 条带相关代码（保留 `source_arena.rs`、`journal.rs`）。

**测试**：随机编辑后增量矩形 == 全量 oracle；不同 profile 下坐标正确；跨区块合并无缝。

**退出条件**：

- 增量矩形与 `build_region_surface` 全量结果逐字节一致（各 profile）。
- `CpuRectCache` 内存占用显著低于旧 `CpuStripeCache` + `PlaneGrid` 组合。
- `cargo test -p voxel_render --lib cpu::rect` 全绿。

### Phase B：模板 CPU 预展开

**目的**：把 `TemplateInstance` 展开为 CPU 三角形网格。

**修改落点**：

- `crates/voxel_render/src/cpu/template_mesh.rs`【新增】
- `crates/voxel/src/shape/template.rs`

**具体工作**：

1. `shape/template.rs` 补充三角形法线/UV/簇位标注。
2. `template_mesh`：`TemplateInstance` → `CpuTemplateMesh`（顶点/索引）。
3. 按 `visible_face_mask` 过滤三角形。

**测试**：模板三角形与神谕几何一致；法线外向；无退化。

**退出条件**：`cargo test -p voxel_render --lib cpu::template_mesh` 全绿。

### Phase C：GPU ABI 与实体缓冲

**目的**：固定 CPU/WGSL POD ABI，实现每实体 GPU buffer 管理。

**修改落点**：

- `crates/voxel_render/src/gpu/abi.rs`【新增】
- `crates/voxel_render/src/gpu/entity_buffers.rs`【新增】
- `crates/voxel_render/src/gpu/merge_profile.rs`【新增】

**具体工作**：

1. POD 定义（`RecordWords` 复用 voxel、`GpuTemplateVertex`、`EntityTransformUniform`、`DrawIndirectArgs`）。
2. 每实体矩形/模板/key 表 buffer 创建/更新/回收。
3. 按实体 AABB 选择 profile，计算区域划分。

**测试**：POD 大小/对齐断言；buffer 上传/读回正确。

**骨架前置（§15.0）**：本阶段完成后，demo 骨架把 CPU 数据生产从 `MeshCache::bake` 切到 `journal → rect_cache → region_surface`；尚无 GPU 绘制管线，先把矩形/模板 dump 出做断言验证（数量、键表、坐标域正确）。骨架不复用 v1 的 `BucketGpu`/`BlockGpu`，buffer 管理直接以 `GpuEntityBuffers` 为准。

**退出条件**：`cargo test -p voxel_render --lib gpu::abi` 全绿；骨架数据链路断言通过。

### Phase D：矩形 Vertex Pulling + GBuffer ✅（2026-08-09 完成）

**目的**：矩形渲染管线输出到 GBuffer；落地【最小矩形 demo】作为 GPU 管线首个可视化对照。

**修改落点**：

- `crates/voxel_render/src/shaders/rect_pull.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_rect.rs`【新增】
- `crates/voxel_render/src/gpu/gbuffer.rs`【新增】
- `crates/voxel_render/examples/rect_demo.rs`【新增，骨架前置最小 demo】

**具体工作**：

1. 族参数常量表 + 矩形解码 → GBuffer 输出。
2. 矩形渲染管线，每实体/每区域 draw。
3. GBuffer 创建/绑定/清除。
4. 【骨架前置】`rect_demo.rs`：单空间实体、仅矩形（完整方块墙面等）、无模板/无剔除/无调度器；数据走 `journal → rect_cache → region_surface → GpuEntityBuffers → rect_pull`，与旧 `bootstarp_demo` 同场景对照画面正确性。它是 Phase H `spatial_entities_demo` 的前身骨架，后续阶段在其上增量补模板/剔除/调度，不重复建设。

**测试**：headless 读回 GBuffer，矩形四角/法线/材质正确；`rect_demo` 与 `bootstarp_demo` 同场景矩形区域像素一致（冒烟）。

**退出条件**：`cargo test -p voxel_render --lib gpu::draw_rect` 全绿；naga 校验通过；`rect_demo` 可运行且矩形渲染正确。

### Phase E：模板三角形渲染 + GBuffer

**目的**：模板三角形渲染管线输出到 GBuffer。

**修改落点**：

- `crates/voxel_render/src/shaders/template_mesh.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_template.rs`【新增】

**具体工作**：

1. 预展开三角形 → GBuffer。
2. 模板 VBO/IBO 管线。

**测试**：模板三角形与 CPU 展开一致；GBuffer 输出正确。

**退出条件**：`cargo test -p voxel_render --lib gpu::draw_template` 全绿。

### Phase F：Compute 剔除 + Indirect

**目的**：实现实体级 + 矩形级剔除，生成 indirect draw。

**修改落点**：

- `crates/voxel_render/src/gpu/cull.rs`【新增】
- `crates/voxel_render/src/shaders/cull.wgsl`【新增】
- `crates/voxel_render/src/gpu/draw_rect.rs`

**具体工作**：

1. 矩形 AABB 计算、视锥/背面/渲染类剔除。
2. visible 列表 + indirect args 生成。
3. 使用 indirect draw。

**测试**：剔除结果与 CPU 参考一致；无额外 feature 下工作。

**退出条件**：`cargo test -p voxel_render --lib gpu::cull` 全绿。

### Phase G：区块级 LOD

**目的**：实现 LOD0 + LOD1 生成与选择。

**修改落点**：

- `crates/voxel_render/src/cpu/lod.rs`【新增】
- `crates/voxel_render/src/gpu/lod.rs`【新增】

**具体工作**：

1. 降采样体素、LOD 矩形生成。
2. 按距离/屏幕面积选择 LOD，hysteresis。

**测试**：LOD 切换无裂缝；远处 LOD1 矩形数显著减少。

**退出条件**：`cargo test -p voxel_render --lib lod` 全绿。

### Phase H：全局调度器与多空间实体集成

**目的**：实现 MeshScheduler、RenderScheduler、多实体 Demo，删除旧代码。

**修改落点**：

- `crates/voxel_render/src/scheduler/mesh.rs`【新增】
- `crates/voxel_render/src/scheduler/render.rs`【新增】
- `crates/voxel_render/src/scheduler/feedback.rs`【新增】
- `crates/voxel_render/src/scheduler/mod.rs`【新增】
- `crates/voxel_render/src/entity_renderer.rs`【新增】
- `examples/spatial_entities_demo.rs`【新增】
- `crates/voxel_render/src/lib.rs`

**具体工作**：

1. MeshScheduler（手写管理器：`mesh_intake`/`mesh_dispatch`/`mesh_finalize` 方法，游戏层手动调用）。
2. RenderScheduler（手写管理器：`entity_cull`/`lod_select`/`gpu_upload`/`draw_submit` 方法，游戏层手动调用）。
3. 双向反馈通道。
4. 实体注册/注销/编辑通知 API；预留装饰管线钩子。
5. 多实体 Demo（空岛/载具/门，支持编辑/移动）：在 Phase D 的 `rect_demo` 骨架上扩写为 `spatial_entities_demo`，接入 MeshScheduler/RenderScheduler 双向反馈与多实体管理，**不另起炉灶**。
6. 删除旧模块：`bake.rs`、`cache.rs`（旧 MeshCache）、`encode.rs`、`mesh_types.rs`、`cpu/strips.rs`、`cpu/cache.rs` 条带路径；同时删除 v1 示例 `bootstarp_demo.rs` 与纯 CPU 的 `model_demo.rs`（其神谕自检角色由 `cpu` 链路测试承接）。
7. 更新 `lib.rs` re-export 与文档。

**测试**：多实体渲染正确；异步网格化不阻塞帧；反馈影响优先级；编辑/移动/LOD 切换正常；性能达标。

**退出条件**：

- 新 demo 渲染与预期一致（无缺失面/裂缝）。
- 旧 API 不再存在。
- `cargo test -p voxel -p voxel_render --all-targets`、`cargo clippy -- -D warnings` 全绿。

### Phase I：延迟渲染光照与优化（后续）

**目的**：完成延迟光照、透明、跨区域合并等优化。

**修改落点**：

- `crates/voxel_render/src/gpu/lighting.rs`【新增】
- `crates/voxel_render/src/gpu/transparent.rs`【新增】
- `crates/voxel_render/src/gpu/merge_group.rs`【新增】

**具体工作**：

1. 延迟光照 pass、阴影、后处理。
2. 透明材质前向/OIT。
3. 跨区域静态合并、GPU 驱动 LOD、遮挡剔除。

**退出条件**：光照正确；透明无排序错误；合并组接缝消除。

## 16. 测试与验收矩阵

### 16.1 逻辑 IR

| 测试 | 覆盖 |
|---|---|
| `surface_record_roundtrip_all_boundaries` | 所有族、层、行、起点、宽高边界（各 profile） |
| `surface_record_rejects_zero_extent` | 宽高为零拒绝 |
| `merge_profile_from_aabb` | 自适应 profile 选择 |
| `key_table_is_canonical` | key 表不依赖 HashMap 顺序 |
| `template_mesh_matches_oracle` | 模板 CPU 展开几何一致 |

### 16.2 CPU 生成

| 测试 | 对应不变量 |
|---|---|
| `single_edit_marks_orthogonal_halo` | dirty AABB 和邻居影响 |
| `incremental_rects_equal_full_rects` | 增量等于全量 |
| `wall_across_blocks_is_one_rect` | 跨区块合并 |
| `merge_region_boundary_is_hard` | 区域边界硬分割 |
| `same_snapshot_has_byte_identical_rects` | CPU 确定性 |

### 16.3 GPU compute

| 测试 | 对应不变量 |
|---|---|
| `all_wgsl_modules_validate_with_naga` | WGSL ABI |
| `gpu_rect_pull_matches_cpu_decode` | Vertex Pulling |
| `gpu_cull_matches_cpu_reference` | 剔除正确性 |
| `gpu_order_is_stable_across_repeated_runs` | 确定性 |
| `gpu_does_not_modify_active_buffer` | 代际隔离 |

### 16.4 调度与绘制

| 测试 | 对应不变量 |
|---|---|
| `mesh_scheduler_async_does_not_block_frame` | 异步网格化 |
| `render_scheduler_visibility_feedback_guides_priority` | 双向反馈 |
| `old_generation_remains_drawable_while_rebuilding` | 旧代可见 |
| `placeholder_lod_for_streaming_entity` | 流式加载 |
| `small_entity_instancing_shares_rect_data` | 小实体优化 |
| `entity_transform_updates_render_position` | 动态空岛/载具 |
| `device_epoch_rebuilds_from_cpu_source` | 设备恢复 |

### 16.5 必跑命令

阶段性 CPU 验证：

```powershell
cargo test -p voxel --all-targets
cargo test -p voxel_render --all-targets
cargo clippy -p voxel --all-targets -- -D warnings
cargo clippy -p voxel_render --all-targets -- -D warnings
```

GPU shader 和 headless 验证：

```powershell
cargo test -p voxel_render --lib gpu -- --nocapture
cargo test -p voxel_render --lib shader -- --nocapture
```

窗口 smoke test：

```powershell
cargo run -p voxel_render --example spatial_entities_demo
```

## 17. 旧代码迁移表

| 旧项 | 处理方式 |
|---|---|
| `TILE_SIZE` / `TILE_SHIFT` | Phase A 后删除，改用 `MergeProfile` |
| `bake_tile` / `rebake_region` | 替换为 `rect_builder` 直接矩形生成 |
| `FaceRect` | 替换为共享 `SurfaceRecord` |
| `TileMesh` | 替换为 `CpuRectCache`、`CpuTemplateMesh`、`GpuEntityBuffers` |
| `[Vec<FaceRect>; 6]` | 替换为 14 族矩形/模板描述 |
| `VertexWord` / `FaceWord` | 删除旧顶点展开 ABI |
| `rebuild_buckets` | 删除，改为 Vertex Pulling |
| `MeshCache`（旧） | 替换为 `CpuRectCache` + `MeshScheduler` |
| `CpuStripeCache` / 条带路径 | Phase A 后删除，改为直接矩形 |
| example 中的 `BucketGpu` / `BlockGpu` | 移入正式 renderer 或删除 |
| 每 tile `draw_indexed` | 替换为实体级 indirect draw |
| GPU 最终矩形按来源 tile 删除 | 禁止；只按实体 generation 整体替换 |

## 18. 故障处理和不可妥协的不变量

### 18.1 容量不足

- 设置 `overflow` 和诊断计数。
- build generation 标记失败。
- 保留旧 active 或占位 LOD。
- 在后续预算窗口扩容并重试。
- 正常帧不等待 GPU 回读。

### 18.2 版本过期

- 比较 `source_id`、目标 revision、依赖 revision 和 build epoch。
- 任何一项不匹配都丢弃结果。
- 不允许“因为结果大部分没变”而部分提交旧结果。

### 18.3 设备丢失

- 增加 `device_epoch`。
- 丢弃所有 GPU handle、bind group、pipeline 和 generation。
- 以 CPU 矩形/模板缓存为唯一恢复源。
- 重新上传完整实体数据，再按正常流程重建。

### 18.4 不变量清单

1. 同一不可变快照生成相同 CPU 矩形序列。
2. 矩形记录和模板实例覆盖发射面全集，且互不重叠。
3. 区块边界不阻止最终区域内合并。
4. 合并区域边界是最终合并硬边界。
5. GPU 每次从完整当前实体数据重建，不修补旧矩形。
6. GPU 最终顺序不依赖原子竞争、线程调度或物理地址。
7. Compute/上传不能覆盖正在绘制的 active generation。
8. 过期、取消、溢出结果不能改变 active。
9. 重建期间始终有旧代或占位 LOD 可绘制。
10. 网络、碰撞和内容指纹不读取 GPU 矩形。

## 19. 完成定义

只有以下条件全部满足，才认为本次重构完成：

- CPU 矩形、模板和 CPU 区域面片 IR 已在 `voxel`/`voxel_render` 中稳定公开，并有独立测试。
- `voxel_render` 已从 tile mesh API 切换到实体级矩形/模板渲染 API。
- GPU 已完成 Vertex Pulling、模板三角形、compute 剔除、indirect draw、GBuffer 输出。
- MeshScheduler/RenderScheduler 以手写管理器运行（hecs 仅作存储，无 Resource 依赖），双向反馈、异步网格化可用。
- active/building generation、过期拒绝、溢出回退和设备恢复可用。
- 区块级 LOD0 + LOD1 可用，切换无裂缝。
- 多空间实体（动态空岛/载具/门）渲染正确，Transform 变化实时反映。
- `spatial_entities_demo` 不再自己管理每 tile 顶点/索引缓冲。
- 旧 `TileMesh`、`FaceRect`、`TILE_SIZE`、条带路径和 direct draw 路径已删除或仅存在于明确标记的测试 oracle 中。
- `DESIGN.md`、crate 文档和示例描述与实际所有权一致。

后续每次实现提交都应在提交说明中标注：

```text
Phase: <阶段号>
Invariants: <受影响的不变量编号>
Tests: <本阶段新增/运行的测试>
Fallback: <失败时保持的旧代或占位 LOD 路径>
```
