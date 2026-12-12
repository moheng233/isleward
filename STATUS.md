# STATUS — 正式渲染里程碑与网格基线实测

> **更新：2026-12-12。** [正式渲染架构与验收目标](<RENDERING.md>) · [游戏架构、逻辑权威与渲染边界](<DESIGN.md>)。基准场景、已测能力与默认游戏路径分开记录。

## 下一步：GPU Scene（2026-12-12 计划，尚未实施）

[架构、数据契约与验收顺序](GPU_SCENE.md) · 代码基线 `019e974`（wgpu/Naga 31.0.1，已移除 egui）。E2 ③-R 实验已结束，③ 未通过、④ 未放行，不切换产品默认。下表为研发计划，不代表完成。

| 顺序 | 下一项交付 |
|---|---|
| **GS0 先做** | 冻结资产/实例/页与输出契约；对照空场 0/1/100 次派发及绑定、混色面积、簇和在途峰值。 |
| GS1–GS2 | 全局表面池、共享实例与稀疏混色页；精确失效、持久簇、复用 scratch，验证同代发布和整笔回滚。 |
| GS3 | 全局单次 Resolve、融合着色、紧凑属性三臂等价对照，按完整联合成本判定。 |
| GS4–GS5 | 多视图剔除与实绘三级阴影，误差 LOD、细杆与接缝、多岛流式压力。 |
| GS6 | 双目标卡完整游戏负载与人工视觉验收。 |

## 历史实验：E2 ③-R 可见性与材质路径重构（2026-12-12 登记）

**先复审③，再决定是否进入④。** [首测③](<crates/voxel_render/E2_EXPERIMENT.md#L41>)（`badfe0a`）未通过：M4 / Vulkan / MoltenVK 1.4.2 上，B 的 Resolve 最慢 p95 设备端点 1.282792 ms、无查询配对 1.160893 ms，均超过 0.30 ms。A 有慢移针孔和静态后景透出；B 虽未检出针孔，仍有几何与慢移材质异常。[原报告](<reports/e2-resolve-20261211/REPORT.md>)保留；[同棱 ±1 px 归属例外](<RENDERING.md#visual-acceptance>)（`c042776`）只用于另列复评，不能按相邻格或毫米深差直接豁免。E2 的 M0/M1 是实验内部阶段，不是下文正式里程碑。MeshCell 默认路径、CPU 内容权威、tree64 派生池与编辑原子发布不变。

| 顺序 | 改动与对照 | 必须给出的证据 |
|---|---|---|
| R0 分布 | 不改渲染。以③实际光栅胜者的像素数加权，按整张合并矩形覆盖的体素判材质是否一致；斜面、背景分列。统计需切分的图元、边、内部端点及三角形增量。 | 八例逐例报分母、像素与图元两种均质率、共面与非共面 T 接点、块内与跨块分布；区分已发布、入围和最终可见。不能用混合砖比例代替多材质像素比例。 |
| R1 稀疏提交 | 保留 B 的边、ID、确定顺序和 Q46，只提交基础几何与实际启用的窄条，对照固定 30 顶点。 | 逐像素 V/D32 与输出等价、实发顶点数、压紧与光栅时间分列；不把顶点降幅当作帧时收益。 |
| R2 一致剖分 | 同级共享棱使用一致的整数端点，普通矩形保留快路径，特殊矩形按边掩码剖分；对照按需分段与跨 Chunk8 边强制单位分段，不外扩。 | 复查原透出点、慢移针孔、斜面接触、编辑面邻与跨 Node16；记录三角形、边表、重建成本及失效范围。不同 LOD 接缝仍属⑤。 |
| R3 面内格编码 | 对照原图元序号 + D32/Q46，试用 1 bit 前端 + 25 bit 帧内图元序号 + U/V 各 3 bit，光栅时透视正确插值并钳位；斜面取模板源格。 | 明确背景、类别与溢出处理；检查远景、掠射、整数边界及慢移材质稳定性，分列新增光栅成本与省去的反求成本。 |
| R4 材质摘要 | 依据 R0 判断覆盖收益；同材矩形与斜面读取派生摘要，多材矩形回查 tree64，不因材质拆几何。 | 核对位预算、快路径实际命中率与混合路径代价；改色、同材转多材及逆转须与树同代发布，记录额外写入、内存和编辑延迟。 |
| R5 实体扩展 | 对照逐实体全屏扫描，验证全局一次 Resolve 或仅处理相关像素的分块分类。 | 计入表构建、分类和绑定成本；核实多实体遮挡、容量、在途版本与随实体数增长的工作量。两实体结果不得外推百台载具。 |
| R6 组合判决 | 在同一基线逐项消融后，仅组合有证据的变体。复跑原八例和编辑、静止与慢移，保留失败样本。 | 双独立进程反序，报告逐例 p50/p95/p99、最慢 p95、联合区间和视觉复核。未测项、人工未验和失败分别记录，不自动进入④。 |

**测量约束。** 沿用[③冻结协议](<reports/e2-resolve-20261211/PROTOCOL.md>)的种子 24301、1440p、机械四阶段与 377 编辑前后、岛跑道/塔、独立 f64 参考和冻结 ꟻLIP。保留源格、材质、覆盖及时间稳定性诊断。Resolve 仍取有效设备与有符号配对最慢 p95，研究线 ≤0.30 ms；另直接测同帧准备、光栅和 Resolve 联合区间，不相加分位数，不把迁移到其他 pass 的工作计作节省。视觉零容忍和人工评审独立判定。③-R 不含④三级 CSM 验收。

**R0 分布（[报告](<reports/e2-r0-20261212/REPORT.md>)、[增强版六个实体版本](<reports/e2-r0-20261212/enhanced/versions.csv>)）。** 独立 release Vulkan 复跑、CSV 核验与 9 项测试通过。仅强制局部跨块边会留下 873 对分段不一致的重叠边（跨版本累计，非可见裂缝数）；同步同线切点后逐对检查通过。完整轴向面包含 660 次非 Full 源格访问，不得按立方体形状筛除。 八例 B 的计数与冻结分母一致。按最终命中像素汇总，单材质矩形覆盖 25,011,028 / 26,662,577 个矩形像素；加模板后为 25,193,397 / 26,844,946（93.85%，最低 graze 77.90%）。这是 R4 的覆盖上界，不是已实现命中率或加速比。R2 优先按需切分：入围图元的理论最小三角增量为 0.26%–2.79%，每条块边界强制单位分段则超过 1,100%。第 377 帧为结构编辑，不能替代纯改色测试。

**R1 稀疏提交（[采样表](<reports/e2-r1-20261212/performance.csv>)）。** 8 静态与 136 慢移帧相对固定 B 等图，顶点减少 78.25%–79.85%，不代表通过原视觉门。独立复算 256 组原始样本：最坏联合 p95 设备 5.289→3.758 ms、无查询 5.627→3.807 ms；`hull-panel-old` 两端均回退（2.183→2.230、2.364→2.471 ms）。稀疏版 Resolve 仍未过 0.30 ms。保留固定对照，不将稀疏版设为默认。

**R2 按需一致剖分（[报告](<reports/e2-r2-20261212/REPORT.md>)、[编辑 377](<reports/e2-r2-20261212/real-census/census-edit-377-owners.csv>)）。** `b641455` 为非计时原型，实测二进制来自 `a03d6d2` 加 R2，不含后续 R4 生产者。八例入围三角形增加 9,353 / 1,250,876（0.748%），288 组与增强 R0 一致。第 377 帧的增量索引与全编一致，但 Chunk8 `(12,-4,2)`、`(12,-3,2)` 只变掩码，位于 M1 派发外同一 Node16 `(6,-2,1)`；正式实现必须把这类掩码与几何同代发布。原型含 CPU 适配、上传与逐顶点回读，不能推断 GPU 帧耗时。

原硬门未过：B→R2 静态总计 579→22（几何 572→15），慢移 4,096→302（几何 4,054→282）。静态几何差均同 B；慢移有两处 R2 新增，均为 far 同格同材异面。独立复跑原 A 三点：turn 第 4 帧针孔精确修复，graze 和 hull-panel-old 不再透出数米外后景，但仍选中另一面（材质 5→3），严格身份对照仍失败。八张静态图相对参考的 RGB 差异像素合计 1,000→121，ꟻLIP p99 均为 0，不替代同棱可见性复评及人工验收。

**R3 面内格编码（[协议](<reports/e2-r3-20261212/PROTOCOL.md>)、[复跑](<reports/e2-r3-20261212/timing-retry/>)）。** 固定 B 与 25+6 在同场景、同方向、同 K 比较，Resolve p95 降幅中位数为设备 31.34%、无查询 31.25%，联合为 13.66%/15.12%；但最坏联合仅 6.375→6.198 / 5.902→5.747 ms，候选最坏 Resolve 1.529 / 1.150 ms，未过 0.30 ms。八例静态有 3 个跨格材质差，136 慢移帧有 95 个差异像素帧；graze (576,1124) f14–16 参考/B 为 5→1→1、R3 为 5→5→1，非全局帧延迟。否决该候选，不进入 R6。首轮在 [MoltenVK 查询完成回调](<reports/e2-r3-20261212/timing/crash-asc-01.txt>) SIGSEGV（139），原因未定；只采用相同二进制独立完整复跑的 256 组，未混入首轮数据。

**R2 同棱复评（不改原门）。** 独立 f64 复评支持 [静态 15/15](<reports/e2-r2-20261212/edge-review-static.csv>)、[慢移 276/282](<reports/e2-r2-20261212/edge-review-slow.csv>) 及 [A 两个静态定点](<reports/e2-r2-20261212/edge-review-a-anchor.csv>) 属于允许的同棱差异。慢移剩余 6 点均与 B 同面、同深度记录：5 点较大半径侧采样命中另一同材共面格，1 点仅角接触；不豁免。慢移另计 10 次源元组错误、6 次跟踪材质错误和 4 次跳变（事件可重叠），内区针孔为 0。7 行材质事件均逐行见于 B，但 graze 第 14 帧及 island-runway 第 5 帧仍有带外跳变，未判视觉通过。

**R4 内嵌材质摘要（[时序](<reports/e2-r4-20261212/TIMING.md>)、[八例三臂审计](<reports/e2-r4-20261212/r4-audit-1.log>)）。** `1abf836` / `59b84dc`。八例 25,193,397 / 26,844,946 命中像素走快路径（93.85%），三臂静态和 136 慢移帧等价，继承原 B 579/4,096 项硬差。独立复算 384 组。Raw / Packed-Control / Packed-Fast 最坏设备 Resolve p95 为 2.250 / 2.178 / 1.876 ms，均未过 0.30 ms；联合分别为 6.242 / 6.587 / 6.259 ms。按同例同序比较 Raw→Fast，设备、无查询 K8、K32 的 Resolve p95 降幅中位数分别为 10.79%、7.76%、9.87%，联合为 2.95%、3.20%、3.46%。联合仅含该实验的准备、光栅和 Resolve，不是整帧；Control 正反序均居中。快路径仍执行 Q46，不能把命中率当成节省的 GPU 时间。

**R4 更新与全混色补测（[原始记录](<reports/e2-r4-20261212/supplement-extra2/formal/>)）。** 1440p 同几何、同 V/D32、全屏 path 2，Fast 相对 Packed-Control 的 Resolve p95 在全混色时 10/10 端点变慢 0.035–0.072 ms，全均质时 10/10 变快 0.106–0.148 ms（双序设备与 K8/K32 两种回调起点）。五类真实编辑 × 两序，每组 24 个正式样本，Summary 相对 Raw 的设备编辑 p95 全部上升 0.059–0.585 ms。377 正/反序为 +0.349/+0.585 ms，而编辑就绪至首次新版离屏回调为 +0.473/−4.358 ms，含同步快照、边表准备，非窗口呈现。全岛启动每组仅 8 次，完整驻留最大值之差 +80.37/+75.92 ms，不能外推稳定尾部。保留 Raw 默认。

**R5 固定 B 多实体分类（[正确性](<reports/e2-r5-20261212/CORRECTNESS.md>)、[原档](<reports/e2-r5-20261212/integration/formal-01/>)）。** M4/MoltenVK，冻结 `370fa7a9…`，28 场景，四进程 265,760 行（含预热）与 2,656 回执。独立复算设备及 K8/K32 两起点、两方向共 2,200 组，保留 8 个负差值。下列均为各臂各自最慢 p95（ms），全屏→分类；联合不含 CSM、编辑、呈现。原八例 PostRaster（含分类）最坏 2.084→4.907，联合 6.711→7.843，两个窗口各 80 个同例同序同端点比较均回退，未到 0.30 ms。分类只把 V 逻辑读从 E·P 降至 P+F，每个实体仍需绑定及间接派发。

百实体网格均有 100 个实际胜者。共享船体（覆盖 12.54%）PostRaster 17.812→13.836，联合 35.994→28.101，联合 10/10 端点改善；独立小模型（覆盖 2.36%）17.526→13.444，联合 25.484→28.843，仅 2/10 改善。独立百实体全天空 F=0 时分类路径仅材质阶段仍有约 11.595 ms 的设备 p95，不能由减少像素读取推断等比加速，也不能把多种负载归并为统一切换阈值。八例、136 慢移帧及规模 53 组为 GPU 路径等价，不代表通过绝对视觉门。初次 prefix 编译因 MSL 自动清零引用未声明 `gl_WorkGroupSize` 失败，仅该入口关闭重复初始化并用 IR 测试保护全线程显式写入。

**R6 四臂组合（[协议](<reports/e2-r6-20261212/PROTOCOL.md>)、[预检](<reports/e2-r6-20261212/VALIDATION.md>)）。** M4/MoltenVK，批次 `target/e2-r6-20261212/batch-20261212T162534+0800`，冻结 `5aefe09e…`。固定 Raw / 稀疏 Raw / 固定摘要 / 稀疏摘要四臂按平衡拉丁方正反序独立执行。lead 独立复算设备 256 组、配对 256 组及提交返回辅助 256 组。各臂主端点最慢 p95（ms）依次为 Resolve 1.154 / 1.408 / 1.287 / 1.227、联合 5.242 / 3.754 / 5.110 / 3.559；联合含准备、主光栅与 Resolve，不含编辑、CSM 或呈现。组合相对基线、单 R1、单 R4 分别在 45/48、47/48、34/48 个同场同序主端点改善；远景联合最坏 5.242→3.559，但编辑后面板 K32 两序均回退，反序 K8 2.214→2.541。不能全局替换，也未达 Resolve 0.30 ms。

八静态及 136 慢移相对原 B 等价；128 个布局回执通过，377 真实增量重放的帧记录、物理目录及稀疏流独立复跑逐字节一致。原绝对硬差 579 / 4096 保留，静态同图沿用既有感知结果，人工未验；不进入④，不改产品默认。

**R5 × R1 双实体交叉（[桥接协议](<reports/e2-r5-20261212/R1_CROSS.md>)、[原档](<reports/e2-r5-20261212/cross-01/>)）。** M4/MoltenVK 冻结 `01ecc449…`，四臂共用 R5 双实体目录桥接，不能跨批与 R6 拼分位数。相对旧固定/稀疏路径，静态 32、慢移 544 组逐位相同；仅说明等价，不消除 B 的视觉失败。四进程 154,624 行含预热，2,048 回执。固定全屏 / 稀疏全屏 / 固定分类 / 稀疏分类的最慢联合 p95 依次为 5.456 / 5.021 / 7.471 / 7.519 ms。按 8 场景×两序×设备及 K8/K32 共 48 个同条件比较，在固定和稀疏提交下引入分类均 48/48 回退，增量中位数分别为 2.162 / 2.088 ms。稀疏分类相对固定全屏仅 4/48 改善，全部来自远景。保留实验路径，不推荐双实体使用分类；未测多实体稀疏提交。

**执行状态：** ③-R 的 R0–R6 与双实体交叉已测，未放行④，产品默认不变。每步记录复跑入口、基线与缺项。登记、独立代码审阅、复核与集成由 lead 负责，中高复杂度实现与实验由 GPT-6.2 Sol（`max`）负责。

## 当前里程碑：M1 尚未交付

当前大岛仍用 **CPU MeshCell 贪婪矩形／模板三角形 → GPU 共享几何页 → 不透明逐 Cell 绘制 → G-Buffer**。[实际绘制路径](<crates/voxel_render/src/gpu/scene.rs>)是迁移期间可运行的参考，不是与实体局部 64-Tree 无网格前端并列的产品路线。**D1–D5 是旧网格 DEMO 的阶段编号，不对应 M1–M3；尤其 D3 的驻留实测不代表 M3 特效落地。**

| 正式目标 | 已有且可复用 | 尚未完成／不能据此声称 |
|---|---|---|
| [M1：核心通路](<RENDERING.md#m1>) | 实体局部坐标、Camera-Relative 与 Reverse-Z。独立 [GPU 树切片](crates/voxel_render/src/gpu/tree64/mod.rs)已绘出单实体；M4 / MoltenVK 九视图，B 对独立几何参考 33,557 个像素全部在协议内。 | 原 MeshCell 实际硬件光栅与理想几何存在 144 个像素差异，三方严格门未过；未替换大岛主路。双遍 HZB、远景软光栅、64-bit V-Buffer、Tile 分桶、RDG 均未形成完整 M1。 |
| [M2：动态与合流](<RENDERING.md#m2>) | **仅网格路径**已验证单实体跨 Cell 发布：按字节预算上传，切换前保留完整旧版，GPU 完成后整组启用并安全回收。 | 这不是 CoW 树根表或跨实体拆合事务。树上的动态编辑、装饰合流、精确运动矢量也未验收；两帧在途不等于三队列。 |
| [M3：高级光照与特效](<RENDERING.md#m3>) | 现有调色板和简单方向光只用于显示与回归。 | VSM、MegaLights、GI／反射缓存、腔体液体、透明合成及尾焰连续碰撞均无主路径验收。 |

**M1 下一项决策**：原定 MeshCell、树、几何参考三者必须逐像素一致。实测同面同材像素的原网格/参考差值 `4.5307e-5`，超过两倍深度门槛，另有覆盖相反的像素，不能仅改树满足三方。需明确连续几何语义与硬件光栅语义的验收关系，或统一两前端的覆盖/深度；未决定前保留原门禁失败。[正式回放与审计](reports/storage16-tree-m1-20261209/REPORT.md) · [原验收步骤](<crates/voxel_render/PLAN.md#m1-slice>)。

**CPU 存储原型已测**：[严格均质 / Chunk16 CoW / Brick4 净脏追踪](crates/voxel/CPU_STORAGE.md)已通过存储与独立旧模型校验。11 个 release 进程共 5,280 笔正式编辑；保留 3 代时，密铺与稀疏的五实体稳态申请峰为 575.17 / 196.45 MiB。部分负载尾延迟与扫描退化，故 `32³` 默认未换。这里测的是 CPU 发布，不是 GPU 首绘。[全部结果与原始样本](reports/storage16-tree-m1-20261209/CPU_RESULTS.md)。

**同闸架性能对照（M4 / MoltenVK，1152×768）**：拆除 120 格，CPU 几何就绪的 p50 网格约 1.51 ms、树约 0.25 ms；保持开闸、固定相机时，无读回离屏每帧 p50 网格约 0.18 ms、树 5.08–5.09 ms。两者是一次编辑与每个可见帧的不同成本，不是编辑到呈现延迟。闭闸反序结果、工作量及设备时间戳单列在[检修闸架实测](reports/gate-mesh-tree-perf-20261209/REPORT.md)。

**为何树持续绘制慢**：同闸架开闸时，GPU 一帧接受 225.6 万条代理射线，做约 218.5 万次轴邻查询，其中 86.1% 最后拒绝内部面。实测旁路在该静态夹具上不改变任何像素输出位，预标记必封闭面并收紧代理盒，把同轮设备区间由 4.89–4.94 ms 降至 2.11–2.12 ms。此实验不含编辑到呈现；动态负载及其像素差异见下段。[归因、反序消融及适用边界](reports/gate-dda-rca-20261209/REPORT.md)。

**动态机械回放（2026-12-10）**：新增 256×64×64 船体与 30 动件，远景/擦桁架/穿舱/180° 甩头四阶段。每 3 帧进行一次净变化 12–30 个 Brick4 的真实编辑；各候选实际绘制 1440p G-Buffer 与三级 1024² 动态 CSM。九个进程核对相同输入带；M4/Vulkan 上一圈 600 个正式帧的 GPU 总 p99：网格 **4.44 ms**、原盒树 **139.54 ms**、紧盒树 **66.86 ms**。两种树在四个整图审计帧有差异，不作无损等价或产品达标结论。[正式报告、画面与复跑](reports/mechanical-replay-20261210/REPORT.md)

**下一项实验（未实现）**：按 [Opus 5.5 评审后的 HDDA 方案](crates/voxel_render/HDDA_EXPERIMENT.md)验证实体内首交，主视图与三级 CSM 使用同一内容版本；以相同剔除条件和输入带对照逐砖 DDA。M4 的研究去留线不改变桌面产品目标或既有失败记录。

**平台边界**：M4 / MoltenVK 有网格基线、单实体像素验证与多实体动态游戏负载；没有全岛树渲染帧率，RTX 4060 / RX 7700 XT 的终版 1440p 60–90 FPS 尚未实测。

## 已验证的网格迁移基线（2026-12-08）

**D3 首步已在实际 MeshCell 路径运行。** 单实体几何差量按预算上传，GPU 完成后整组启用，退休页按真实完成回收。固定大岛 17,684 Cell 全部驻留；本机硬件 Vulkan 窗口与离屏各验证了 24 次跨 Cell 编辑。不是完整 D3–D5 或桌面独显认证。[GPU 实测、失败对照与复跑命令](<reports/gpu-residency-vulkan-20261208/REPORT.md>)。

## 本机前台编辑：保持串行默认（2026-12-08）

在固定大岛、60 Hz 内屏、双帧在途的 Vulkan 窗口，用同一 release 产物做了八组交叉对照；960 次单格或跨四 Cell 编辑均完成版本与实际像素验证。四 Cell 有界并行把请求到 CPU 发布 p95 从 12.17/12.12 ms 降至 6.90/7.10 ms，但请求到首次 `present()` 的 p95 两轮分别是 **50.36→50.26 ms、50.11→96.04 ms**，未达到预先约定的采用门槛。默认保持串行；候选通过 `--gpu-foreground candidate` 对照。959/960 次在请求帧 N 的 N+2 首绘新版；这是网格基线的观测，不是树前端已实现。该报告建议跟踪上传完成、prepare 启用、首次绘制及队列等待，不把 `present()` 叫作扫描输出，也不将上一轮 75 Hz 的逐帧诊断混入本轮。[实测、失败与复核](<reports/foreground-edit-vulkan-20261208/REPORT.md>)。

## 本机 GPU 基线（2026-12-08）

- Apple M4 / MoltenVK 1.4.2，非 wgpu Metal。2560×1440 内部渲染；显式 1280×720 窗口为 75.31 FPS（75 Hz FIFO），完整离屏为 90.21 FPS，均为单独的 120 帧无逐帧读回吞吐窗。固定相机、固定姿态，不外推到移动、其他 GPU 或后续效果。
- 两种模式均为 5 个共享几何页、10 MiB backing 高水位，并非实占 VRAM。24 次编辑均在请求的下一帧绘制并读回新材质；窗口编辑至首次 `present()` 调用 p50 / p95 / p99 为 40.936 / 44.572 / 45.104 ms，不是 scanout。
- 以下 2026-10-21 及更早记录保持其原代码和硬件口径，不能覆盖上面的 GPU 新基线。[第二轮 CPU 报告](<reports/acceptance-20261021-recheck/REPORT.md>)；[首败报告](<reports/acceptance-20261021-final/REPORT.md>)。

## 历史归档：旧 DEMO 的 D 系列计划与验收

以下至文末按各节日期阅读。原文中的“当前”“目标”“下一步”指当时的网格路线；CPU Greedy、Forward+、手工 Pass 等旧设计只作迁移／回归资料，不定义新的产品里程碑。

## 0. 第二轮独立复验（2026-10-21）

- 仍为分支 `fix/voxel-demo-scheduling` / HEAD `c120cc7fbcf169fc4fe66a8225855ea818a2de5a`；唯一测试/benchmark/docs 写者，无生产改动、budget提升、缩fixture、Git写操作或workspacefmt。共同编译输入相对首轮仅 [input_view](<crates/voxel_render/src/scene/input_view.rs>) / [staging](<crates/voxel_render/src/scene/publication/staging.rs>) / [artifact测试辅助](<crates/voxel_render/src/scene/artifact.rs>) 三文件变化；Entry仅持Arc<ActiveBoundary>，page共享payload，staging原循环累计必要boundary bytes供O(1)预付。新冻结145个源码/config，文档另列；首败22文件指纹末尾不变。[指纹与差异](<reports/acceptance-20261021-recheck/source-changes-from-first.json>)。
- 指定命令全部串行exit0：严格Clippy；release runtime **24**、scene CPU **107**（scheduler32/kernel8）、public **9**、root lib **54**、GPU **1** 实际Apple M4/Metal64×64；无0test/skip冒充通过。GPU固定打印build=debug，以Cargo --release为准。新Cargo JSON `fresh=false`，binary SHA-256 `497e35be38019b94d03273bb97e6435bdda5f8ee2dc9985a1f3f9c446b591235`，不沿用旧binary/成绩。[门禁exits](<reports/acceptance-20261021-recheck/validation-exits.log>) / [artifact](<reports/acceptance-20261021-recheck/artifact.json>)。
- runtime再次确认岛 **20,742** +4×24=总 **20,838非空block**；4096×3072×120vox=512×384×15m、seed24301。完整收敛最终geometry **17,684 Cells**，不是block数；published_groups20,838。Scene512MiB与scheduler snapshot16MiB/scratch4MiB/result64MiB未变；宿主cell/page/empty既有65,536，不能混称在通用default empty4096下运行。

| 本轮直接binary运行 | 首次真实CPU convergence s | 稳定窗 s | loading总 s | time-l peakRSS B |
|---|---:|---:|---:|---:|
| stationary/60Hz | 41.309197 | 2.001049 | 43.310246 | 2,059,452,416 |
| moving/60Hz | 41.142145 | 2.002355 | 43.144500 | 2,219,425,792 |
| far-origin moving/60Hz | 41.186300 | 2.011912 | 43.198212 | 2,245,607,424 |
| stationary/unpaced | 28.189930 | 2.000218 | 30.190147 | 2,334,851,072 |

- 全部exit0，完整运行convergence_certified=true；stationary120ticks smoke也exit0但未收敛。表中loading不含生成/setup；本轮生成约1.63–1.66s，stationary首次CPUvisible0.057314s，不是GPU首帧。五阶段loading/stable/overall p50/p95/p99/max、main wall/worker累计、原始stdout/stderr/time与quota/highwater/terminal详见 [完整新报告](<reports/acceptance-20261021-recheck/REPORT.md>)。stationary stable total_main p50/p95/p99/max=7.864319/9.437183/9.961471/11.988417ms，不能用loading低耗时遮挡；moving/far各1个pacing overrun。
- 四个完整运行终态scheduler/host/runtime工作均排空、blocked=None，周期日志无预算阻断观测（不证明采样间从无短暂backpressure）；Scene分项usage/highwater未插桩。normal COUNT1/epochCOUNT8、unknown Model bytes=None不等于RSS硬界。25mesh计费回归geometry26,259,614B / boundary21,744B / retained69,536B且最终0，仅测试夹具，不是大岛估计。
- 所有本会话jobs已收集，测量无并发编译/tests；全系统ps受权限拒绝不可独立核验，未手动重试或绕过。1Hz采样RSS unavailable，time-l RSS B与peakfootprint分列。camera源码/单测支持可见性/距离/公平性，runtime仍not_runtime_verified，moving完成不是逐priority trace验收。CPU atomic≠D3 GPU upload/active；Metal≠Vulkan；不宣称GPU大岛性能。

## 0a. 首轮统一验收历史（2026-10-21，失败原样保留）

以下为边界轻量化前的真实首败，不能当新版本结果，也不因第二轮通过而抹除。

- 分支 `fix/voxel-demo-scheduling`，HEAD/基线 `c120cc7fbcf169fc4fe66a8225855ea818a2de5a`；所有生产者停止后由唯一成员机械修 lint、冻结源码并严格串行执行，不改变参数或语义。[逐处机械修正](reports/acceptance-20261021-final/MECHANICAL_CHANGES.md) / [源码冻结指纹](reports/acceptance-20261021-final/source-freeze.json)。
- strict lib no-deps clippy `-D warnings` 最终 exit 0；release runtime **24**、scene CPU **105**（scheduler **32**、kernel **8**）、public publication_integrity **9**、完整根 lib **54**（Demo **46** + host **6** + island/root **2**）均 0 failed/ignored。GPU 场景 **1** 项实际 Apple M4/Metal 64×64 执行、非 skip；不是 Vulkan 或 GPU 性能验收。JSON release 示例构建及 diff check exit 0。[命令及退出码](reports/acceptance-20261021-final/validation-exits.log)。
- runtime 独立确认当前 fixture：**4096×3072×120 vox = 512×384×15 m**、4 载具，岛屿非空 block **20,742**，总 block **20,838**，不使用旧小岛数据。
- 120 ticks stationary/60Hz smoke exit 0，但没有 CPU convergence，不能认证收敛。完整 stationary/60Hz/timeout120/stable2 在 36.359837 秒的周期采样出现 `ResultBytes required=537208188 > limit=536870912`，直到 120.006291 秒仍 `converged=false`，exit 1、stable 0 秒；总发布 Cell 15,026（岛屿 14,930 + 载具96）。这是 **Scene CPU 请求容量**，不是 scheduler 64 MiB result 限额，亦不是 RSS。
- 首次 CPU 可见：smoke **0.050923 s**，完整 stationary **0.058315 s**（均为生成与 setup 后 loading wall；无 GPU 首帧含义）。真实 `/usr/bin/time -l` peak RSS 分别 **1,813,430,272 B** / **1,766,785,024 B**；1Hz sampled RSS 因 ps 权限拒绝 unavailable，不能拿采样当真峰值。
- stationary loading/overall 主阶段 total_main p50/p95/p99/max **6.422527/7.471103/8.650751/23.581375 ms**；stable 无样本。完整五阶段三 phase 表及 main wall/worker 累计区分见 [报告](reports/acceptance-20261021-final/REPORT.md#5-时间rss-与五阶段测量)。headless 无 GPU，tick 不是 GPU frame。
- 原 Scene **512 MiB** 未改；Scene 默认 empty **4096**，本次大岛宿主既有 cell/page/empty 覆盖均 **65,536**，本轮未修改；持久 input view owner 保守重计纳入 Scene ledger，但当前 stdout 无 Scene 分项 usage，不能精确归因 owner 占比或宣称泄漏。原始 [失败 stdout](reports/acceptance-20261021-final/converge-stationary.stdout.log) / [time 与错误](reports/acceptance-20261021-final/converge-stationary.time-stderr.log) 完整保留；最小复现见报告。moving/far-origin/unpaced **未执行**，不是跳过通过。
- `extract` 是明确 blocking compatibility；正常 runtime 的 `extract_with_camera` 走 Background discovery/closure/sort/freeze。同 config 旧 frozen revision 单调发布合同保持；unknown ModelVersion normal COUNT1 / epoch COUNT8 / bytes=None 不是 RSS 字节硬界。moving 排序有源码/单测证据，**没有 moving runtime 验收**。
- 实测环境 Apple M4/10逻辑核/16GiB/macOS27.0.1，Rust1.101 nightly；实际 worker4、总 stack8MiB，stationary 终态 runtime tasks 均0；smoke 终态尚有1个后台准备任务，随后进程正常退出。所有本会话 jobs 均收集；系统级 ps 被环境拒绝，无法独立列全系统进程，未绕过权限。禁止据此宣称 Vulkan/D3/GPU性能或完整大岛收敛已通过。

以下 §1–§3 为 **2026-10-20 文档/历史快照**；其中“本轮”“当前”“待测”均指当时，不覆盖上方 2026-10-21 统一结果。保留旧夹具与边界，不抹除历史。


## 1. 当前判断

**本轮状态口径**：当前工作基于分支 `fix/voxel-demo-scheduling` 的基线提交 `c120cc7`，实现由多名成员并行修改。本次只修正文档，没有运行构建、测试或性能测量。下文带命令及结果的历史记录仅证明其当时夹具、设备、后端和构建配置；“源码已有入口”不等于本轮集成已通过。

| 项目 | 当前源码观察与状态 | 本轮验证结论 |
|---|---|---|
| 场景规模 | 当前大岛 4096×3072×120 格 / 512×384×15 m，4 载具；[生成器](src/demo/island.rs) | 未独立运行确认非空 block；20,742 是用户参考值 |
| 输入与后台准备 | [输入模块](crates/voxel_render/src/scene/input.rs) 已有中心+六面七 slot 冻结，按 slot/Chunk 保守计量；[调度器](crates/voxel_render/src/scene/scheduler.rs) 已有 prepare/localize/plan 后台阶段及完成通知推进 | 本轮实现中，待集成测量；旧主线程局部复制/预扫描记录不描述新路径 |
| CPU 发布与配置迁移 | [产物](crates/voxel_render/src/scene/artifact.rs) 已有 Uniform/Runs/dense 精确中心与 halo 平面；[发布层](crates/voxel_render/src/scene/publication.rs) 与 [staging](crates/voxel_render/src/scene/publication/staging.rs) 已有冻结校验和独立 CPU epoch 接口 | 历史 D2.5 CPU 回归保留；新 staging/存储/预算重构待集成，不证明 D3 GPU 上传协议 |
| 场景限额与加载策略 | [场景层](crates/voxel_render/src/scene.rs) 默认 Cell/页水位/空 Cell 限额均 4096，`LoadingMode::{Progressive, ClosedGroups}`，CPU 请求容量预算默认 512 MiB；[大岛宿主](src/demo.rs) 覆盖 Cell/页水位到 65,536 | 新 empty 限额、加载模式与宿主字段仍需集成核对；数量限额不是每帧配额，CPU 请求容量不是 RSS |
| 收敛测量入口 | [options](src/demo_host/options.rs)、[metrics](src/demo_host/metrics.rs)、[headless](src/demo_host/headless.rs) 已新增固定 tick 冒烟/稳定 wall-time 收敛模式、可选 60 Hz pacing、分阶段直方图和采样 RSS | 本轮实现中，未执行；headless 没有 GPU，tick 不是 GPU 帧，采样最大 RSS 不是真实峰值 |
| 当前大岛验收 | 收敛、首次可见、CPU/GPU 帧耗时、编辑延迟、峰值内存、GPU 上传/驻留 | **全部待统一串行 release 实测；旧 33 Cell/456 Cell 记录均不可替代** |

最终产品仍仅桌面 Vulkan；当前本机环境为 Darwin 27 / arm64，历史 Apple M4 / Metal 仅开发与功能验证，不是 Vulkan 验收。实际设备、OS、后端和配置须在下一份报告中重新采集。

项目已建立 D1 多实体 LOD0 运行入口，以及 D2 的一致局部输入、精确几何内核、有界重建、分页进展与冻结提交组。已有体素快照、局部变更描述及旧原型继续作为迁移材料；尚无 D3 的预算上传/共享几何驻留、完整 LOD/透明闭环和 Forward+ 多光源运行时。

当前按 D1–D5 推进 DEMO，长期游戏架构与研究目标统一见 DESIGN，不在本文重复维护另一套路线。已有原型用于迁移和回归对照，不要求保留旧 ABI 或所有权模型。

## 2. 现有能力与差距

| 范围 | 原型现状 | 迁移要求 |
|---|---|---|
| 存储 | 32³、稀疏模型、Uniform、COW 与版本日志 | 统一 Brick 表示、容量升级、事务成本和快照预算 |
| 形状 | 几何模板、邻接与四态遮挡 | 独立参考验证，明确材质界面语义 |
| 网格 | 区域平面重建、贪婪矩形、模板展开 | 位掩码快路径、异形差集、Cell 合并、稳定键和几何簇 |
| 调度 | D2 有界真实 worker、背压/取消、冻结组与分页、帧截止策略已接宿主 | 后续接通 D3 上传/驻留和 D4 需求反馈，测量帧时间与峰值内存 |
| GPU 资源 | 整组创建上传、代际状态结构 | 共享页、容量复用、上传预算与真实提交回收 |
| 可见性 | 区域矩形 compute 剔除与 indirect 原型 | GPU 场景表、簇剔除/LOD、两阶段 Hi-Z、多视图间接绘制 |
| 光照 | GBuffer 哈希色与 resolve | 三维 cluster 光源列表、PBR、阴影与 HDR 前向着色 |
| 材质 | 新路径主要按 Opaque 处理 | Opaque/Masked/Blend、深度/阴影/颜色一致 |
| LOD | 膨胀降采样与距离选择原型 | 非零区域正确、halo、屏幕误差、接缝与驻留 |
| 集成 | D1 游戏层场景与手动宿主、固定路线、逐实体构建计数 | D2–D5 有界编辑、构建、上传及加载卸载闭环 |
| 游戏级分层 | 旧方案与部分基础 crate 可供迁移核对，未按新契约验收 | LogicWorld/RenderWorld、统一权威入口、按需网络、手动 tick/帧调度 |
| 装饰/部件 | 不属于本 DEMO 实施与验收范围 | 长期契约见 DESIGN §2.1，后续另行实现 |

仍待修复的原型风险：非零区域 LOD 读写坐标不一致；旧增量重建有重复平面任务和全局键重编码。D1 已修复模板键索引截断，并接通矩形/模板实例变换与世界法线。D2 新路径采用独立 Cell、局部键、唯一有向平面内核和有界调度，不消费旧增量缓存；这些修复不代表旧原型路径也已改写。

旧性能数字不作为新架构基线：已有 rebuild_full 和单区域 oracle 的工作量不一致，需要统一测量范围。

### 2.1 DEMO 目标与实施边界

完成 [DESIGN §10.1](DESIGN.md#101-最小渲染-demo) 定义的可重复、多实体、可漫游渲染 DEMO，而不只是将现有示例拼接成能显示画面的程序。复用体素事务与不可变快照、矩形和模板几何、Vertex Pulling、剔除及测试基础；重构围绕 Entity → MeshCell → MeshArtifact → GPU 驻留 → 绘制的运行时，不继续将主要管理逻辑堆在示例中。

- 固定 seed 生成大小实体、不同密度及透明材质，记录尺寸、分布、材质、初始相机和可重放路线。自由飞行相机无碰撞，明确 FOV、裁剪面、速度、窗口变化及大坐标视点行为。
- 实体位姿与局部内容版本独立；平移、旋转不触发体素重网格。构建和上传期间保留可用旧代，首次显示优先提供可用粗 LOD。
- 构建按可见性、屏幕误差和等待时间调度；请求、在途任务、快照、结果、上传及 GPU 驻留均有预算，停止编辑和相机运动后最终收敛。
- LOD 按屏幕误差选择并带 hysteresis，提供未就绪级别回退；同级 Cell 与混合 LOD 边界必须验证几何位置、覆盖和表面所有权。
- 透明至少实现按视图排序的普通混合，覆盖不相交、相互穿插及多层表面，明确排序粒度和近似限制；alpha blending 本身不代表排序要求完成。

本 DEMO 仅实现体素实体渲染闭环，不实现装饰管线；装饰资产加载、共享网格实例、挂接、占用、24 朝向变换及精细碰撞均不属于 D1–D5 的实现或验收要求，也无需为 DEMO 提前冻结装饰锚点和占用表示。相关长期契约保留在 DESIGN §2.1，后续另行实施。

完整联网、机械物理、腔体液体、粒子、TAA/GI，以及全部 Hi-Z、Clustered Forward+ 研究不是本 DEMO 闭环的前置条件。该顺序不删除 DESIGN 中的长期目标，也不允许将旧 GBuffer 哈希色路径标为 Forward+ 完成。DEMO 消费到的体素形状、材质、边界及生命周期语义仍必须正确，不以阶段实施为由静默退化。

### 2.2 DEMO 实施过程

先冻结实体身份、坐标、Cell 输入/产物和 GPU 句柄契约，再打通多实体 LOD0 的运动、构建、上传与卸载闭环，随后接入完整 LOD 和透明验收。阶段之间按明确输入和提交边界协作，不引入自动任务依赖图或 RenderGraph。

| 阶段 | 状态 | 实施内容 | 阶段通过条件 |
|---|---|---|---|
| D1 多实体与空间契约 | 已实现，功能验收通过 | 实体注册/删除、generation、Cell-local/Entity-local/World/View、刚体位姿与局部几何分离；固定场景、相机及路线 | 生命周期/空间/内容测试、GPU 法线与覆盖读回、固定路线及实际窗口恢复通过；质量门禁和平台限制见 §2.4 |
| D2 Cell 与有界构建 | D2.1–D2.5 CPU 路径有历史实现/局部回归；当前大岛重构实现中、待集成测量 | 一致 Cell+halo、完整产物及精确差集；有界 worker、冻结输入、最小边界提交组、接收/发布双校验、有界分页及本帧/延后策略 | 乱序、持续编辑、空删除及 ID 复用回归；跨页边界原子切换；固定预算 513 Cell 构建/删除收敛；GPU 上传后校验实际接入留 D3 |
| D3 GPU 驻留闭环 | 待开始 | 通用渲染层共享几何页与容量复用；按字节/时间预算分批上传；active/building、generation 句柄、在途表与帧资源隔离、完成信号驱动延迟回收 | 未完成上传不可 active；替换时旧代持续显示；上传中卸载及反复加载/销毁不泄漏，不复用 GPU 在途范围；active/building/retired 总驻留有界 |
| D4 LOD 与流式闭环 | 待开始 | 先修复非零/负区域读写坐标；定义几何误差与屏幕误差选择，接入 hysteresis、粗级优先、缺失级回退及需求反馈；实现并验证同级/混合级边界方案 | 不同尺寸实体选择合理；阈值往返稳定；薄结构/孔洞误差有记录；边界以独立几何参考验证，不以膨胀占据或截图代替；相机停止后收敛到期望 LOD |
| D5 透明与端到端验收 | 待开始 | 接通材质分类、透明界面规则、按视图深度排序和明确 alpha 约定；加入透明测试组、逐实体/Cell 指标、固定路线及压力回归 | 不相交、多层、相交透明结果符合排序/近似契约；相机漫游与实体运动期间无后台构建/上传导致的永久空洞；生命周期、收敛与资源预算测试通过并有实测记录 |

D1–D3 先完成 LOD0 闭环，不代表可以跳过 D4。相关路径迁移时一并处理 §2 的已知风险，特别是模板键截断、旋转法线、全局键重编码和重复重建；修复须有针对性回归测试。异形或透明接触面不能直接沿用“不为空即遮挡”的规则。

#### D1 多实体与空间契约：详细计划

**输入与边界**：以现有模型快照、矩形/模板绘制和飞行相机为迁移材料，先建立多实体 LOD0 场景。可暂用旧 buffer 上传适配，但场景实例只引用几何句柄，不固化每实体独占 buffer 的所有权。无需先实现联网、完整物理或通用 ECS 框架。

| 子任务 | 实施内容 | 产物与检查 |
|---|---|---|
| D1.1 身份与生命周期 | 区分逻辑身份、渲染句柄和 Cell 身份；渲染槽位携带 generation；建立显式映射及注册、位姿更新、内容更新、删除操作 | 生命周期接口及状态测试；删除后旧句柄无效，槽位复用不复活旧实体；位姿消息可合并，创建/删除不可丢失 |
| D1.2 单位与坐标 | 固定 1/8 m 换算边界；区分网格整数、网格顶点与米制世界坐标；明确实体局部原点、法线和相机相对坐标 | 坐标契约及转换测试；取消以放大相机替代真实尺度的做法；非零/负坐标和远离原点场景保持相对位置 |
| D1.3 位姿与内容分离 | 为体素实体分离位姿更新与内容 revision；内容编辑产生重建需求，平移/旋转只更新实例状态 | 独立更新入口及计数测试；连续运动不改变内容版本或局部几何，不触发重网格 |
| D1.4 场景与边界 | 维护体素实体整体边界及 Cell 局部边界，先实体后 Cell 做 CPU 视锥参考；内容变化更新局部边界，位姿变化更新世界边界 | 连续平移/旋转仅更新实例和世界边界；旋转法线与剔除正确；可见几何不因错误边界被裁掉 |
| D1.5 可重复宿主 | 将管理逻辑放入所属模块，示例仅配置场景并手动驱动；固定 seed、大小/密度组合、运动脚本与相机路线 | 场景配置和重放入口；运动按模拟时间求值；明确 FOV、米制速度、裁剪面、缩放窗口及最小化恢复行为 |

**职责与交接**：游戏层拥有模型、运动脚本和提取边界；体素适配层拥有 Cell 坐标及局部内容映射；通用渲染层消费实例变换、边界与几何引用，不反向依赖 voxel。交给 D2 的输入是带实体 generation、内容版本和 Cell 身份的不可变内容需求；交给 D3 的实例身份不随几何替换改变。

**验收门槛**：记录每实体构建次数，证明仅位姿变化不重网格；覆盖注册/删除/复用、正负坐标、旋转法线与边界、窗口变化及固定路线重放。实体接触或重叠时保留各自边界。加入变换、内容更新与构建计数指标，不等待 D5 才接入。

**D1 实测后冻结**：CPU 平移和旋转分别使用 `DVec3` 与单位 `DQuat`，只接受连续刚体变换；不支持实体缩放、镜像和剪切，拒绝非有限位姿和非单位旋转。验收范围为世界坐标各分量绝对值至 10⁹ m、相机远面 512 m；GPU 提取先用 f64 相减相机位置、旋转 Cell 原点，再转 f32，不先转换绝对世界位置。更大坐标范围未验收，不承诺无限精度。装饰相关决策不属于本阶段。

**D1 已确认的体素尺度契约**

- 单格固定为 1/8 m，体素存储、编辑、Brick/Cell 寻址仍使用整数网格坐标；32³ Brick 边长为 4 m。
- 网格顶点可包含异形所需分数坐标，进入世界空间时显式换算为米，不再通过放大相机距离模拟尺度。

D1 的数据与变换测试覆盖单格/Brick 米制尺寸、负坐标、实体旋转及逆变换，验证位姿变化不改变体素局部内容；不要求装饰挂接、占用或离散朝向测试。

**实现入口与交接**：`bootstarp_render::scene` 管理逻辑 ID 到渲染句柄的映射、generation、刚体位姿和世界边界，不依赖 voxel；`voxel_render::scene` 管理独立 `CellCoord`、`GridVertex`、不可变 `ContentRequest` 和 CPU 几何仓库；`voxel_render::gpu::scene::SceneRenderer` 按几何句柄缓存上传资源，实例不拥有 buffer；游戏层 `isleward::demo` 拥有模型、脚本和提取，`demo_host` 显式驱动提取、构建和绘制，示例只调用运行入口。

当前采用同步受控提取，不引入消息队列；注册/删除为立即执行的显式操作，不会被位姿覆盖。内容请求携带实体 slot/generation、revision、不可变快照和 Cell 身份；未发布需求可重试，晚到旧 revision 或已删除 generation 的结果不能发布。几何替换不改变实例身份。`builds` 在实际 CPU 构建入口计数，发布不伪造构建次数。内容变化目前完整重建该实体的 LOD0 Cell，构建与 GPU 预算、增量调度和完成信号回收留给 D2/D3。

**原 D1 回归夹具**：seed 为 `0x5eed`；5 个实体共 33 个非空表面 Cell，包含 8³ 稠密小实体、40×12×8 稠密/15% 稀疏实体、单格斜坡和接触/重叠运动组合，局部内容跨正负 Cell。参数由 `scene_specs()` 定义，保留 `Demo::new` 供测试使用，不再是窗口默认场景。

**当前默认大岛源码（2026-10-20，只读核对，未完成运行验收）**：[岛屿生成器](src/demo/island.rs) 的 `ISLAND_SIZE` 为 **4096×3072×120 格，即 512×384×15 m**；seed 为 `0x5eed`，每格 0.125 m，无实体缩放。该尺寸是生成包络而非精确占据边界。场景有静止空岛与 **4 架**独立飞行载具，载具声明包络为 72×96×24 格（9×12×3 m）。用户提供的 **20,742 非空 block** 仅作待核对参考，须由稳定实现的独立大岛运行确认，本文没有将其记为本轮实测。

源码航线半轴依次为 (160,104)、(184,120)、(208,136)、(232,152) m，角速度 0.025、0.0295、0.034、0.0385 rad/s，基准高度 9、11.5、14、16.5 m，起伏 ±1 m。相机复播角度为 `-0.95 + time*0.008`，水平半径 536 m，高度 `160 + 12*sin(time*0.08)` m，朝向 (0,0,3) m；自由移动速度为 40 m/s。具体相机投影以 [相机实现](src/demo.rs) 为准，后续报告须记录实际 FOV、裁剪面及视口，不沿用旧小岛参数。位姿按绝对模拟时间求值，不改变内容版本。

[窗口宿主](src/demo_host.rs) 初始和逐帧更新均使用 `BuildDeadline::Deferred`，不再使用首次阻塞排空作为大岛启动语义。固定重放步长 1/60 s，窗口重放按成功呈现次数推进；零尺寸暂停、恢复目标和投影。`R` 切换复播，左键捕获，WASD/Space/左 Shift/鼠标控制，Esc 释放。展示色板、定向光与天空不代表 PBR、阴影、透明座舱或尾焰粒子完成。

**历史旧小岛验证（512×384×120 格 / 64×48×15 m，不适用于当前大岛）**：十亿米原点 headless 和窗口各复播 120 帧通过；494 个 Cell 构建任务全部完成，最终空岛 360 个非空 Cell、每架载具 24 个，共 456 个。首次构建允许阻塞等待，未提高既有硬预算；空岛 `builds=13` 为分页构建入口计数，四架载具各 1 次，复播后均不增加，空岛保持静止、各载具 120 次位姿更新，构建占用归零。Apple M4 / Metal、debug、初始物理视口 2560×1600、scale factor 2，几何上传共 5 次，resize/零尺寸/最小化恢复检查通过。用户提供的原生窗口截图确认地表、停机坪、树和四架载具可辨认；俯视取景遮挡大部分悬垂岩体，不能据此宣称侧面轮廓已视觉验收。系统截图命令因显示器捕获不可用而失败，未新增离屏截图工具；Vulkan、优化性能和物理 RSS 未测。新增测试覆盖三种视口全岛包络取景、远原点相机复播确定性、载具航向及运动不改内容版本。

**面边框调试**：`L` 按键切换表面线框叠加，忽略按键重复事件，默认关闭；矩形为黄色，异形三角形为品红。显示实际三角形边（含矩形对角线），不是逐体素网格或仅轮廓描边。复用已有几何与深度，仅首次开启创建调试管线，不重建、不重新上传模型；填充完成后叠加全部可见 Cell，隐藏面受深度遮挡。GPU 读回回归覆盖两种几何路径的开/关往返、关闭后原图逐字节恢复和上传计数不变；`--window-check` 在第 20 帧开启、第 60 帧关闭。上述 64×48 m 旧小岛仅属历史功能夹具，不作为当前 512×384 m 大岛的规模验收。以下命令可作运行入口参考，但运行当前代码会使用当前场景；旧 120/600 固定 tick/帧结果不能外推。

```text
cargo run -p isleward --example d1_demo
cargo run -p isleward --example d1_demo -- --replay --frames 120 --window-check --far-origin
cargo run --release -p isleward --example d1_demo -- --headless --frames 600 --far-origin
```

#### D2 Cell 与有界构建：详细计划

**输入与边界**：消费 D1 的实体身份与不可变内容投影。先实现 LOD0 的 Cell 完整构建和发布协议，再允许 D4 增加 LOD 需求；不把旧的扩大 merge-region 和全局键重编码作为新接口。CPU 构建产物不得持有 Device、Queue 或可变 World。

| 子任务 | 实施内容 | 产物与检查 |
|---|---|---|
| D2.1 Cell 与一致输入（已实现） | 独立 Cell 类型，边长从当前 Brick 配置派生；ChangeJournal 精确边界投影/跨版本块日志保守六面失效；固定同版本中心与 halo，记录 generation/内容/配置依赖 | `CellInputBatch` / `CellBuildInput`；正负跨界、快照隔离、历史缺失全量及 generation/config 回归通过；真实快照驻留计量待 D2.4 补齐，不以估算冒充硬预算 |
| D2.2 完整几何产物（已实现） | 不可变纯 CPU MeshArtifact，完整身份/依赖、Cell-local 边界、材质分组、矩形/展开模板三角形及保守簇；空产物正式删除旧几何 | 稳定 MergeKey / Cell 局部 u16 编码、>255 模板键、Cell 合并硬边界、保留未失效 Cell、旧结果拒绝及 GPU 删除读回通过；材质输入显式，旧内核/GPU 对未支持类别明确拒绝 |
| D2.3 内核迁移与参考（已实现） | 可见面位图、稠密局部键、worker 独占 scratch；整数接触平面 arrangement 精确多边形差集/三角化、复用非轴模板与材质界面所有权 | 192 个唯一有向平面遍历；全形状对/六方向/正负跨 Cell 独立解析面积、覆盖、非重叠与绕序验证通过；统计/实际 scratch capacity 接口已提供，不宣称硬预算 |
| D2.4 调度与背压（已实现） | 按实体 generation/Cell/LOD 合并期望状态；独立排队/在途/局部输入/scratch/结果字节与槽准入；可见性、紧迫度与等待年龄排序，接真实 worker 和手动宿主 | 队满保留脏需求；可取消预扫描/采样/平面/组装/原地排序；结果租约背压、超大任务 BudgetBlocked、防饥饿及停止编辑收敛回归通过；正式兼容发布留 D2.5 |
| D2.5 批次与发布校验（CPU 已实现） | 冻结同版本中心/halo，按新旧边界输出建立有向依赖及强连通原子组；接收和发布前重验 | generation/配置不符必拒绝；版本单调；兼容边界可独立切换，互相依赖整组切换；等待起点保留，超时仅提权；实际上传闭环留 D3 |

**职责与交接**：voxel 维护内容和形状语义，mesh 负责纯 CPU 构建，scheduler 负责需求、预算和完成队列，提交协调保留组成员及依赖。D3 消费完整产物与组身份，并在上传后回调发布校验；CPU 构建完成不等于 active。提交组从建批开始计时，跨构建和上传保持同一身份。

**历史阅读规则**：下列 D2.1–D2.5 进展和命令结果均保留原交付快照，含 33 Cell 原 D1、64×48 m 旧小岛、513 Cell/接触链等专用测试夹具；不是当前 512×384 m 大岛的集成证据。当前源码重构以 §1 快照和后续串行报告为准，特别是七 slot 输入/后台 prepare、通知驱动准入、CellStore、empty 限额、LoadingMode 和 staging 预算不能沿用下面的旧实现描述。

以下 D2.1–D2.4 进展与验证保留各小节原始交付状态；旧内核与 CPU 材质拒绝限制已由 D2.3 取代，旧同步适配与提交组缺口已由本页 D2.5 当前状态取代。旧同步输入仍保留整个模型，不能与调度器的局部输入计量混用。

**D2.1 实际进展（2026-10-20）**：`voxel_render::scene::CellInputBatch::capture` 捕获纯 CPU 的同版本模型快照，中心与六面 halo（含空气）使用保守模型 revision；记录实体 slot/generation、形状/几何材质/界面/构建版本、LOD 与合并配置。相邻版本用精确 AABB，跨多版本用块日志保守投影；历史缺失显式 `Full(HistoryMissing)` 并枚举当前与旧 Cell。游戏提取接入历史入口，但 D1 的 `ContentRequest.cells`/`build_content` 仍是整实体同步适配，D2 消费 `inputs.cells()`/`inputs()`，尚无 Cell 部分发布或调度。`retention()` 标明实际持有整个共享模型、提供去重身份且实测字节为 `None`；稠密符号负载估算不是驻留上界，D2.4 硬预算仍须补完整存储计量或有界提取。模块交接见 `crates/voxel_render/PLAN.md` 的 D2.1 节。

**D2.1 实际验证**：`cargo test -p voxel_render --lib scene::input::tests -- --nocapture` 7 项通过；`cargo test -p voxel_render --lib scene:: -- --nocapture` 12 项通过（含 Apple M4 / Metal GPU 场景回归）。`cargo test -p voxel_render -p isleward --all-targets` 通过：151/2 项库测试、4 项确定性集成测试、基准测试模式及示例目标。`cargo run -p isleward --example d1_demo -- --headless --frames 120 --far-origin` 通过，模拟 2 秒、5 实体各构建 1 次/位姿更新 120 次、3960 可见 Cell 样本，明确 `gpu=not_run`。`cargo clippy -p voxel_render -p isleward --lib --no-deps -- -D warnings` 通过；同命令改 `--all-targets` 被未改动的 `bake.rs:665 needless_range_loop` 与 `gpu/scene.rs:221 chunks_exact_to_as_chunks` 阻断，非严格 all-targets 检查仅报这两项及根 manifest 的既有未使用依赖，无新增代码告警。未重新执行全库 fmt 或包含依赖的严格 clippy；已知存储层阻断仍见 §2.4，不屏蔽也不顺带清理。

**D2.2 实际进展（2026-10-20）**：`scene::build_mesh_artifact(&CellBuildInput)` 返回私有字段、只读访问的 `MeshArtifact`，记录完整 generation/Cell/LOD0/revision/config 和中心/halo 依赖；结果不保留模型快照或 GPU 对象。`MeshArtifact::from_mesh` 是 D2.3 内核接入点，验证 Cell-local 米制边界、编码、完整键索引、规范键表及几何范围；稳定 `MergeKey` 身份与每 Cell 压缩索引分离。材质分类表和界面选择按值捕获在 `BuildConfig.materials` 中；旧内核仅支持显式 OpaqueShapeCoverage，非 Opaque/MaterialBoundaries 返回错误，不伪装实现差集或透明界面。每个非空属性组输出一个保守 Cell-bounded 簇及完整矩形/三角形范围，尚无实测簇尺寸/空间细分策略。

`build_cell_artifacts` / `CellArtifactBatch::from_artifacts` 保证失效列表中每个 Cell 都有完整结果，包括空产物；batch 保留基线元数据，不持有快照。`VoxelScene::build_cells` / `accept_cells` / `publish_cells` 实现严格同步适配，在接收和发布检查生命周期、目标版本、配置及提取基线，保留未失效 Cell 的同一 `Arc<MeshArtifact>`，空产物删除旧 Cell 并更新边界。旧 `ContentRequest.cells` 与 `build_content`/`publish` 仍是全量兼容入口，不能传失效子集冒充全量；全量发布补逐 Cell 身份/版本/唯一性/聚合边界验证。Demo 已改用 Cell batch；实例仍只引用几何句柄，通用 render 未引入 voxel 依赖。GPU 适配消费产物矩形/模板与局部键表，尚不支持的 Masked/Blend 分组明确拒绝；当前替换仍整实体重新上传，局部驻留与预算属于 D3。

**D2.2 计量与后续边界**：`ArtifactMemory.payload_bytes` 根据实际数组长度/元素布局计量，`owned_capacity_bytes` 根据实际 Vec capacity 加结构大小计量；batch 单独提供 `owned_metadata_bytes()`。共享产物按 Arc 身份去重，Arc 头、allocator 对齐/开销、scratch 不在这些数字内，`measured_allocator_bytes=None`，不能当物理驻留上界。D2.4 仍须处理输入整个共享模型快照、结果和瞬态 scratch 的真实保守计量。当前严格最新 revision 的同步适配不是 D2.5 的兼容旧结果、持续编辑进展或边界提交组协议。

**D2.2 实际验证**：新增 6 项 artifact 测试，覆盖空产物、未变 Cell 字节/Arc 保留、稳定键、301 个模板键、三 Cell 合并边界、分组/簇/字节完整性、无快照保留、畸形产物与旧结果拒绝。首轮 5/6 通过，查明 `ModelEdit::fill` 为闭区间后保留原 `(0..=64, 0..=2, 0..=2)` 输入，修正为验证三 Cell 及中间无端面的真实预期，最终 6/6 通过。`cargo test -p voxel_render --lib scene:: -- --nocapture` 最终 18 项通过；`cargo test -p voxel_render -p isleward --all-targets` 157/2 项库测试、4 项集成测试、基准测试模式及示例目标通过。GPU 在 Apple M4 / Metal、64×64、debug、POLYGON_MODE_LINE 下验证旋转覆盖/法线、空产物清除旧像素及 Blend 上传前拒绝。远原点 120 帧 headless 命令通过，5 实体各 builds=1/pose_updates=120、33 Cell、3960 可见样本，`gpu=not_run`。库级严格 no-deps clippy 通过；all-targets 严格检查只剩原 `bake.rs:665` 和现在 `gpu/scene.rs:225` 两处旧测试告警（及 manifest 既有未使用依赖提示），本节新增 lint 已修复。新增文件 rustfmt check 与 `git diff --check` 通过；既有文件只格式化改动区域，未重跑全库 fmt 或包含依赖的严格 clippy。未进行 Vulkan、窗口交互或性能/峰值内存验收；D2.3–D2.5 均未提前完成。

**D2.3 实际进展（2026-10-20）**：`scene::CellMesher` 替换新 Cell 路径的旧区域内核，worker 独占可复用 scratch；从唯一 `CellBuildInput` 的同版本中心/六面 halo 读取 38,912 个 Symbol，不读取棱角邻居。稠密完整属性键压缩索引与 u32 行可见位图驱动 Cell 内 CanonicalGreedy，固定 6×32=192 个唯一有向平面遍历、196,608 次接触检查，消除旧区域路径的重复平面枚举。完整轴面才进入矩形合并，绝不跨 Cell；非轴面复用现有精确模板三角形/UV/法线，部分轴面输出差集三角形，经 `MeshArtifact::from_mesh` 进入完整分组/边界/保守簇。旧 CPU 原型仍保留作迁移参考，未宣称其所有路径均已改写。

接触差集基于现有固定形状的精确几何：轴面边界只沿方形边缘和两条对角线，使用二倍整数角点及中心构建四个 1/4 面三角形的平面 arrangement；模板多边形在此 arrangement 上表示为四位集合，集合差后发射分片，包含交叉半面产生的 1/4 差集。它是真正的精确多边形差集/三角化，不是整格遮挡、boxify 或采样近似；输出坐标只有精确可表示的 0、1/2、1。形状几何来自仓库现有解析模板派生 LazyLock 表，不新增依赖或仓库外离线数据；未来扩展形状顶点/边界时必须扩展表示并重跑独立参考，不能将此专用表示宣称为任意多边形库。

材质规则均消费 `BuildConfig.materials` 按值快照。`OpaqueShapeCoverage` 对不同 Opaque 材质也消除接触重叠；`MaterialBoundaries` 的不同 Opaque 材质界面由 ID 较小方单侧拥有，同材质相消。两规则下，Opaque 遮挡 Masked/Blend 重叠，Opaque 自身不被它们遮挡；Masked/Masked、Masked/Blend 未知 alpha 覆盖，保留双向表面；同材质 Blend 消除重叠，不同 Blend 由较小材质 ID 单侧拥有。未覆盖部分总保留。CPU 不再返回旧材质不支持错误，GPU 对 Masked/Blend 仍明确拒绝，实际透明/Masked 深度和双向表面绘制属于 D5，未冒充已完成。

**D2.3 独立正确性证据**：新增 7 项测试。26×26 形状对穷举六方向、接触双方，另将全形状对置于六方向正/负 Cell 共享边界逐侧构建。期望面积来自独立解析高度场、测试专用半平面裁剪和容斥，不依赖生产四位掩码；采样验证覆盖次数，三角形求交验证无正面积重叠，叉积验证绕序/法线；25 种孤立实体形状另验解析体积和内外占据。三材质类别组合、同/异材质、两规则、六方向正/负跨界均覆盖，使用 Full/Ramp/InnerCorner 几何夹具；邻接表只作附加检查。既有 301 模板键、未改 Cell 同 Arc/字节、新 key 局部性、空删除、产物分组/簇/边界和 GPU 回归继续通过。存储单 Brick 现有 32 种 Symbol 上限使单 Cell 的 512 种 Symbol 原测试输入不可表示；已保留原输入并显式验证第 33 种存储准入 TableFull，未更改存储或声称此高基数输入构建成功。另以 512 实例/32 种 Symbol 检查 worker 复用，高位键由既有 301 键产物回归检查。

**D2.3 给 D2.4 的接口**：worker 持有一个 `CellMesher`，调用 `build(&mut self, &CellBuildInput)`，产物拥有独立数组，不借用 scratch/快照；`build_cell_artifacts` 已在批次内复用 worker。`stats()` 提供最近一次确定性工作量，`scratch_memory()` 计结构内联大小及三个 Vec 的实际 capacity×元素布局。512 实例夹具实际得到 full_faces=1,024、difference_triangles=2,048、non_axis_triangles=1,024、rectangles=1,024；scratch=222,224 B（inline 2,304 + samples 78,608 + dense_keys 131,072 + keys 10,240），重复构建/空构建保持容量且无残留结果。这是当前真实请求容量，不是物理分配/峰值上界；输出 Vec、产物组装/排序临时分配、共享形状表、Arc/allocator 开销及整个输入快照另计，`measured_allocator_bytes=None`。没有实现硬预算、取消、队列或 D2.5 边界协调，不能将容量数字或快照稠密估计当准入上界。

**D2.3 实际验证命令与结果**：

| 命令 | 结果 |
|---|---|
| `cargo test -p voxel_render --lib scene::kernel::tests -- --nocapture` | 前 6 项最终通过；新增跨界穷举用 `scene::kernel::tests::exhaustive_shape_pairs_across` 单独通过；最终以下 scene 命令包含全部 7 项 |
| `cargo test -p voxel_render --lib scene:: -- --nocapture` | 最终 25/25 通过；含 Apple M4 / Metal、64×64、debug、POLYGON_MODE_LINE 的覆盖/法线、空删除及非 Opaque 上传拒绝读回 |
| `cargo test -p bootstarp_render -p voxel -p voxel_render -p isleward --all-targets` | 4 / 176 / 164 / 2 项库测试通过，体素库原有 3 项性能测试 ignored；4 项确定性集成测试及所有基准测试模式/示例目标通过，不当作性能基线 |
| `cargo run -p isleward --example d1_demo -- --headless --frames 120 --far-origin` | 通过：10⁹ m 远原点、2 s、5 实体各 builds=1/pose_updates=120/content_updates=1、33 Cell、3960 可见样本；gpu=not_run |
| `cargo clippy -p voxel_render -p isleward --lib --no-deps -- -D warnings` | 最终通过 |
| `cargo clippy -p voxel_render -p isleward --all-targets --no-deps -- -D warnings` | 本节新增 lint 修复后，只剩未改动的 bake.rs:665 needless_range_loop 与 gpu/scene.rs:225 chunks_exact_to_as_chunks；manifest 另有既有 hecs/rapier3d 未使用依赖提示 |
| `cargo clippy -p voxel_render -p isleward --lib -- -D warnings` | 被未改动的 voxel/block/dense/slots.rs:60 needless_range_loop 和 bootstarp_render 的 wgpu Send 递归深度诊断阻断；不屏蔽/不顺带修复 |
| `cargo doc -p voxel_render --no-deps` | 成功生成；44 条既有旧原型文档告警，新接口链接无诊断 |

新增文件定向 rustfmt 与最终 diff/编辑器检查见 session 交接。未进行 Vulkan、窗口重放、正式性能/物理峰值内存或持续编辑调度验收。D2.3 只实现正确 Cell 内核和可重复计量入口，不标记 D2 整体、D2.4–D2.5 或 D3–D5 完成。

**验收门槛**：用可控完成顺序测试连续编辑、乱序、邻居变化、配置变化、销毁/复用及删除到空；人为限制队列和结果容量验证无漏脏、无死锁。检查共享边界的几何覆盖、旧代整组保留、持续编辑单调进展及停止后收敛。逐任务记录构建耗时、依赖拒绝原因、快照/结果/scratch 字节、组等待与防饥饿进展。

**D2.4 实际进展（2026-10-20）**：`scene::MeshScheduler` 是显式 `desire/tick/poll/take_ready/acknowledge` 管理器，不是任务图。需求表只保存最新元数据，键含完整 RenderHandle、Cell 和 LOD；`remove_cell/remove_entity` 撤销需求并取消旧工作。排队键数和在途数分别限制，队满只推迟，不丢脏；同配置连续编辑不取消旧在途任务。排序为等待 tick 年龄加有限可见性/紧迫度奖励（32/最多31），稳定键打破平局；旧工作交付后可单调 acknowledge，最新需求继续脏。不可见任务在每 tick 新增可见高紧迫度任务的可控完成测试中至迟第65次派发获得进展。

本节后续保留 D2.4 原始交付时的计量和测试记录；其中同步整批宿主、D2.5 尚未接入及初期限制的描述由下方 D2.5 当前实现取代。

独立收尾复核发现并修复了失败重试饥饿：捕获/输入计划/线程创建失败，以及 worker 断开或构建失败后，重置该需求的等待年龄，保留脏需求和失败诊断；不能让永远失败的旧需求凭历史年龄垄断单槽队列。新增回归先复现失败，再以原命令验证修复。panic/断开回归升级为真实线程退出、poll/join、额度释放与可重试验证，没有忽略故障测试。

`CellBuildInput::capture_local/into_local/symbol_at` 提供同版本只读局部输入：34³ 固定 Symbol 数组，中心和六面共38,912次有效采样，棱角填空气、不读取。调度器先准入78,624 B（数组78,608 + Arc计数16），才调用捕获；worker 不保留整个模型，原同步 batch/输入仍允许模型快照，不能拿其估算进入调度器。捕获临时借用游戏当前源快照，游戏源模型本身不归构建预算；固定局部复制的宿主栈临时空间也不计入堆字节，未声称 RSS 上界。

`CellBuildPlan::for_input` 从冻结局部输入无堆预扫描，保守计算未合并完整面数、准确差集/非轴三角数与原始键数；准入 scratch 与结果字节/结果槽后才创建 worker 和几何数组。数组一次精确 reserve，键压缩/矩形/三角排序使用可取消无堆 heapsort，组装无旧三角复制临时数组。每任务 worker 独占 mesher；结束后释放 scratch，而非假设跨任务缓存容量归零。高输出异形棋盘实测：计划 scratch539,664 B、result16,843,792 B，实际 scratch539,664 B、结果owned capacity12,059,940 B（结果Arc计数另16 B），容量均不超过准入。单任务超总预算保留脏并报告 `BudgetBlocked`，目标或预算更新可重试；暂时被其他任务/结果占用的额度释放后自动重试。

取消边界：worker 开始、worker 复核预扫描每行、采样每行、稠密键处理每行、每个有向平面、产物验证/分组和 heapsort 内部均检查取消。宿主首次局部捕获与 `for_input` 预扫描同步执行、没有可中断 token，只保证每 Cell 固定规模，不保证 tick 的毫秒时限；撤销/配置变化从后续 worker 检查点生效。零 queue/inflight/result_slots 和1字节输入/scratch/result预算均显式阻塞，不丢脏；恢复limit后可完成，零槽及输入超限时不会调用捕获。

预算计量是请求分配布局，不是 allocator/RSS：scratch含 mesher内联、samples/dense_keys/raw keys；结果含 MeshArtifact、输出Vec容量、键表/组/簇及结果Arc计数。固定共享只读形状表在 scheduler创建时初始化，独立于任务预算；需求/队列/通道/线程控制块等元数据随活需求与数量上限有界，不计入上述几何字节。每在途worker另请求2MiB线程栈；宿主提取的固定数组栈副本、排序调用栈、allocator rounding/metadata、系统线程开销、运行时异常诊断和源模型/RSS不在堆预算内。`measured_allocator_bytes=None` 保持真实，不承诺进程物理内存上界。运行时调低limit不强制撤销已有所有权，只限制后续准入，已有占用随完成/释放回落。

默认硬准入值为 desired_cells=4096、queued=8、in_flight=2、snapshot=157,248 B、scratch=4,194,304 B、result=67,108,864 B、result_slots=4；每 worker 另请求 2,097,152 B 栈。宿主 building 与冻结局部输入分别另限 67,108,864 B。queue/inflight/desired 按槽数量限制，不是独立元数据字节预算；调用方须撤销失效生命周期。不能将这些几何请求布局预算相加当成进程总内存上界，也没有完成 RSS 测量。

`CompletedCell` 持有结果租约，离开完成队列仍占字节/槽；`artifact()`只借用，drop自动归还，`transfer()`是显式接收侧所有权/计量转移，不是内存释放。每任务附等待tick、构建ns、输入/scratch/结果预留和真实结果容量。worker完成通道每任务仅1槽，派发前预留结果容量，故worker不等待宿主腾完成队列；panic/断开/取消释放输入、scratch、结果预留，在途不永久占用。实测dev Cranelift不能在此恢复panic，同一个真实注入用例切LLVM后通过；仅 `.cargo/config.toml` 为 voxel_render添加包级LLVM dev覆盖，其余后端配置保留。OOM/进程abort不提供可恢复保证。

游戏 `Demo::schedule/tick_builds` 与窗口/无窗口手动宿主消费真实worker。初始 `build` 是带deadline/阻塞诊断的显式排空便利入口，正常帧只tick；CPU可见Cell盒反馈优先级。宿主building仓库另限64MiB，按真实结果容量（含Arc计数）在transfer前准入，再收齐无快照 `CellBatchTarget` 的完整结果，接收与发布沿现有严格同步batch校验。整批等待不会扣住scheduler结果槽。首次发布前删除、正式空删除、仅位姿不重建以及数量上限均为1的33Cell真实宿主收敛已验证。该严格同步适配不替代D2.5：持续编辑下已证明的是构建结果单调交付；兼容旧结果正式可见、冻结边界批次/提交组和跨上传双校验仍须D2.5实现，不能据此宣称完整D2。

**D2.4 收尾实际验证**：`cargo test -p voxel_render --lib scene::scheduler::tests -- --nocapture` 13项通过；之后扩展原超限测试验证零槽并单独重跑通过。最终 `cargo test -p voxel_render -p isleward --all-targets` 通过：178/4项库测试、4项确定性集成、全部基准测试模式与示例；包含D2.3完整独立几何/材质参考及Metal GPU回归。另单独重跑渲染库178项、游戏库4项均通过。渲染库全目标运行65.46s、集成15.81s，仅为debug测试时长，不是性能基线。`cargo run -p isleward --example d1_demo -- --headless --frames 120 --far-origin`：33派发/33完成、dirty/queue/inflight/输入/scratch/结果/building占用均0、5实体各builds1/pose_updates120、3960可见样本、gpu=not_run。`cargo clippy -p voxel_render -p isleward --lib --no-deps -- -D warnings`通过；同命令改`--all-targets`仍只被旧bake.rs:665和gpu/scene.rs:225测试lint阻断，未屏蔽/修改。四个新增模块定向rustfmt和编辑器诊断通过。默认`git diff --check`报告原有CRLF配置中新增LLVM覆盖块三行的行尾告警；保留原格式，`git -c core.whitespace=cr-at-eol diff --check`通过，不混称默认检查成功。前agent记录的四crate全目标4/176/177/3为历史，本轮未重跑voxel/bootstarp_render全部目标；含依赖严格clippy的旧阻断也未重跑。未做Vulkan、窗口交互、优化性能、物理峰值内存或D2.5提交协调验收。

**D2.5 历史 CPU 实现与修复记录（2026-10-20；本轮重构状态见 §1）**：旧 `accept_cells/publish_cells` 仍是严格同步适配；真实宿主改走 `validate_frozen_result`、`CellCommitGroup::from_frozen`、`accept_commit_group/publish_commit_group`。同组中心/halo 来源一致，不将旧结果重标为新 revision；按实际几何覆盖、材质所有权及配置计算有向边界依赖，强连通成员原子切换，单向依赖按顺序提交。发布时再验生命周期、配置、逐 Cell/整轮水位和当前邻居输出。持续编辑保留已冻结页面与组身份，后续输入进入下一页/轮；超时仅提权，不拆组、不扩大硬预算。CPU 已发布不等于 GPU active，实际上传完成后的重验接入仍属于 D3。

**帧截止与预算策略（前台隔离后）**：`Demo::update_builds` 接受 `BuildDeadline::ThisFrame/Deferred`。ThisFrame 同步构建并发布传入请求的 Cell，不再调用全局 `build` 排空所有背景实体与后续分页。交互编辑使用 `Demo::apply_edit(entity, source_revision)`：调用方在编辑前保存模型版本，发布编辑后通过 `VoxelScene::cell_edit_input` 投影本次失效 Cell 并扩展必要边界依赖；返回的 `CellBatchTarget` 描述已完成的 CPU 提交集合。历史缺失返回 `EditHistoryMissing`，不静默改为本帧全实体重建。前台使用独立 `ForegroundLimits`（512 Cell、64 MiB 局部输入、4 MiB 单任务 scratch、64 MiB 批次结果请求布局），不依赖背景队列、在途或结果槽；超限返回 `BudgetBlocked`，不自动转为 Deferred，不提高硬上限。布局预算不等于全快照保留量或 RSS。

该历史版本 Deferred 默认每次帧更新最多派发 2 个完整任务、发布 2 个原子组（本轮已在重构，当前默认及计时准入须以源码和后续实测为准）；`Demo::build` 保留为离线显式排空工具。窗口首次加载和正常更新均使用 Deferred。前台复用同一网格内核及冻结提交校验，较旧后台结果不能覆盖较新的前台 Cell；分页续页现保留 `pending.next`，避免前台更新后后台漏掉新版本追赶。主线程采样、边界查询及发布仍有开销，不承诺毫秒时限或当帧 GPU 可见验收。

**前后台重构阶段一验证**：`cargo test -p voxel_render -p isleward --all-targets` 通过游戏库 23 项、渲染库 187 项、确定性集成 4 项，基准测试模式与示例目标成功；随后新增跨实体容量隔离回归，`cargo test -p isleward --lib foreground_` 4 项全部通过。覆盖同实体背景加载未完成时局部前台更新、无关实体背景全部额度为零时前台删除、共享边界原子更新及旧结果拒绝、历史淘汰明确失败。保留 1 字节硬预算失败与恢复断言；最终分页收敛使用显式离线 `build` 验证，不再要求 ThisFrame 排空背景。`cargo clippy -p isleward --lib --no-deps -- -D warnings` 和改动文件编辑器诊断通过。

**全局任务调度器（取代体素私有 Rayon 池）**：新增仅依赖已有 Rayon 的 `bootstarp_tasks`。游戏 `Demo` 持有唯一 `TaskScheduler`，向 `MeshScheduler` 注入可克隆 `TaskExecutor`；网格层不再创建池、拥有线程或决定线程数。默认全局 4 个 worker、后台最多 2 个在执行、1024 个未回收任务槽，其中后台最多 512 个。结果句柄持有期间仍占槽，任务与句柄均释放后归还；任意 payload 字节及接收侧内存仍由领域所有者预算，不以槽数冒充 RSS 上界。每 worker 请求 2 MiB 栈，报告以独立 `tasks` 行计量全局常驻资源。

`Logic/Render/Background` 共用一个池；逻辑/渲染优先于仍在全局待派发队列中的后台任务，同级 FIFO 派发，但不保证 Rayon 上实际开始或完成顺序，也不抢占运行中的任务。已接收的任务由完成事件自主续派发，无需帧 tick。窗口及无窗口岛屿宿主将飞行姿态计算提交 Logic 任务组；前台网格批次提交 Render 任务组；后台 Cell 构建使用 Background。任务只接受复制的参数或冻结输入，宿主等待自己的组后提交 World/几何，不等待全局后台排空。当前前台批次在一个任务内逐 Cell 构建，保持单任务 scratch 预算。全局容量不足显式报错；后台 `GlobalTasks` 阻塞保留 dirty，可在容量释放后重试。

任务组失败时仍等待组内其余任务，丢弃组会请求取消；排队取消立即退队，运行中协作取消。宿主专属 `TaskScheduler` 关闭时拒绝新任务、取消排队工作、通知并等待运行中工作；忽略取消的任务仍可能延迟关闭。池内阻塞 join 返回 `WorkerWait`，不允许占住 worker 等待自身队列。MeshScheduler 撤销/销毁同时传播取消至全局队列，关闭一个领域调度器不会关闭共享服务。panic 恢复需要 unwind；新 crate 与 voxel_render 均使用包级 LLVM dev 后端，进程 abort/OOM 不可恢复。

**共享执行器验证**：既有 Rayon 选型已核对官方 ThreadPool/ThreadPoolBuilder 文档、FAQ/调度 RFC 与本地测试。全局调度测试覆盖后台执行及任务槽满载时刻任务可执行、队列无需 tick 连续完成、组内 panic 后汇合、结果背压、取消/关闭额度归还以及池内阻塞拒绝。网格调度回归增加全局容量拒绝、暂停后台队列的安全销毁与共享服务存活。宿主回归真实占满全局后台执行额度后完成前台编辑，并比较任务组姿态与串行计算的一致性。本轮 `cargo test -p bootstarp_tasks -p voxel_render -p isleward --all-targets` 通过：任务库 6 项、渲染库 190 项、游戏库 24 项、确定性集成 4 项，全部基准测试模式和示例目标成功；严格库级 `cargo clippy -p bootstarp_tasks -p voxel_render -p isleward --lib --no-deps -- -D warnings`、编辑器诊断及 CRLF-aware 差异检查通过。只格式化新增任务 crate，未重排既有未提交代码；未重跑历史上有无关阻断的严格 all-targets lint。

**共享执行器交付时尚未完成（历史限制；当前正在重构，见 §1）**：全局服务已自主执行其接收的队列，但体素候选发现、几何预算准入和将后续 Cell 提交给全局服务仍依赖宿主 tick；几何结果租约归还尚不自主触发领域准入。尚无摄像机距离优先的跨页空间发现；单 Cell 发布仍重建实体列表；GPU 已按 Cell 缓存但没有背景上传预算。前台入口尚未接鼠标体素编辑交互，宿主也尚未拆成独立逻辑刻线程与渲染线程。不能将本节共享任务基础设施视为整个前后台架构或大空岛稳定帧率验收通过；本轮未测窗口编辑到可见延迟、Vulkan、优化帧耗时或 RSS。

**有界分页与硬阻塞（历史实现参数，非当前默认值）**：`cell_input_page` 真正消费 `CellInvalidationCursor`，每页最多扫描 32 个初始坐标，再扩展与旧表示不兼容或配置不同的必要六面邻居，宿主同时冻结的 Cell 总数仍不超过 512。页边界不拆原子组，单组/闭包超过 512 或冻结内存硬限制时显式阻塞并保留旧代。页面结束以轻量完成水位替代空产物墓碑，整轮结束才推进实体 revision/config；删除、旧结果和 slot 复用仍受水位/generation 校验。连续编辑保持扫描位置，组内仍同版本，整轮只推进起始 revision 的保守水位；位置之前的新编辑由下一轮处理。页面完成水位全局最多 4096 项，每实体非空 Cell 最多 4096，瞬时空产物墓碑全局最多 512；这是当时的支持容量，不是当前大岛默认值，也不是每帧软配额。超出硬容量需显式诊断、拆分工作/数据或释放资源，不能靠卡顿无限分配。

**准入饥饿修复**：`park_oversized` 只撤回没有在途/held 结果的绝对超限需求。宿主 pending 保留冻结输入、脏状态、组身份与阻塞原因，释放有限 desired 槽给其他可构建 Cell；预算恢复后重试，不删除待处理内容。Deferred 的可恢复预算错误记录为 `budget_blocked`，继续 tick/绘制旧代。固定 300,000 B scratch、单 desired/queue/inflight 的原复现中，539,664 B 的大 Cell 不再挡住 211,994 B 的小 Cell，恢复硬预算后全部收敛。

**历史分页交付的局部验证（非当前大岛/本轮文档验证）**：`cargo test -p voxel_render -p isleward --lib` 通过 187/16 项；含 Metal GPU 场景读回和独立形状/材质参考。新增回归覆盖零软配额 Deferred 延后而 ThisFrame 阻塞完成、硬限制不自动提升、513 Cell 不删减输入的单槽分页构建及全量删除、34 Cell 跨页接触链原子提交/配置切换，以及 65 Cell 持续编辑且历史容量为 1 时后续页面不饥饿、停止后收敛。严格库级 no-deps Clippy 通过；分页捕获接口冗余参数告警已修复。后续全目标/宿主验证见本轮收尾记录，不将历史命令当成本轮证据。未测 Vulkan、物理 RSS 峰值、优化性能与 GPU 上传预算。

**历史分页交付收尾验证（原 D1 33 Cell 夹具，不是当前大岛）**：增加部分配置迁移仍保留旧整轮基线的回归后，`cargo test -p voxel_render -p isleward --all-targets` 最终通过：渲染库 187、游戏库 17、确定性集成 4 项，基准测试模式及全部示例目标成功。`cargo clippy -p voxel_render -p isleward --lib --no-deps -- -D warnings` 与 CRLF-aware diff check 通过；所有目标编译只报根 manifest 既有 hecs/rapier3d 未使用依赖警告。headless 远原点 120 帧：33 派发/完成、5 实体各 builds=1/pose_updates=120、3960 可见样本，队列/在途/几何预算占用归零，明确 gpu=not_run。窗口 `--replay --frames 120 --window-check --far-origin` 在 Apple M4/Metal、debug、POLYGON_MODE_LINE 下通过，2048×1536 → 1280×960 → 0×0 暂停 → 1600×1200 恢复、scale_factor=2，最终 uploads=5/visible_cells=33，blocked=None。未重跑包含依赖的严格 Clippy 或严格 all-targets lint（既有阻断见历史记录），未测 Vulkan、RSS/优化性能、跨显示器 DPI 和 GPU 上传预算。

**实施前待定**：预算初值、优先级权重、告警阈值和簇大小须有测量；当前固定形状的差集/三角化已由 D2.3 独立验证，扩展形状必须重验。采用新依赖前完成仓库要求的三方验证。D4 接入前，可见性反馈先使用 D1 的 CPU 结果；屏幕误差排序待 D4 提供统一误差定义。

#### D3 GPU 驻留闭环：详细计划

**输入与边界**：消费 D2 的 MeshArtifact、依赖与提交组，复用 D1 的实例身份。共享存储和同步放在通用渲染层，体素适配只负责解释几何数据。可先保留普通 draw 作为验证路径，不要求同时完成全部 GPU-driven 和 Hi-Z。

| 子任务 | 实施内容 | 产物与检查 |
|---|---|---|
| D3.1 共享页和句柄 | 为矩形、顶点、索引等建立容量复用和分页分配；几何句柄带 generation，可对应多个范围 | 不按实体整组重建 buffer；空产物释放旧表示；分配失败返回明确预算/容量原因，不丢几何 |
| D3.2 预算上传 | 建立待上传队列及部分上传进度；限制每帧字节和 CPU 处理时间，大产物分帧完成 | 对实际传输及对齐开销计量；未上传完整不发布；提交组缺失成员可提权但不能绕过预算 |
| D3.3 原子发布 | 管理 active/building 与组就绪状态；发布前重新校验生命周期、配置、版本及边界，整组替换引用 | 构建或上传期间持续绘制旧代；被拒绝的 building 进入正确回收路径；同帧各 pass 引用一致 generation |
| D3.4 在途隔离与回收 | 追踪几何和场景表槽位的最后使用提交；以 GPU 完成信号回收；变换/材质等表更新及帧输出使用安全版本或独立帧槽 | 不以固定帧数猜测完成；CPU 可提前逻辑删除，但不能覆盖 GPU 在途引用；计数器和 indirect 输出同步明确 |
| D3.5 资源压力和卸载 | 统一 active/building/retired、页容量和上传暂存预算；删除取消待传需求，已提交使用延迟释放 | 压力下先回收已安全资源及可重建低优先级内容；不得淘汰唯一可用表示后把缺失误报为就绪；无法准入时推迟需求 |

**职责与交接**：输出与物理页位置解耦的几何句柄、驻留状态、发布结果和预算阻塞原因。D4 依赖这些状态区分“期望 LOD”“正在构建/上传”“可用 LOD”，而不直接操作 GPU 分配。首期不要求全局压缩整理，若后续加入搬移也须新址复制和延迟回收。

**验收门槛**：先做分配器与状态机 CPU 测试，再进行 GPU 写入/读回及绘制验证；延迟 GPU 完成，反复更新变换、替换几何、卸载、复用实体/表槽位，检查旧帧数据未被覆盖。用极小预算验证跨帧上传、整组切换和最终收敛；记录页容量、有效字节、暂存、retired 峰值、上传耗时和分配次数。默认后端验证按 §2.3 记录，不能冒充 Vulkan 验收。

**实施前待定**：页尺寸、分配策略、暂存实现及预算阈值按实际大小分布测试选择；提交完成追踪方式须核对当前 wgpu API 并实测，不直接将旧 SubmissionId 数字当作后端完成证明。

#### D4 LOD 与流式闭环：详细计划

**输入与边界**：在 D1–D3 的 LOD0 闭环稳定后，扩展 D2 的构建配置及 D3 的多表示驻留。先验证几何和接缝，再启用自动级别选择；不能用距离阈值或占据膨胀替代几何误差与接缝证明。

| 子任务 | 实施内容 | 产物与检查 |
|---|---|---|
| D4.1 修复坐标基线 | 为降采样和重建明确源/目标原点、halo 和米制尺度，先补非零、负区域及 Profile32 回归 | 相同局部结构平移后覆盖等价，避免原点写入/非零读取；跨 Cell 采样不默认空气；LOD 不改变实体物理尺度 |
| D4.2 构建与误差 | 对照降采样、表面简化或粗代理，记录轮廓、薄结构、孔洞、形状及材质误差；给产物附几何误差与局部边界 | LOD0 为正确性基准；误差须有独立参考；异形 boxify 的损失显式计量，不沿用旧注释作为正确性证明 |
| D4.3 边界方案 | 选择边界约束、过渡几何或协调切换方案；定义允许级差、邻域依赖和受影响提交组 | 同级与允许的混合级别无裂缝/重复面；限制级差本身不算方案；过渡几何参与上传、驻留和生命周期 |
| D4.4 屏幕误差与稳定性 | 用几何误差、投影、视图尺寸和保守深度选择期望级别；加入 hysteresis，处理近裁剪、实体尺度差异和相机跳变 | 阈值附近往返不逐帧抖动；窗口/FOV 变化重新求值；以米与像素明确误差单位，不只看实体中心距离 |
| D4.5 需求与驻留联动 | 首次请求优先生成可用粗级；目标未就绪时保留可用表示；向 D2 反馈优先级，向 D3 申请驻留并保护当前表示 | 父实体运动不重建局部 LOD 几何；视点变化只改变选择和需求；邻接限制与预算同时满足，停止后达到协调后的期望级别 |

**职责与交接**：输出误差定义、支持的级别、边界兼容规则及可重复阈值路线。选择使用 CPU 参考路径即可先验收，未来 GPU 选择必须与之对照；不将全部 GPU 可见性研究变成前置工作。已有实例仍在切换中保留旧表示，首次加载尚无任何几何时单独记录等待，不能伪造 active。

**验收门槛**：覆盖正负 Cell、奇偶边界、薄墙/孔洞/异形、多材质、相邻级别、相机接近/远离和跳变；独立检查边界几何位置、面积覆盖及所有权。结合乱序构建和分批上传验证不会部分切换不兼容边界。记录当前/期望/可用级别、屏幕误差、切换次数、缺失等待与最终收敛时间。

**实施前待定**：具体 LOD 算法、支持级数、误差阈值、hysteresis 带宽及接缝方案均需实验后冻结。若某方案无法满足混合边界要求，应回到几何方案选择，不通过关闭接缝测试或默默取消混合 LOD 宣称完成。

#### D5 透明与端到端验收：详细计划

**输入与边界**：消费 D1–D4 的实例、材质分组、可用几何与指标，完成普通排序混合和整体验收。材质分类/界面语义在 D2 已进入构建输入，本阶段不能仅按材质编号在绘制时补一个透明桶。OIT、折射和完整 Forward+ 研究不是普通排序混合验收的替代品。

| 子任务 | 实施内容 | 产物与检查 |
|---|---|---|
| D5.1 材质与颜色契约 | 接通 Opaque/Masked/Blend 的绘制路由；定义 straight 或 premultiplied alpha、混合方程、深度测试及颜色空间 | Blend 不写不透明深度；Masked 各 pass alpha 规则一致；线性计算及显示转换不重复；发面规则与构建分类一致 |
| D5.2 透明 DrawItem | 定义可独立排序的几何范围与深度键；每视图背向前排序，确定同深度的稳定次序 | 实体旋转、Cell 分拆和 LOD 切换后重新生成正确绘制项；不能复用容器遍历顺序或不透明剔除后的列表 |
| D5.3 透明质量场景 | 固定不相交、多层、相互穿插的透明布局及观察路线；记录排序粒度、相交近似和必要拆分 | 选定参考视点对照预期合成；对象/Cell 排序不能宣称普遍正确；若另试 OIT，保持相同输入并单列误差 |
| D5.4 综合压力与故障注入 | 重放漫游、实体运动、编辑、加载卸载及窗口变化；限制构建/上传/驻留并注入乱序、GPU 延迟和 ID 复用 | 无失效任务复活实体、无不兼容局部切换、无永久空洞；预算达到上限时行为可诊断，压力解除后收敛并回落到稳定驻留 |
| D5.5 运行入口与报告 | 汇总场景参数、路线、实际命令、构建配置和设备后端；按 §2.4 输出指标及质量限制 | 可重复运行和机器可检查结果；逐项列通过、失败、未测，不用平均 FPS 替代正确性；明确尚未进行的 Vulkan 验证 |

**职责与交接**：DEMO 入口负责配置、启动、手动驱动和收集报告，算法与状态机仍归所属模块。可视化面板只显示运行数据与必要控件，不承担核心调度。阶段完成后输出运行方法、参数集、回归入口、实测数据及剩余问题，作为后续高级渲染的基线。

**验收门槛**：同时满足各阶段局部门槛和 §2.4 的端到端条件；无编辑、相机停止后最终收敛与持续编辑时单调进展分别验证。CPU 测试、shader 校验、GPU 读回/图像验证和人工质量评估分别报告，截图不能替代几何覆盖及生命周期测试。性能阈值只在明确设备和支持负载实测后冻结，默认后端许可始终按 §2.3 执行。

**实施前待定**：透明排序粒度、深度键和 alpha 约定在实现前冻结；相交表面的拆分成本或近似误差通过固定测试场景评估。各阶段建立指标，D5 只整合报告，不重新发明另一套计量口径。

### 2.3 DEMO 后端临时许可

**在完成 DEMO 期间，允许使用 wgpu 默认后端选择**，可保留当前 `InstanceDescriptor::new_without_display_handle()` 的后端选择方式，包括在 macOS 上使用默认选中的 Metal 进行开发、功能验证和阶段演示；不要求为推进 DEMO 立即强制 Vulkan，也不要求新增后端抽象或维护多套产品实现。

这是本阶段明确的临时许可，不改变 DESIGN §1.3、§10 已冻结的最终平台目标：仅桌面 Vulkan。默认后端上的通过结果只证明对应设备/后端上的实验结果，不能宣称 Vulkan 已通过或据此冻结目标平台性能阈值。每次 GPU 验证记录设备、实际后端、分辨率、特性及构建配置；转入最终平台验收前，冻结 Vulkan 能力和启动策略，并在目标 Vulkan 设备重跑 GPU 正确性、同步/回收及性能测试。DEMO 完成记录必须列明尚未进行的 Vulkan 验证。

### 2.4 DEMO 完成记录与当前验证

最终通过条件：固定场景与路线可重复；所有实体最终出现且相机停止后达到期望 LOD；实体运动不引起重网格；持续漫游无构建/上传导致的永久空洞；透明符合已声明契约；队列、在途内存和 GPU 驻留有界。跨 Cell/LOD 边界、乱序完成、连续版本、ID 复用、上传中卸载和回收均须有回归验证。

至少记录每实体/Cell 当前与目标 LOD、构建队列及在途数、构建耗时、快照/结果字节、每帧上传量、GPU 驻留峰值、CPU/GPU 帧时间、编辑到可见 p50/p95/p99，以及透明场景结果和限制。CPU 性能使用优化构建；绝对帧时间、内存和延迟阈值在支持负载与目标设备实测后冻结，不先编造承诺。

2026-10-19 D1 验证记录：

| 检查 | 实际结果 |
|---|---|
| `cargo test -p bootstarp_render -p voxel -p voxel_render -p isleward --all-targets` | 首轮全部通过：3 / 176 / 142 / 2 项库测试和 4 项确定性集成测试；体素库原有 3 项性能测试忽略，基准的测试模式和所有示例目标成功执行。随后新增的 generation 耗尽、旧 revision 拒绝回归也定向通过 |
| `cargo test -p bootstarp_render -p voxel_render --lib scene::tests` | 最终定向验证：通用场景 4 项、体素场景与 GPU 场景 4 项通过；含真实构建计数、删除/复用、内容重试、接触/重叠、删除到空及旧结果拒绝 |
| `cargo test -p voxel_render --lib cpu::template_mesh::tests` | 10 项通过；完整键索引覆盖 255、256、300、同低字节不同高位及 u16 最大值 |
| `cargo test -p voxel_render --lib gpu::scene::tests -- --nocapture` | Apple M4 / Metal、64×64、debug、`POLYGON_MODE_LINE`；旋转矩形及斜坡在负 Cell、10⁹ m 原点下分别读回 32×32 覆盖和正确的半精度世界法线；运动不重复上传 |
| 窗口重放 120 帧 | Apple M4 / Metal、debug，初始物理分辨率 2048×1536、scale factor 2；5 个实体均 120 次位姿更新、1 次内容更新、1 次构建，几何上传共 5 次，最终可见 Cell 33 个；模拟时间精确为 2 s |
| `--window-check --far-origin` | 原生窗口调整至 1280×960，显式检查零尺寸暂停，调用原生最小化/恢复，恢复至 1600×1200；目标尺寸/投影检查通过；重放结果不变。没有实测跨显示器 DPI 切换 |
| release 无窗口远原点重放 600 tick | 世界偏移 `(10⁹, -10⁹, 10⁹) m`，模拟时间 10 s；每实体 600 次位姿更新，构建均保持 1 次，累计可见 Cell 样本 19,800；此命令明确 `gpu=not_run` |
| 质量门禁 | 游戏层与体素渲染层 `cargo clippy -p isleward -p voxel_render --lib --no-deps -- -D warnings` 通过；完整严格 clippy 被未改动的 `voxel/src/block/dense/slots.rs:60` 的 `needless_range_loop` 阻断，通用渲染层单独严格 lint 另遇当前 nightly 对 wgpu Send 类型链的递归深度诊断；未压制警告或顺手修改存储代码 |
| 格式 | 新增 D1 模块单独 rustfmt；`cargo fmt --all -- --check` 未通过，仓库已有多处格式差异，未执行整库重排 |

空间精度测试样本在 10⁹ m 平移、分数格与任意轴旋转下，逆变换误差小于 2×10⁻⁷ m，相机相对 f32 矩阵误差小于 10⁻⁶ m。该记录是已测样本的检查阈值，不是全坐标域穷举或性能承诺。旧 CPU LOD 7 项局部测试不代表 D4 通过；D1 仍使用不透明 GBuffer 哈希色。没有进行 Vulkan 验收、跨显示器 DPI 切换、GPU 性能基准或全面人工画质评审，不能据此冻结目标平台性能阈值。

## 3. 验证入口与进度维护

每阶段完成时记录改动范围、实际命令、测试结果、设备/构建配置、性能数据和剩余限制。按 §2.2、§2.4 验收，测试通过和性能达标分开记录；压测完成后应回到稳定驻留水平，而非只看短时 FPS。

现有验证入口可作为迁移起点：

```text
cargo test -p voxel -p voxel_render --all-targets
cargo clippy -p voxel -p voxel_render --all-targets -- -D warnings
cargo bench -p voxel_render --bench surface_ir
```

本次 D1 已执行的完整测试、定向测试与质量门禁结果见 §2.4。`cargo bench -p voxel_render --bench surface_ir` 的正式性能测量未运行；测试模式成功不当作性能基线。

根 DESIGN 定义目标架构，根 STATUS 记录当前 DEMO 的真实进度；更新阶段状态时同步对应模块文档。模块旧计划仅作原型迁移参考，不能覆盖根架构。D1 与 D2.1–D2.5 **历史 CPU 路径已有实现与局部验证**；当前输入/调度/发布/配置迁移重构处于实现中、待集成测量，不能称当前大岛已验收。D3 GPU 整组上传/active/回收协议及 D4–D5 未完成，装饰管线仍不属于 DEMO；§2.3 默认后端临时许可保留。

### 3.1 当前大岛待验收表（稳定实现后统一串行 release 填写）

先稳定所有并行实现，再由专人串行运行，避免并发构建/测量污染。保留失败、超时及预算阻塞诊断，不缩小场景或提升硬预算来隐藏失败。以下均为**待填字段，不是已测结果**。

| 验收项 | 待记录字段 | 当前结果 |
|---|---|---|
| 可重复配置 | commit/工作树差异、seed、OS/架构、CPU/GPU、后端、release 配置、实际命令与日志 | 待填 |
| 大岛生成 | 生成 wall time、实体包络、逐实体实际非空 block、20,742 参考值是否匹配 | 待填，参考数未确认 |
| 加载/最终收敛 | 生成后计时起点、setup、首次 CPU 发布/可见、首次收敛、连续稳定窗口、超时/阻塞、dirty/queue/inflight/ready 与最终版本 | 待填；CPU 可见不是 GPU 已显示 |
| 阶段延迟与吞吐 | queue/preparation/run/dependency/ready、batch 总等待、派发/完成/发布速率、静止与移动相机 | 待填；wall pacing 与模拟时间分开 |
| 帧与编辑延迟 | CPU 主线程各段 p50/p95/p99/max、真实窗口 CPU/GPU 帧耗时、编辑到 CPU 发布及 GPU 可见延迟、deadline miss | 待填；headless tick 不是 GPU 帧 |
| 内存与预算 | 源模型、七 slot/Chunk、局部输入、scratch、结果/held、active/empty/staging、索引/水位、GPU active/building/retired、采样 RSS/采样频率 | 待填；请求 capacity 与 RSS 分列，采样最大值不是峰值证明 |
| 正确性与持续进展 | 完整边界、strict 超大组显式阻塞、配置新 epoch 完整原子切换、预算不足旧代不动、持续编辑/停止后收敛 | 待填；D3 上传后重验仍须独立验收 |
| 平台 | Darwin/Metal 开发结果与桌面 Vulkan 正式结果分别报告 | Vulkan 未测 |

以下参数已在 [options 源码](src/demo_host/options.rs) 声明，**仅作待执行命令占位，不表示当前集成可运行或通过**；实际代码稳定后先核对 `--help`，在报告保存原始输出。120 秒是示例 wall deadline，不是性能承诺；没有运行成功之前不得把它写成支持负载阈值。

```text
cargo run --release -p isleward --example d1_demo -- --help
cargo run --release -p isleward --example d1_demo -- --headless --until-converged --camera stationary --pace-60hz --timeout-seconds 120 --stable-seconds 2
cargo run --release -p isleward --example d1_demo -- --headless --until-converged --camera moving --pace-60hz --timeout-seconds 120 --stable-seconds 2
```

旧 headless 只有固定 tick 加 `yield_now`，没有 wall pacing 或完整稳定收敛判据；其 `--frames` 成功只证明有限步冒烟结束。新增入口在源码中区分生成时间、加载 wall deadline、稳定观察窗口、主线程阶段计时和 RSS 采样，尚待本轮集成运行；GPU 路径与真实窗口帧性能须另测。本次文档修正没有执行上述命令，也没有运行任何构建或测试。
