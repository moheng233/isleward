# voxel — 32³ 区块体素存储

零渲染依赖的体素数据层：当前以 32³ 区块为单位实现**不可变快照存储**、形状系统和多区块模型容器。它只回答「这些体素是什么」，不负责绘制；同一快照可供迁移期 MeshCell 对照与新树前端消费。

> 默认实现仍是 `32³`。[单实体 `storage16` 实验模块](src/storage16.rs)另提供 Chunk16 CoW、Brick4 净脏掩码与两种叶；[选型决策与实测](CPU_STORAGE.md)说明何时适用。下文描述原有数据层，不是 [GPU 树格式](../../RENDERING.md)规范。

## 核心概念

**一个区块 = 「一段对齐的 64 KiB 符号流 + 一层 4 KiB 稀疏索引 + 一张 3 KiB 发射决策表 + 一枚版本戳」**：

| 部件 | 大小 | 职责 |
|---|---|---|
| 主体 `BodyStorage` | 64 KiB（64 B 对齐） | 32768 个 `u16` 符号，行主序 x 最快，每行恰好 64 B = 一条缓存线 |
| 行掩码层 `RowMaskLayer` | 4 KiB | 行掩码 + 平面汇总 + 非空行列表——内核工作量从「正比于 32768」降为「正比于实际内容」 |
| 配对发射表 `EmissionTable` | 3 KiB（32×32×3） | 槽位对 × 轴的 6 位面掩码，mesh 化内循环一次字节级加载 + 一次位测试 |
| 版本戳 | 数十字节 | COW 快照的并发安全根基 |

**三条铁律**：

1. **区块无坐标、无锁**：位置存在上层（区域表槽位键 / 模型层坐标），区块只是纯数据容器。
2. **已发布区块不可变**：所有读方持有引用计数快照；所有写方走「复制—修改—发布」（`begin_edit` 即那一次复制，每块每事务至多一次）。
3. **零号符号恒为空气**：`Symbol::AIR == 0`，让「整行/整平面是否为空」退化为字节全零比较。

## 符号与形状系统

- [`Symbol`](src/symbol.rs)：16 位 = **形状 5 位 × 材质 8 位**（`Symbol::new(shape, material)`）。
- 固定 **26 个形状号**：0=空气、1=完整方块、2..=9=斜坡（4 方向 × 上/下）、10..=17=外凸角、18..=25=内凹角；26..=31 保留。
- 几何 = **z-高度场** `{l(x,y) ≤ z ≤ u(x,y)}`；`SHAPES` 注册表（体积 / 质心 / 6 面掩码）与 `ADJACENCY` 邻接表（形状对接触面双向包含判定）由**数值积分**在 `LazyLock` 中构建一次，之后只读。
- **遮挡方向约定**：`ADJACENCY.occlusion(a, b, axis)` 只回答 **a 的 +axis 面**（b 在 a 的 +axis 侧）；a 的 -axis 面用 `occludes_neg(a, c, axis)`（查 (c, a, axis) 项的对称包含位）。互补可见性在部分覆盖场景不成立，勿用对称查询推断。

## 模型层（多区块容器）

[`VoxelModel`](src/model) 回答「实体局部坐标 → 区块」的映射：

- **空区折叠 + 三态槽位**：`Empty | Uniform(FullSymbol) | Chunk`，只把整块同一完整实心符号折叠为均质条目；整块同向斜面仍可填充，保留实际几何；
- **两级存储**：小实体用 2 的幂平铺 slab（移位寻址），任轴超 16 区块自动**单向迁移**区域哈希表（装箱，数据零变换）；
- **模型级事务**：[`ModelEdit`](src/model/edit.rs) 跨区块批量编辑 + **单次原子发布**——读者要么看到旧版本要么看到新版本，不可能看到中间态；
- **版本日志**：`dirty_blocks()` / `dirty_blocks_between()` 输出脏区块集合，供增量消费（网格重发、物理重烘焙、网络同步）。

## 快速开始

```bash
# 运行示例（共 3 个，均可独立运行）
cargo run -p voxel --example chunk_basics     # COW 编辑事务 / from_fn / 掩码层
cargo run -p voxel --example model_build      # 模型级事务 / 脏区块 / slab→区域表迁移
cargo run -p voxel --example shape_showcase   # 形状注册表 / 邻接遮挡 / 发射表

# 测试（90 个单测；3 个 SIMD 基准为 #[ignore]，release 下运行）
cargo test -p voxel
cargo test --release -p voxel -- --ignored --nocapture   # SIMD vs 标量基准

# lint（零告警纪律）
cargo clippy -p voxel --all-targets -- -D warnings
```

要求：**nightly 工具链**（`rust-toolchain.toml`）；依赖仅 `simba`（SIMD）/ `glam`（坐标）。

## 最小使用

```rust
use voxel::{Chunk, Symbol};

// 区块级 COW 事务
let mut chunk = Chunk::empty();
{
    let mut edit = chunk.begin_edit();          // 复制（每块每事务至多一次）
    edit.set(0, 0, 0, Symbol::new(1, 1))?;      // 形状 1（完整方块）× 材质 1
    chunk = edit.publish();                     // 版本戳 +1，返回新不可变快照
}
assert_eq!(chunk.symbol(0, 0, 0).material(), 1);

// 模型级事务（跨区块批量 + 原子发布）
let mut model = voxel::VoxelModel::empty();
{
    let mut edit = model.begin_edit();
    edit.fill(voxel::I3::new(-20, -20, 0), voxel::I3::new(19, 19, 3), Symbol::new(1, 2))?;
    edit.publish();
}
let snap = model.snapshot();                    // O(1) 不可变快照，可跨线程共享
assert_eq!(snap.occupied_voxels(), 40 * 40 * 4);
```

## 性能特性（release + `target-cpu=native`，AVX2）

- `BodyStorage::row_mask_simd`：u16x32 宽加载 → SIMD 比较 → bitmask → popcnt，**3.3×** 快于标量（独立内核，按行供批量消费方使用；`from_fn` 内部已回退标量——闭包 + 散列占主导，SIMD 无收益）；
- 形状数值积分 / 遮挡判定：f32x8 八车道，遮挡采样 **12×**；`integrate` 保留但非性能点（LLVM 已自动向量化 z 内层循环）；
- 发射表 3 KiB 整表常驻 L1；掩码层让绝大多数内核只扫非空行。

## 设计契约（不变量清单）

| # | 不变量 | 保证方式 |
|---|---|---|
| 1 | 空气恒为符号 0，行掩码与主体逐位一致 | 写入路径同事务记账 |
| 2 | 行主序 x 最快，每行 64 B，块基址 64 B 对齐 | 索引公式 + 分配纪律（编译期断言 + 测试） |
| 3 | 已发布区块不可变 | 引用计数快照 + 版本戳 |
| 4 | 区块无坐标，位置仅存于槽位键 | 类型设计（区块字段里没有坐标） |
| 5 | 发射表有效性绑定符号组成版本 | 编辑结算时的失效钩子（符号组成变化才重建） |
| 6 | 每块每事务至多一次复制 | 事务簿记（`begin_edit` 即那一次复制） |
| 7 | 空块不以对象形态存在 | 计数归零即销槽（`is_empty` 判定） |

## 尚未实现

- **打包形态（S2/S3）**：调色板 + 位打包主体（4~32 KiB）替代直存 64 KiB，`block::packed` 预留；行掩码层收缩为 128 字节平面级占用摘要。
- **区块统一接口 trait**：`block` 模块的统一抽象预留（未来 dense/packed 双实现共用）。
- 区域表槽位与短锁、三级对象池、线程私有暂存区——这些属于区块之外的上层设施；模块边界见[游戏设计](../../DESIGN.md)。

## 相关文档

- [体素渲染迁移计划](../voxel_render/PLAN.md#m1-slice) — 现有贪婪网格参考与首个 GPU 树前端的对照方法。
- [游戏架构](../../DESIGN.md) · [正式渲染目标](../../RENDERING.md) — 实体局部坐标、内容权威与终版渲染阶段。
