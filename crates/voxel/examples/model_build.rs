//! # VoxelModel 模型级事务——多区块容器与原子发布
//!
//! [`VoxelModel`] 回答「位置 → 区块」的映射（实体局部坐标，带符号 `i32`）：
//! 空区折叠、两级存储（slab → 区域表）、三态槽位、模型级修改事务。
//!
//! - [`VoxelModel::begin_edit`] → [`ModelEdit`]：跨区块批量编辑 + **单次原子发布**，
//!   读者要么看到旧版本要么看到新版本，不可能看到中间态；
//! - [`ModelEdit::fill`] 批量填充、[`ModelEdit::set`] 单点写入、
//!   [`ModelEdit::set_block_uniform`] 整块均匀填充、[`ModelEdit::clear_block`] 整块清空；
//! - [`VoxelModel::snapshot`]：O(1) 拿到当前版本的 `Arc`（不可变，可跨线程共享）；
//! - 版本日志与脏区块：`dirty_blocks()` / `dirty_blocks_between()` 供增量消费
//!   （网格重发、物理重烘焙、网络同步）；
//! - 两级存储：小实体用 2 的幂平铺 slab（移位寻址），任轴超过 16 区块
//!   自动单向迁移区域哈希表。
//!
//! 运行：`cargo run -p voxel --example model_build`

use voxel::model::I3Ops;
use voxel::{I3, Symbol, VoxelModel};

/// 石头：形状 1（完整方块）× 材质 2。
const STONE: Symbol = Symbol::new(1, 2);

fn main() {
    // 1) 空模型
    let mut model = VoxelModel::empty();
    println!(
        "[1] 空模型: version={} blocks={}",
        model.version(),
        model.occupied_blocks()
    );

    // 2) 一次事务填充一个跨区块平台（-20..=19，跨越 32 边界 → 覆盖 2×2 区块）
    {
        let mut edit = model.begin_edit();
        edit.fill(I3::new(-20, -20, 0), I3::new(19, 19, 3), STONE)
            .expect("单符号不会 TableFull");
        edit.publish();
    }
    let snap = model.snapshot();
    println!(
        "[2] 平台: version={} blocks={} voxels={} storage={:?} aabb={:?}",
        snap.version(),
        snap.occupied_blocks(),
        snap.occupied_voxels(),
        snap.storage_kind(),
        snap.aabb()
    );

    // 3) 快照共享：旧版本被读者持有，不受后续发布影响
    let old = model.snapshot();
    {
        let mut edit = model.begin_edit();
        edit.set(I3::new(0, 0, 4), STONE)
            .expect("单符号不会 TableFull");
        edit.publish();
    }
    let new = model.snapshot();
    println!(
        "[3] 旧版本 version={}（voxels={}）→ 新版本 version={}（voxels={}）",
        old.version(),
        old.occupied_voxels(),
        new.version(),
        new.occupied_voxels()
    );
    assert_eq!(new.occupied_voxels(), old.occupied_voxels() + 1);
    assert_eq!(old.occupied_voxels(), 40 * 40 * 4, "旧快照不受影响");

    // 4) 脏区块：最近一次发布的修改范围（增量消费的入口）
    let dirty: Vec<_> = new.dirty_blocks().collect();
    println!("[4] 新版本脏区块: {dirty:?}");
    // 跨版本并集：版本 (old.version(), new.version()] 之间所有脏区块
    let between: Vec<_> = model
        .dirty_blocks_between(old.version(), &new)
        .expect("版本历史未淘汰")
        .collect();
    println!(
        "[4] 版本 {}..{} 脏区块并集: {between:?}",
        old.version(),
        new.version()
    );

    // 5) 整块操作：set_block_uniform（均匀块折叠为 16 字节条目）/ clear_block（销槽）
    {
        let mut edit = model.begin_edit();
        edit.set_block_uniform(I3::new(1, 1, 1), STONE)
            .expect("均匀块单符号");
        edit.publish();
        let mut edit = model.begin_edit();
        edit.clear_block(I3::new(1, 1, 1))
            .expect("清空不引入新符号");
        edit.publish();
    }
    let after = model.snapshot();
    println!(
        "[5] uniform 块 + 整块清空后: voxels={} blocks={}",
        after.occupied_voxels(),
        after.occupied_blocks()
    );
    assert_eq!(
        after.occupied_voxels(),
        new.occupied_voxels(),
        "加一减一回到原状"
    );

    // 6) 坐标换算：体素 → 区块（算术右移 5）→ 区域（算术右移 3），负坐标补码正确处理
    let v = I3::new(-20, 19, 3);
    println!(
        "[6] 体素 {v:?} → 区块 {:?}（块内偏移 {:?}）→ 区域 {:?}",
        v.block(),
        v.in_block(),
        v.region()
    );

    // 7) 存储形态迁移：写入距离极远的两个区块（跨度 16000 区块 > 16/轴）
    //    → slab 档位放不下，自动迁移区域哈希表（装箱，数据零变换）
    {
        let mut edit = model.begin_edit();
        edit.set_block_uniform(I3::new(256_000, 0, 0), STONE)
            .expect("均匀块单符号");
        edit.set_block_uniform(I3::new(-256_000, 0, 0), STONE)
            .expect("均匀块单符号");
        edit.publish();
    }
    let huge = model.snapshot();
    println!(
        "[7] 大跨度写入后: storage={:?} blocks={} voxels={}",
        huge.storage_kind(),
        huge.occupied_blocks(),
        huge.occupied_voxels()
    );
    assert_eq!(huge.storage_kind(), voxel::StorageKind::RegionTable);

    // 8) 模型级读取：范围外恒为空气
    println!(
        "[8] symbol_at(0,0,0)={:?} symbol_at(9999,0,0)={:?}",
        model.symbol_at(I3::new(0, 0, 0)),
        model.symbol_at(I3::new(9999, 0, 0))
    );
    println!(
        "    总区块数={} 总版本号={}",
        model.occupied_blocks(),
        model.version()
    );
}
